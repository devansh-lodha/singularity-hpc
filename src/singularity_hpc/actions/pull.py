# Copyright 2026 Devansh Lodha. MIT License.
"""The `pull` action: checksum-verified artifact transfer from Singularity to local disk."""

from __future__ import annotations

import hashlib
import logging
import shlex
import shutil
import tarfile
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from singularity_hpc.guards import check_local_disk_space
from singularity_hpc.paths import replaced_backup_dir, resolve_inside, staging_root_path
from singularity_hpc.ssh import Session, capture_remote, stream_remote_stdout

if TYPE_CHECKING:
    import argparse

CHUNK_BYTES = 1024 * 1024

logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 of a local file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest_lines(project_dir: str, rel_target: str) -> list[str]:
    """Return remote bash lines emitting NUL-delimited `(sha256, size, relpath)` records."""
    q_root = shlex.quote(project_dir)
    q_rel = shlex.quote(f"./{rel_target}")
    return [
        f"cd {q_root}",
        f"if [ ! -e {q_rel} ]; then",
        "  echo 'remote path not found inside project workspace' >&2",
        "  exit 1",
        "fi",
        f"find {q_rel} -type f -print0 | while IFS= read -r -d '' f; do",
        '  size="$(stat -c %s -- "$f")"',
        '  hash="$(sha256sum -- "$f" | awk \'{print $1}\')"',
        '  printf "%s\\0%s\\0%s\\0" "$hash" "$size" "${f#./}"',
        "done",
    ]


def parse_manifest(raw: str) -> list[tuple[str, int, str]]:
    """Parse NUL-delimited manifest triples into `(sha256, size_bytes, relative_posix_path)`."""
    if not raw:
        return []
    tokens = raw.split("\0")
    if tokens and tokens[-1] == "":
        tokens = tokens[:-1]
    if len(tokens) % 3 != 0:
        msg = "malformed remote SHA-256 manifest from Singularity"
        raise ValueError(msg)
    items: list[tuple[str, int, str]] = []
    for idx in range(0, len(tokens), 3):
        digest, size_s, rel = tokens[idx], tokens[idx + 1], tokens[idx + 2]
        items.append((digest.strip(), int(size_s.strip()), str(PurePosixPath(rel))))
    return items


def _local_dest_for(
    rel_remote: str,
    requested_remote: str,
    local_base: Path,
    *,
    single_file: bool,
) -> Path:
    if single_file:
        if local_base.is_dir():
            return local_base / PurePosixPath(rel_remote).name
        return local_base
    req_posix = PurePosixPath(requested_remote)
    rel_posix = PurePosixPath(rel_remote)
    sub = rel_posix.relative_to(req_posix)
    return local_base / Path(*sub.parts)


def _plan_pull(
    entries: list[tuple[str, int, str]],
    rel_remote: str,
    local_base: Path,
    *,
    replace: bool,
) -> tuple[list[tuple[str, int, str, Path]], int]:
    single_file = len(entries) == 1 and entries[0][2] == rel_remote
    to_fetch: list[tuple[str, int, str, Path]] = []
    differing: list[Path] = []
    skipped = 0

    for digest, size, rel in entries:
        dest = _local_dest_for(rel, rel_remote, local_base, single_file=single_file)
        if dest.is_dir():
            msg = f"local destination {dest} is an existing directory, cannot overwrite with file"
            raise ValueError(msg)
        if dest.exists():
            if file_sha256(dest) == digest:
                skipped += 1
                continue
            differing.append(dest)
        to_fetch.append((digest, size, rel, dest))

    if differing and not replace:
        names = ", ".join(str(p) for p in differing[:5])
        msg = (
            f"{len(differing)} local file(s) differ from Singularity ({names}); "
            f"nothing copied. Pass --replace to back them up to {replaced_backup_dir()}"
        )
        raise ValueError(msg)
    return to_fetch, skipped


def _commit_staged(staging: Path, to_fetch: list[tuple[str, int, str, Path]]) -> None:
    for digest, _, rel, _ in to_fetch:
        staged_file = staging / Path(*PurePosixPath(rel).parts)
        if not staged_file.is_file() or file_sha256(staged_file) != digest:
            msg = f"SHA-256 verification failed for {rel}; local files were not modified"
            raise ValueError(msg)

    backup_root = replaced_backup_dir() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for _, _, rel, dest in to_fetch:
        staged_file = staging / Path(*PurePosixPath(rel).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            backup = backup_root / Path(*PurePosixPath(rel).parts)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dest), str(backup))
            logger.warning("backed up replaced file %s -> %s", dest, backup)
        tmp_dest = dest.with_name(f".{dest.name}.part-{uuid.uuid4().hex[:6]}")
        try:
            shutil.move(str(staged_file), str(tmp_dest))
            tmp_dest.replace(dest)
        except BaseException:
            tmp_dest.unlink(missing_ok=True)
            raise


def run_pull(session: Session, args: argparse.Namespace) -> None:
    """Pull a file or directory from the project workspace with SHA-256 integrity checks."""
    rel_remote = str(PurePosixPath(args.remote_path))
    resolve_inside(session.layout.project_dir, rel_remote)

    raw_manifest = capture_remote(
        session,
        build_manifest_lines(session.layout.project_dir, rel_remote),
    )
    entries = parse_manifest(raw_manifest)
    if not entries:
        logger.info("no regular files found under %s", rel_remote)
        return

    local_base = (
        Path(args.local_dest).resolve()
        if args.local_dest is not None
        else (Path.cwd() / PurePosixPath(rel_remote).name).resolve()
    )
    to_fetch, skipped = _plan_pull(entries, rel_remote, local_base, replace=args.replace)
    if not to_fetch:
        logger.info("all %d file(s) are already up to date locally", skipped)
        return

    needed_bytes = sum(size for _, size, _, _ in to_fetch)
    check_local_disk_space(needed_bytes, local_base, session.config.min_local_free_gib)

    staging = staging_root_path() / f"pull-{uuid.uuid4().hex[:10]}"
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        nul_list = ("\0".join(f"./{rel}" for _, _, rel, _ in to_fetch) + "\0").encode("utf-8")
        tar_cmd = shlex.join(
            ["tar", "-C", session.layout.project_dir, "--null", "-T", "-", "-cf", "-"]
        )
        with (
            stream_remote_stdout(session, [tar_cmd], input_bytes=nul_list) as stream,
            tarfile.open(fileobj=stream, mode="r|") as archive,
        ):
            archive.extractall(staging, filter="data")
        _commit_staged(staging, to_fetch)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    logger.info(
        "pulled %d verified file(s) (%.2f MiB); %d already matched locally",
        len(to_fetch),
        needed_bytes / (1024 * 1024),
        skipped,
    )
