# Copyright 2026 Devansh Lodha. MIT License.
"""The `push` action: copy immutable git snapshots or filtered files to Singularity over tar/SSH."""

from __future__ import annotations

import logging
import shlex
import subprocess
import tarfile
import tempfile
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from singularity_hpc.paths import resolve_inside
from singularity_hpc.ssh import Session, require_binary, run_remote

if TYPE_CHECKING:
    import argparse

SYNC_EXCLUDES = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".DS_Store",
    }
)

logger = logging.getLogger(__name__)


def _git_output(cwd: Path, *git_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [require_binary("git"), *git_args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )


def build_git_push_lines(dest: str, suffix: str) -> list[str]:
    """Return remote bash lines that atomically unpack a git archive tar stream into `dest`."""
    partial = f"{dest}.part-{suffix}"
    cleanup = shlex.join(["rm", "-rf", "--", partial])
    q_dest = shlex.quote(dest)
    q_partial = shlex.quote(partial)
    return [
        f"trap {shlex.quote(cleanup)} EXIT",
        f"if [ -d {q_dest} ]; then",
        "  cat > /dev/null",
        "else",
        f"  {shlex.join(['mkdir', '-p', partial])}",
        f"  {shlex.join(['tar', '-xf', '-', '-C', partial])}",
        f"  if ! mv -T {q_partial} {q_dest} 2>/dev/null; then [ -d {q_dest} ] || exit 1; fi",
        "fi",
    ]


def build_sync_dir_lines(dest: str, suffix: str) -> list[str]:
    """Return remote bash lines that atomically replace a synced directory from stdin tar."""
    partial = f"{dest}.part-{suffix}"
    old = f"{dest}.old-{suffix}"
    parent = str(PurePosixPath(dest).parent)
    cleanup = shlex.join(["rm", "-rf", "--", partial, old])
    q_dest = shlex.quote(dest)
    q_partial = shlex.quote(partial)
    q_old = shlex.quote(old)
    return [
        f"trap {shlex.quote(cleanup)} EXIT",
        shlex.join(["mkdir", "-p", parent, partial]),
        shlex.join(["tar", "-xf", "-", "-C", partial]),
        f"if [ -e {q_dest} ]; then mv -T {q_dest} {q_old}; fi",
        f"mv -T {q_partial} {q_dest}",
    ]


def build_sync_file_lines(dest: str, suffix: str) -> list[str]:
    """Return remote bash lines that atomically write one file from a stdin tar stream."""
    parent = str(PurePosixPath(dest).parent)
    stage = f"{parent}/.part-{suffix}"
    cleanup = shlex.join(["rm", "-rf", "--", stage])
    return [
        f"trap {shlex.quote(cleanup)} EXIT",
        shlex.join(["mkdir", "-p", parent, stage]),
        shlex.join(["tar", "-xf", "-", "-C", stage]),
        shlex.join(["mv", "-f", f"{stage}/payload", dest]),
    ]


def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = PurePosixPath(info.name).parts
    if any(part in SYNC_EXCLUDES for part in parts):
        return None
    # Keep user execute bits while stripping all group/other permissions (umask 077 parity).
    info.mode &= 0o700
    return info


def _push_git(session: Session, repo_root: Path, args: argparse.Namespace) -> None:
    rev = _git_output(repo_root, "rev-parse", "--verify", f"{args.ref}^{{commit}}")
    if rev.returncode != 0:
        msg = f"cannot resolve git commit {args.ref!r} in {repo_root}: {rev.stderr.strip()}"
        raise ValueError(msg)
    commit = rev.stdout.strip()
    short = commit[:12]

    if not args.allow_unpushed:
        remote_check = _git_output(repo_root, "branch", "-r", "--contains", commit)
        if remote_check.returncode != 0 or not remote_check.stdout.strip():
            msg = (
                f"commit {short} is not on any remote branch; push to GitHub first "
                "or pass --allow-unpushed"
            )
            raise ValueError(msg)

    status = _git_output(repo_root, "status", "--porcelain")
    if status.stdout.strip() and not args.allow_dirty:
        logger.warning(
            "uncommitted local changes will NOT be sent: git mode pushes commit %s only "
            "(use --mode sync for working-tree files)",
            short,
        )

    rel_target = args.to or f"code/{short}"
    dest = resolve_inside(session.layout.project_dir, rel_target)
    lines = build_git_push_lines(dest, uuid.uuid4().hex[:8])

    archive_cmd = [require_binary("git"), "archive", "--format=tar", commit]
    with subprocess.Popen(archive_cmd, cwd=repo_root, stdout=subprocess.PIPE) as archive:  # noqa: S603
        run_remote(session, lines, ensure_dirs=True, transfer=True, stdin=archive.stdout)
    if archive.returncode != 0:
        msg = f"git archive failed with exit code {archive.returncode}"
        raise RuntimeError(msg)

    logger.info("pushed commit %s to %s (submit with --workdir %s)", short, dest, rel_target)


def _push_sync(session: Session, source: Path, args: argparse.Namespace) -> None:
    is_dir = source.is_dir()
    rel_target = args.to or ("code/sync" if is_dir else f"code/sync/{source.name}")
    dest = resolve_inside(session.layout.project_dir, rel_target)
    suffix = uuid.uuid4().hex[:8]
    lines = build_sync_dir_lines(dest, suffix) if is_dir else build_sync_file_lines(dest, suffix)

    with tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024) as buf:
        with tarfile.open(fileobj=buf, mode="w") as tf:
            if is_dir:
                for child in sorted(source.iterdir()):
                    if child.name in SYNC_EXCLUDES:
                        continue
                    tf.add(child, arcname=child.name, filter=_tar_filter)
            else:
                tf.add(source, arcname="payload", filter=_tar_filter)
        buf.seek(0)
        run_remote(session, lines, ensure_dirs=True, transfer=True, stdin=buf)

    if is_dir:
        logger.info("synced %s to %s (submit with --workdir %s)", source, dest, rel_target)
    else:
        logger.info("synced file %s to %s", source, dest)


def run_push(session: Session, args: argparse.Namespace) -> None:
    """Push a committed git snapshot or filtered tar sync to Singularity."""
    source = Path(args.source).resolve()
    if not source.exists():
        msg = f"local source path does not exist: {source}"
        raise FileNotFoundError(msg)

    mode = args.mode
    if source.is_file():
        if mode == "git":
            msg = f"--mode git requires a git repository directory, not file {source}"
            raise ValueError(msg)
        _push_sync(session, source, args)
        return

    top = _git_output(source, "rev-parse", "--show-toplevel")
    git_root = (
        Path(top.stdout.strip()).resolve() if top.returncode == 0 and top.stdout.strip() else None
    )

    if mode == "auto":
        mode = "git" if git_root is not None and source == git_root else "sync"

    if mode == "git":
        if git_root is None:
            msg = f"{source} is not inside a git repository; pass --mode sync"
            raise ValueError(msg)
        _push_git(session, git_root, args)
    else:
        _push_sync(session, source, args)
