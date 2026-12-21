# Copyright 2026 Devansh Lodha. MIT License.
"""The `push` action: copy source code cleanly into the project workspace on Singularity."""

from __future__ import annotations

import logging
import shlex
import subprocess
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from singularity_hpc.paths import resolve_inside
from singularity_hpc.ssh import (
    SSH_BASE_OPTIONS,
    SSH_TRANSFER_OPTIONS,
    Session,
    require_binary,
    run_remote,
)

if TYPE_CHECKING:
    import argparse

SYNC_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".DS_Store",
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
    """Return remote bash lines that atomically unpack a tar stream into `dest`."""
    partial = f"{dest}.part-{suffix}"
    cleanup = shlex.join(["rm", "-rf", "--", partial])
    return [
        f"trap {shlex.quote(cleanup)} EXIT",
        f"if [ -d {shlex.quote(dest)} ]; then",
        "  cat > /dev/null",
        "else",
        f"  {shlex.join(['mkdir', '-p', partial])}",
        f"  {shlex.join(['tar', '-xf', '-', '-C', partial])}",
        f"  {shlex.join(['mv', '-T', partial, dest])}",
        "fi",
    ]


def _push_git(session: Session, source: Path, args: argparse.Namespace) -> None:
    rev = _git_output(source, "rev-parse", "--verify", f"{args.ref}^{{commit}}")
    if rev.returncode != 0:
        msg = f"cannot resolve git commit {args.ref!r} in {source}: {rev.stderr.strip()}"
        raise ValueError(msg)
    commit = rev.stdout.strip()
    short = commit[:12]

    if not args.allow_unpushed:
        remote_check = _git_output(source, "branch", "-r", "--contains", commit)
        if remote_check.returncode != 0 or not remote_check.stdout.strip():
            msg = (
                f"commit {short} is not on any remote branch; push to GitHub first "
                "or pass --allow-unpushed"
            )
            raise ValueError(msg)

    status = _git_output(source, "status", "--porcelain")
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
    with subprocess.Popen(archive_cmd, cwd=source, stdout=subprocess.PIPE) as archive:  # noqa: S603
        run_remote(session, lines, ensure_dirs=True, transfer=True, stdin=archive.stdout)
    if archive.returncode != 0:
        msg = f"git archive failed with exit code {archive.returncode}"
        raise RuntimeError(msg)

    logger.info(
        "pushed commit %s to %s (submit with --workdir %s)",
        short,
        dest,
        rel_target,
    )


def _push_sync(session: Session, source: Path, args: argparse.Namespace) -> None:
    if not source.exists():
        msg = f"local source path does not exist: {source}"
        raise FileNotFoundError(msg)
    is_dir = source.is_dir()
    rel_target = args.to or ("code/sync" if is_dir else f"code/sync/{source.name}")
    dest = resolve_inside(session.layout.project_dir, rel_target)
    mkdir_target = dest if is_dir else str(PurePosixPath(dest).parent)
    run_remote(session, [shlex.join(["mkdir", "-p", mkdir_target])], ensure_dirs=True)

    ssh_cmd = shlex.join([require_binary("ssh"), *SSH_BASE_OPTIONS, *SSH_TRANSFER_OPTIONS])
    rsync_cmd = [
        require_binary("rsync"),
        "-az",
        "--chmod=go-rwx",
        *(["--delete"] if is_dir else []),
        "-e",
        ssh_cmd,
        *(f"--exclude={pattern}" for pattern in SYNC_EXCLUDES),
    ]
    src_str = f"{source}/" if is_dir else str(source)
    remote_spec = (
        f"{session.config.ssh_alias}:{dest}/" if is_dir else f"{session.config.ssh_alias}:{dest}"
    )
    subprocess.run([*rsync_cmd, src_str, remote_spec], check=True)  # noqa: S603
    if is_dir:
        logger.info("synced %s to %s (submit with --workdir %s)", source, dest, rel_target)
    else:
        logger.info("synced file %s to %s", source, dest)


def run_push(session: Session, args: argparse.Namespace) -> None:
    """Push a committed git snapshot or filtered directory sync to Singularity."""
    source = Path(args.source).resolve()
    mode = args.mode
    if mode == "auto":
        in_git = _git_output(source, "rev-parse", "--is-inside-work-tree").returncode == 0
        mode = "git" if in_git else "sync"

    if mode == "git":
        _push_git(session, source, args)
    else:
        _push_sync(session, source, args)
