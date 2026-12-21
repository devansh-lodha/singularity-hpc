# Copyright 2026 Devansh Lodha. MIT License.
"""The `show` action: safely list folders or tail text files inside the project workspace."""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from singularity_hpc.paths import resolve_inside
from singularity_hpc.ssh import Session, run_remote

if TYPE_CHECKING:
    import argparse


def build_show_lines(target: str, count: int) -> list[str]:
    """Return bash lines that list a directory or print the tail of a non-binary file."""
    q = shlex.quote(target)
    return [
        f"if [ ! -e {q} ]; then",
        f"  echo {shlex.quote('path not found inside project workspace')} >&2",
        "  exit 1",
        f"elif [ -d {q} ]; then",
        f"  ls -l -g -o -a --time-style=long-iso {q}",
        f"elif [ -s {q} ] && ! LC_ALL=C grep -I -q '' {q}; then",
        "  echo 'refusing to print binary file; pull it locally instead' >&2",
        "  exit 1",
        "else",
        f"  tail -n {count} {q}",
        "fi",
    ]


def run_show(session: Session, args: argparse.Namespace) -> None:
    """List a directory or show the last `args.lines` lines of a text file in the project.

    Raises:
        ValueError: If `--lines < 1` or the path escapes the project workspace.
    """
    if args.lines < 1:
        msg = f"--lines must be at least 1, got {args.lines}"
        raise ValueError(msg)
    target = (
        session.layout.project_dir
        if args.path is None
        else resolve_inside(session.layout.project_dir, args.path)
    )
    run_remote(session, build_show_lines(target, args.lines), ensure_dirs=False)
