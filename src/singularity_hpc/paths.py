# Copyright 2026 Devansh Lodha. MIT License.
"""Remote workspace layout, strict path confinement, and private local state paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class RemoteLayout:
    """Resolved absolute POSIX paths on Singularity for one user and project."""

    base: str
    project: str

    @property
    def bin_dir(self) -> str:
        """Shared executable directory (holds checksum-verified `uv`)."""
        return f"{self.base}/bin"

    @property
    def cache_dir(self) -> str:
        """Shared cache directory across projects to respect the 500 GiB soft quota."""
        return f"{self.base}/cache"

    @property
    def project_dir(self) -> str:
        """Isolated root directory for the active project."""
        return f"{self.base}/projects/{self.project}"

    @property
    def code_dir(self) -> str:
        """Directory holding pushed immutable code snapshots."""
        return f"{self.project_dir}/code"

    @property
    def logs_dir(self) -> str:
        """Directory holding Slurm job stdout/stderr logs and JSON metadata sidecars."""
        return f"{self.project_dir}/logs"

    @property
    def temp_dir(self) -> str:
        """Directory used as `TMPDIR` and scratch space for the active project."""
        return f"{self.project_dir}/temp"

    @property
    def outputs_dir(self) -> str:
        """Directory for durable run artifacts to pull off the cluster."""
        return f"{self.project_dir}/outputs"


def resolve_inside(root: str, relative: str) -> str:
    """Resolve `relative` strictly inside `root` without traversal or control characters.

    Raises:
        ValueError: If `relative` contains control chars (including NUL/CR/LF), is absolute,
            contains `..`, or names `root` itself.
    """
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in relative):  # noqa: PLR2004
        msg = f"{relative!r} contains control characters"
        raise ValueError(msg)
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        msg = f"{relative!r} escapes the project workspace"
        raise ValueError(msg)
    if not rel.parts:
        msg = f"{relative!r} names the project workspace root itself"
        raise ValueError(msg)
    return str(PurePosixPath(root) / rel)


def local_state_dir() -> Path:
    """Return the local state folder (`0o700`) for audit logs, locks, staging, and backups."""
    override = os.environ.get("SINGULARITY_HPC_STATE_DIR")
    if override is not None and override:
        state_dir = Path(override)
    else:
        xdg = os.environ.get("XDG_STATE_HOME")
        base = Path(xdg) if xdg is not None and xdg else Path.home() / ".local" / "state"
        state_dir = base / "singularity-hpc"
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return state_dir


def action_log_path() -> Path:
    """Return the path to the local JSONL action audit log."""
    return local_state_dir() / "actions.jsonl"


def submission_lock_path() -> Path:
    """Return the path to the local file lock serializing submissions and cleanup."""
    return local_state_dir() / "submit.lock"


def staging_root_path() -> Path:
    """Return the local staging directory used for atomic verified pulls."""
    return local_state_dir() / "staging"


def replaced_backup_dir() -> Path:
    """Return the local backup directory used by `pull --replace`."""
    return local_state_dir() / "replaced"
