# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.paths`."""

from __future__ import annotations

import stat

import pytest

from singularity_hpc.paths import (
    RemoteLayout,
    local_state_dir,
    replaced_backup_dir,
    resolve_inside,
)


def test_remote_layout_properties() -> None:
    """`RemoteLayout` exposes all expected shared and per-project POSIX directories."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="exp1")
    assert layout.bin_dir == "/home/alice/singularity-hpc/bin"
    assert layout.cache_dir == "/home/alice/singularity-hpc/cache"
    assert layout.project_dir == "/home/alice/singularity-hpc/projects/exp1"
    assert layout.code_dir == "/home/alice/singularity-hpc/projects/exp1/code"
    assert layout.logs_dir == "/home/alice/singularity-hpc/projects/exp1/logs"
    assert layout.temp_dir == "/home/alice/singularity-hpc/projects/exp1/temp"
    assert layout.outputs_dir == "/home/alice/singularity-hpc/projects/exp1/outputs"


def test_resolve_inside_valid_paths() -> None:
    """Normal relative paths resolve cleanly inside the project root."""
    root = "/home/alice/singularity-hpc/projects/demo"
    assert (
        resolve_inside(root, "outputs/run 1/metrics.json") == f"{root}/outputs/run 1/metrics.json"
    )
    assert resolve_inside(root, "code/abc123") == f"{root}/code/abc123"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        ".",
        "/etc/passwd",
        "../other",
        "outputs/../../escape",
        "code/a\n#SBATCH --nodelist=node1",
        "code/a\rb",
        "code/a\x00b",
        "code/a\x7fb",
        "code/a\tb",
    ],
)
def test_resolve_inside_blocks_traversal_and_control_chars(bad: str) -> None:
    """Absolute paths, `..`, workspace root, and all control chars (including LF/CR/NUL) fail."""
    with pytest.raises(ValueError, match=r"control|escapes|root"):
        resolve_inside("/home/alice/singularity-hpc/projects/demo", bad)


def test_local_state_dir_mode_and_subdirs() -> None:
    """Local state directory is created with owner-only `0o700` permissions."""
    state_dir = local_state_dir()
    assert state_dir.is_dir()
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert replaced_backup_dir() == state_dir / "replaced"
