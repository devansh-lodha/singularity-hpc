# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.guards`."""

from __future__ import annotations

import shutil
from collections import namedtuple
from typing import TYPE_CHECKING

import pytest

from singularity_hpc.guards import (
    check_clean_target,
    check_command_safe,
    check_local_disk_space,
)
from singularity_hpc.paths import RemoteLayout

if TYPE_CHECKING:
    from pathlib import Path

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])  # noqa: PYI024


@pytest.mark.parametrize(
    "cmd",
    [
        [],
        ["srun", "python", "a.py"],
        ["/usr/bin/salloc", "--gpus=1"],
        ["bash", "-c", "(srun python train.py)"],
        ["bash", "-c", "echo hi; /bin/srun hostname"],
        ["bash"],
        ["bash", "-i"],
        ["bash", "-ic", "python train.py"],
        ["bash", "-li", "run.sh"],
        ["env", "FOO=1", "bash", "-i"],
        ["env", "-u", "HOME", "zsh", "--interactive"],
    ],
)
def test_check_command_safe_blocks_interactive_and_slurm_shells(cmd: list[str]) -> None:
    """Blocks `srun`, `salloc`, bare shells, and interactive flags even behind `env` or `-ic`."""
    with pytest.raises(ValueError, match=r"forbid|requires"):
        check_command_safe(cmd)


@pytest.mark.parametrize(
    "cmd",
    [
        ["python", "train.py", "-i", "input.txt"],
        ["bash", "run.sh", "-i", "data.csv", "-l"],
        ["bash", "-euo", "pipefail", "run.sh", "-i"],
        ["bash", "-c", "python train.py -i input.txt"],
        ["env", "CUDA_VISIBLE_DEVICES=0", "bash", "-c", "python train.py -l"],
        ["torchrun", "--standalone", "--nproc_per_node=2", "train.py"],
    ],
)
def test_check_command_safe_allows_non_interactive_script_flags(cmd: list[str]) -> None:
    """Allows `-i`/`-l` flags that belong to the script or command after `-c`/script path."""
    check_command_safe(cmd)


def test_check_clean_target_enforces_scope_and_idle_flag() -> None:
    """Allows `temp/*`, `logs/*`, and `code/<ref>`, while protecting `outputs/` and roots."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="demo")
    target, needs_idle = check_clean_target(layout, "temp/scratch")
    assert target.endswith("/temp/scratch")
    assert not needs_idle

    target, needs_idle = check_clean_target(layout, "logs/old.out")
    assert target.endswith("/logs/old.out")
    assert needs_idle

    target, needs_idle = check_clean_target(layout, "code/abc123")
    assert target.endswith("/code/abc123")
    assert needs_idle

    for forbidden in ("outputs/run1", "temp", "logs", "code", "code/abc123/sub", "../temp/x"):
        with pytest.raises(ValueError, match=r"clean|escapes|root"):
            check_clean_target(layout, forbidden)


def test_check_local_disk_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejects pulls that would leave less than `min_free_gib` on local disk."""
    gib = 1024**3
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(100 * gib, 85 * gib, 15 * gib))
    check_local_disk_space(4 * gib, tmp_path / "dest", min_free_gib=10.0)
    with pytest.raises(ValueError, match="must remain free"):
        check_local_disk_space(6 * gib, tmp_path / "dest", min_free_gib=10.0)
