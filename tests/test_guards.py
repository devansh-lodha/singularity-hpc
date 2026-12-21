# Copyright 2026 Devansh Lodha. MIT License.
"""Tests for local safety guards: interactive bans, clean scopes, disk space, polling."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from singularity_hpc.guards import (
    check_clean_target,
    check_command_safe,
    check_local_disk_space,
    check_poll_limit,
    record_action,
    submission_lock,
)
from singularity_hpc.paths import RemoteLayout

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "cmd",
    [
        [],
        ["srun", "python", "train.py"],
        ["/usr/bin/salloc", "--gres=gpu:1"],
        ["bash", "-i"],
        ["bash", "-c", "echo hi && srun hostname"],
        ["torchrun", "srun"],
    ],
)
def test_check_command_safe_blocks_interactive_commands(cmd: list[str]) -> None:
    """Interactive jobs and shells are rejected before SSH is ever called."""
    with pytest.raises(ValueError, match=r"forbid|requires|interactive"):
        check_command_safe(cmd)


def test_check_command_safe_allows_normal_batch_commands() -> None:
    """Standard batch commands pass without false positives."""
    check_command_safe([".venv/bin/python", "train.py", "--epochs", "5"])
    check_command_safe(["bash", "-c", "uv sync --locked && .venv/bin/pytest"])


def test_check_clean_target_scopes() -> None:
    """Only paths strictly inside temp/, logs/, or one code/<ref> snapshot are deletable."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="p1")

    p_temp, needs_idle = check_clean_target(layout, "temp/scratch")
    assert p_temp.endswith("/projects/p1/temp/scratch")
    assert needs_idle is False

    p_log, needs_idle = check_clean_target(layout, "logs/run-1.out")
    assert p_log.endswith("/projects/p1/logs/run-1.out")
    assert needs_idle is True

    p_code, needs_idle = check_clean_target(layout, "code/abc123")
    assert p_code.endswith("/projects/p1/code/abc123")
    assert needs_idle is True

    for forbidden in ("temp", "logs", "code", "outputs", "outputs/ckpt.pt", "code/a/b", "../x"):
        with pytest.raises(ValueError, match=r"clean|workspace"):
            check_clean_target(layout, forbidden)


def test_poll_limit_and_audit_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Identical successful looks are rate-limited; failed or different looks are allowed."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path))
    now = datetime.now(UTC)

    record_action("info", {"project": "p1"}, "failed:RuntimeError", 0.5)
    check_poll_limit("info", {"project": "p1"}, poll_seconds=180, now=now)

    record_action("info", {"project": "p1"}, "succeeded", 0.5)
    with pytest.raises(RuntimeError, match="minimum interval 180s"):
        check_poll_limit(
            "info", {"project": "p1"}, poll_seconds=180, now=now + timedelta(seconds=5)
        )

    # Different project option or elapsed window succeeds.
    check_poll_limit("info", {"project": "p2"}, poll_seconds=180, now=now + timedelta(seconds=5))
    check_poll_limit("info", {"project": "p1"}, poll_seconds=180, now=now + timedelta(seconds=200))

    # Mutating actions are never rate-limited by check_poll_limit.
    record_action("submit", {"name": "a"}, "succeeded", 1.0)
    check_poll_limit("submit", {"name": "a"}, poll_seconds=180, now=now + timedelta(seconds=1))


def test_local_disk_space_and_submission_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk guard rejects impossible transfers and file lock acquires/releases cleanly."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path))
    with submission_lock():
        assert (tmp_path / "submit.lock").exists()

    with pytest.raises(ValueError, match="must remain free"):
        check_local_disk_space(10**18, tmp_path / "out.bin", min_free_gib=10.0)
