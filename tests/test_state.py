# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.state`."""

from __future__ import annotations

import json
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from singularity_hpc.paths import action_log_path, submission_lock_path
from singularity_hpc.state import (
    check_poll_limit,
    record_action,
    sanitize_audit_options,
    submission_lock,
)


def test_sanitize_audit_options_redacts_secrets_and_paths() -> None:
    """Redacts `--env` values, raw `cmd`, and absolute local paths while keeping project."""
    raw = {
        "action": "submit",
        "config": Path("/Users/secret/my.toml"),
        "project": None,
        "env": ["HF_TOKEN=hf_supersecret", "WANDB_API_KEY=12345"],
        "cmd": ["--", "python", "train.py", "--token", "secret"],
        "source": "/Users/alice/private/repo",
        "local_dest": "/Users/alice/results/run1",
    }
    clean = sanitize_audit_options(raw, resolved_project="demo")
    assert "action" not in clean
    assert "config" not in clean
    assert clean["project"] == "demo"
    assert clean["env"] == ["HF_TOKEN", "WANDB_API_KEY"]
    assert clean["cmd_len"] == 5
    assert "cmd" not in clean
    assert clean["source"] == "repo"
    assert clean["local_dest"] == "run1"
    serialized = json.dumps(clean)
    assert "hf_supersecret" not in serialized
    assert "/Users/alice" not in serialized


def test_submission_lock_and_record_action_use_0600_mode() -> None:
    """Lock and JSONL audit log files are created with owner-only `0o600` permissions."""
    with submission_lock():
        assert stat.S_IMODE(submission_lock_path().stat().st_mode) == 0o600
    record_action("info", {"project": "demo"}, "succeeded", 0.42)
    log_path = action_log_path()
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    entry = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["action"] == "info"
    assert entry["outcome"] == "succeeded"


def test_check_poll_limit_enforces_interval_per_project_and_options() -> None:
    """Blocks identical `info`/`jobs`/`show` inside the poll window; allows different options."""
    opts = {"project": "demo"}
    record_action("info", opts, "succeeded", 0.5)
    now = datetime.now(UTC)
    with pytest.raises(RuntimeError, match="minimum interval 180s"):
        check_poll_limit("info", opts, poll_seconds=180, now=now + timedelta(seconds=30))

    # Different project or expired window is allowed.
    check_poll_limit("info", {"project": "other"}, poll_seconds=180, now=now + timedelta(seconds=5))
    check_poll_limit("info", opts, poll_seconds=180, now=now + timedelta(seconds=200))
    # Non-rate-limited action is always allowed.
    check_poll_limit("submit", opts, poll_seconds=180, now=now)
