# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.submit`."""

from __future__ import annotations

import argparse
import time

import pytest
from factories import make_active_job, make_session, make_standard_qos

import singularity_hpc.actions.submit as submit_mod
from singularity_hpc.config import ClusterConfig


def _submit_args(**overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "name": "train",
        "cpus": 8,
        "gpus": 1,
        "mem": "32G",
        "time": "01:00:00",
        "workdir": "code/abc123",
        "array": None,
        "after": None,
        "env": None,
        "offline": True,
        "keep_env": False,
        "wait": False,
        "dry_run": False,
        "cmd": ["--", "python", "train.py"],
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_submit_requires_double_dash_separator() -> None:
    """Omitting `--` before the remote command is rejected explicitly."""
    with pytest.raises(ValueError, match="requires '--'"):
        submit_mod.build_job_spec(_submit_args(cmd=["python", "train.py"]))


def test_submit_dry_run_writes_script_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    """`--dry-run` emits a clean `#SBATCH` script directly to stdout with no log prefix."""
    submit_mod.run_submit_dry_run(ClusterConfig(project="demo"), _submit_args(dry_run=True))
    out = capsys.readouterr().out
    assert out.startswith("#!/usr/bin/env bash\n")
    assert "#SBATCH --job-name=train" in out


def test_submit_single_roundtrip_and_invalid_job_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Submits + records `.meta.json` in one SSH call and rejects non-digit `sbatch` output."""
    qos = make_standard_qos()
    monkeypatch.setattr(submit_mod, "fetch_qos_and_active", lambda _s: (qos, []))

    calls: list[list[str]] = []

    def ok_capture(_s: object, lines: list[str], **_kw: object) -> str:
        calls.append(lines)
        return "4242\n"

    monkeypatch.setattr(submit_mod, "capture_remote", ok_capture)
    submit_mod.run_submit(make_session(), _submit_args())
    assert len(calls) == 1
    assert any(".meta.json" in ln for ln in calls[0])

    monkeypatch.setattr(submit_mod, "capture_remote", lambda _s, _l, **_kw: "error text\n")
    with pytest.raises(RuntimeError, match="unexpected job id"):
        submit_mod.run_submit(make_session(), _submit_args())


def test_submit_wait_retries_until_headroom_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--wait` sleeps and retries when active jobs saturate QoS, then submits once free."""
    qos = make_standard_qos()
    snapshots = iter([(qos, [make_active_job("1", cpus=16, gpus=2)]), (qos, [])])
    monkeypatch.setattr(submit_mod, "fetch_qos_and_active", lambda _s: next(snapshots))
    monkeypatch.setattr(submit_mod, "capture_remote", lambda _s, _l, **_kw: "9999\n")
    slept: list[int] = []
    monkeypatch.setattr(time, "sleep", slept.append)

    submit_mod.run_submit(make_session(), _submit_args(wait=True))
    assert slept == [180]
