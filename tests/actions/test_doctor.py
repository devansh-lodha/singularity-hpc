# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.doctor`."""

from __future__ import annotations

import argparse
import logging
import subprocess
from unittest.mock import MagicMock

import pytest
from factories import make_node, make_quota, make_session, make_snapshot, make_standard_qos

import singularity_hpc.actions.doctor as doctor_mod
from singularity_hpc.config import DEFAULT_HOST_KEY_SHA256, ClusterConfig


def test_doctor_host_key_mismatch_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host-key mismatch returns failure instead of continuing to SSH login."""
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "-G" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="hostname singularity.iitgn.ac.in\nport 2022\n", stderr=""
            )
        if "ssh-keyscan" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="singularity ssh-ed25519 AAAA\n")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="256 SHA256:WRONGKEYWRONGKEYWRONGKEYWRONGKEYWRONGKEY1 host\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="host-key"):
        doctor_mod.run_doctor(ClusterConfig(), argparse.Namespace())

    # Verify `--` terminates options before alias and host.
    assert "--" in calls[0]
    assert "--" in calls[1]


def test_doctor_happy_path(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Happy-path `doctor` logs OK checks for SSH, key, home 700, `uv`, QoS, and quota."""

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-G" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="hostname singularity.iitgn.ac.in\nport 2022\n", stderr=""
            )
        if "ssh-keyscan" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="singularity ssh-ed25519 AAAA\n")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=f"256 {DEFAULT_HOST_KEY_SHA256} host\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(doctor_mod, "open_session", lambda cfg: make_session(config=cfg))
    monkeypatch.setattr(doctor_mod, "capture_remote", lambda _s, _l: "700\nUV_OK\n")
    monkeypatch.setattr(
        doctor_mod,
        "fetch_cluster_snapshot",
        MagicMock(
            return_value=make_snapshot(
                nodes=[make_node()],
                qos=make_standard_qos(),
                quota=make_quota(12.5, 500),
            )
        ),
    )

    with caplog.at_level(logging.INFO):
        doctor_mod.run_doctor(ClusterConfig(), argparse.Namespace())

    text = "\n".join(r.message for r in caplog.records)
    assert "home directory permissions are private (700)" in text
    assert "shared uv binary installed" in text
    assert "32c2g5dw" in text
    assert "12.50 GiB" in text
