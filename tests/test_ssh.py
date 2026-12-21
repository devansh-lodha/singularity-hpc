# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.ssh`."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

import pytest
from factories import assert_valid_bash, make_session

from singularity_hpc.config import ClusterConfig
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.ssh import (
    BANNER_MARKER,
    build_ssh_command,
    capture_remote,
    open_session,
    strip_banner,
    wrap_login_script,
)


def test_build_ssh_command_terminates_options_before_alias() -> None:
    """`--` always precedes `ssh_alias`, and transfer mode disables ControlMaster."""
    ctrl = build_ssh_command("singularity", "echo hi", transfer=False)
    assert ctrl[-3] == "--"
    assert ctrl[-2] == "singularity"
    assert "-o" in ctrl
    assert "ControlPath=none" not in ctrl

    xfer = build_ssh_command("singularity", "echo hi", transfer=True)
    assert xfer[-3] == "--"
    assert "ControlPath=none" in xfer


def test_wrap_login_script_passes_bash_syntax_check() -> None:
    """Generated login-node wrapper scripts are syntactically valid `bash`."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="demo")
    script = wrap_login_script(layout, ["echo hello"], ensure_dirs=True, emit_marker=True)
    assert "umask 077" in script
    assert BANNER_MARKER in script
    assert_valid_bash(script)


def test_strip_banner_ignores_motd_and_profile_noise() -> None:
    """Everything before `BANNER_MARKER` is discarded cleanly."""
    noisy = (
        f"Welcome to IIT Gandhinagar Singularity!\nMOTD line 2\n"
        f"{BANNER_MARKER}\npayload line 1\nline 2\n"
    )
    assert strip_banner(noisy) == "payload line 1\nline 2\n"
    assert strip_banner("plain\n") == "plain\n"


def test_open_session_strips_motd_and_validates_username(monkeypatch: pytest.MonkeyPatch) -> None:
    """`open_session` extracts the username after `BANNER_MARKER` and rejects bad output."""
    fake_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["ssh"],
            returncode=0,
            stdout=f"MOTD banner\n{BANNER_MARKER}\nalice\n",
        )
    )
    monkeypatch.setattr(subprocess, "run", fake_run)
    session = open_session(ClusterConfig(project="p1"))
    assert session.user == "alice"
    assert session.layout.project_dir == "/home/alice/singularity-hpc/projects/p1"

    fake_run.return_value = subprocess.CompletedProcess(
        args=["ssh"],
        returncode=0,
        stdout=f"{BANNER_MARKER}\nbad user!\n",
    )
    with pytest.raises(ValueError, match="unexpected username"):
        open_session(ClusterConfig(project="p1"))


def test_capture_remote_strips_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    """`capture_remote` uses `emit_marker=True` and strips leading login chatter."""
    fake_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["ssh"],
            returncode=0,
            stdout=f"banner\n{BANNER_MARKER}\n12345\n",
        )
    )
    monkeypatch.setattr(subprocess, "run", fake_run)
    out = capture_remote(make_session(), ["echo 12345"])
    assert out == "12345\n"
