# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.cli`."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from factories import make_session

import singularity_hpc.cli as cli_mod
from singularity_hpc.cli import build_parser, main

if TYPE_CHECKING:
    import pytest


def test_global_flags_accepted_before_and_after_subcommand() -> None:
    """`--project` and `--ssh-alias` parse identically before or after the subcommand."""
    parser = build_parser()
    before = parser.parse_args(["--project", "p1", "--ssh-alias", "s1", "info"])
    after = parser.parse_args(["info", "--queue", "--project", "p1", "--ssh-alias", "s1"])
    assert (before.project, before.ssh_alias, before.action, before.queue) == (
        "p1",
        "s1",
        "info",
        False,
    )
    assert (after.project, after.ssh_alias, after.action, after.queue) == (
        "p1",
        "s1",
        "info",
        True,
    )


def test_cli_handles_config_poll_ssh_timeout_and_sigint_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Config errors, poll blocks, SSH 255, timeouts, and Ctrl-C return clean exit codes."""
    assert main(["--project", "bad/name", "info"]) == 1

    def raise_sigint(_cfg: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "open_session", raise_sigint)
    assert main(["info", "--project", "p1"]) == 130

    def raise_ssh_255(_cfg: object) -> object:
        raise subprocess.CalledProcessError(255, ["ssh"])

    monkeypatch.setattr(cli_mod, "open_session", raise_ssh_255)
    assert main(["info", "--project", "p2"]) == 255

    def raise_timeout(_cfg: object) -> object:
        raise subprocess.TimeoutExpired(["ssh"], 60)

    monkeypatch.setattr(cli_mod, "open_session", raise_timeout)
    assert main(["info", "--project", "p3"]) == 1


def test_cli_poll_limit_returns_exit_1_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeating `info` immediately returns exit 1 cleanly via `check_poll_limit`."""
    monkeypatch.setattr(cli_mod, "open_session", lambda cfg: make_session(config=cfg))
    monkeypatch.setattr(cli_mod, "SESSION_ACTIONS", {"info": lambda _s, _a: None})

    assert main(["info", "--project", "p-rate"]) == 0
    assert main(["info", "--project", "p-rate"]) == 1
