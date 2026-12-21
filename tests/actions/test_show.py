# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.show`."""

from __future__ import annotations

import argparse

import pytest
from factories import assert_valid_bash, make_session

import singularity_hpc.actions.show as show_mod


def test_show_lines_valid_bash_and_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_show_lines` is valid bash; `--lines < 1` and traversal paths are rejected."""
    assert_valid_bash("\n".join(show_mod.build_show_lines("/home/alice/p/logs/a b.out", 40)))

    with pytest.raises(ValueError, match="--lines must be at least 1"):
        show_mod.run_show(make_session(), argparse.Namespace(path="logs/a.out", lines=0))

    with pytest.raises(ValueError, match="escapes"):
        show_mod.run_show(make_session(), argparse.Namespace(path="../secret", lines=10))

    called: list[list[str]] = []
    monkeypatch.setattr(show_mod, "run_remote", lambda _s, lines, **_kw: called.append(list(lines)))
    show_mod.run_show(make_session(), argparse.Namespace(path=None, lines=20))
    assert len(called) == 1
