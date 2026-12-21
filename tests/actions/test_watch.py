# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.watch`."""

from __future__ import annotations

import argparse
import subprocess
import time

import pytest
from factories import make_active_job, make_finished_job, make_session

import singularity_hpc.actions.watch as watch_mod


def test_watch_rejects_interval_below_floor() -> None:
    """`--interval` below 60 seconds is rejected."""
    args = argparse.Namespace(interval=15, stop_on_warning=True, all=False)
    with pytest.raises(ValueError, match="at least 60s"):
        watch_mod.run_watch(make_session(), args)


def test_watch_stops_immediately_on_first_poll_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--stop-on-warning` exits immediately even if the warning already exists on Poll 1."""
    stuck = make_active_job("55", state="PENDING", reason="(DependencyNeverSatisfied)")
    monkeypatch.setattr(watch_mod, "fetch_active_jobs", lambda _s: [stuck])
    monkeypatch.setattr(time, "sleep", lambda _s: (_ for _ in ()).throw(AssertionError("no sleep")))

    args = argparse.Namespace(interval=60, stop_on_warning=True, all=False)
    with pytest.raises(RuntimeError, match="watch stopped at the warning above"):
        watch_mod.run_watch(make_session(), args)


def test_watch_matches_collapsed_array_completion_in_sacct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When collapsed `8000_[0-1%2]` disappears, `8000_0` failure in `sacct` triggers warning."""
    polls = iter(
        [
            [make_active_job("8000_[0-1%2]", state="PENDING", reason="Resources")],
            [],
        ]
    )
    monkeypatch.setattr(watch_mod, "fetch_active_jobs", lambda _s: next(polls))
    monkeypatch.setattr(
        watch_mod,
        "fetch_finished_jobs",
        lambda _s, **_kw: [make_finished_job("8000_0", state="FAILED", exit_code="1:0")],
    )
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    args = argparse.Namespace(interval=60, stop_on_warning=True, all=False)
    with pytest.raises(RuntimeError, match="watch stopped at the warning above"):
        watch_mod.run_watch(make_session(), args)


def test_watch_stops_after_three_consecutive_poll_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three consecutive `SubprocessError` poll failures stop `watch --stop-on-warning`."""

    def fail(_s: object) -> list[object]:
        raise subprocess.CalledProcessError(255, ["ssh"])

    monkeypatch.setattr(watch_mod, "fetch_active_jobs", fail)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    args = argparse.Namespace(interval=60, stop_on_warning=True, all=False)
    with pytest.raises(RuntimeError, match="3 consecutive"):
        watch_mod.run_watch(make_session(), args)
