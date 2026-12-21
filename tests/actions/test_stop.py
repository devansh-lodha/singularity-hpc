# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.stop`."""

from __future__ import annotations

import argparse

import pytest
from factories import make_active_job, make_session

import singularity_hpc.actions.stop as stop_mod


def test_stop_verifies_ownership_project_and_array_base_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies job ID format, user ownership, project scope, and base array ID matching."""
    active = [
        make_active_job("8000_0", work_dir="/home/alice/singularity-hpc/projects/demo/code/a"),
        make_active_job("9000", work_dir="/home/alice/singularity-hpc/projects/other/code/b"),
    ]
    monkeypatch.setattr(stop_mod, "fetch_active_jobs", lambda _s: active)
    cancelled: list[list[str]] = []
    monkeypatch.setattr(stop_mod, "run_remote", lambda _s, lines: cancelled.append(list(lines)))

    with pytest.raises(ValueError, match="invalid Slurm job id"):
        stop_mod.run_stop(make_session(), argparse.Namespace(job_ids=["abc"], all=False))

    with pytest.raises(ValueError, match="not an active job"):
        stop_mod.run_stop(make_session(), argparse.Namespace(job_ids=["12345"], all=False))

    with pytest.raises(ValueError, match="belongs to another workspace"):
        stop_mod.run_stop(make_session(), argparse.Namespace(job_ids=["9000"], all=False))

    stop_mod.run_stop(make_session(), argparse.Namespace(job_ids=["8000"], all=False))
    stop_mod.run_stop(make_session(), argparse.Namespace(job_ids=["9000"], all=True))
    assert cancelled == [["scancel 8000"], ["scancel 9000"]]
