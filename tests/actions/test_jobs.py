# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.jobs`."""

from __future__ import annotations

import argparse
import logging

import pytest
from factories import make_active_job, make_finished_job, make_session

import singularity_hpc.actions.jobs as jobs_mod


def test_jobs_rejects_non_positive_days() -> None:
    """`--days` must be >= 1."""
    args = argparse.Namespace(finished=True, days=0, all=False)
    with pytest.raises(ValueError, match="--days must be at least 1"):
        jobs_mod.run_jobs(make_session(), args)


def test_jobs_filters_project_and_notes_other_projects(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Filters active and finished jobs to current project unless `--all` is passed."""
    active = [
        make_active_job("1", work_dir="/home/alice/singularity-hpc/projects/demo/code/a"),
        make_active_job("2", work_dir="/home/alice/singularity-hpc/projects/other/code/b"),
    ]
    finished = [
        make_finished_job("9", work_dir="/home/alice/singularity-hpc/projects/demo/code/a"),
        make_finished_job("10", work_dir="/home/alice/singularity-hpc/projects/other/code/b"),
    ]
    monkeypatch.setattr(jobs_mod, "fetch_active_jobs", lambda _s: active)
    monkeypatch.setattr(jobs_mod, "fetch_finished_jobs", lambda _s, **_kw: finished)
    monkeypatch.setattr(jobs_mod, "fetch_log_probes", lambda _s, _p: {})

    with caplog.at_level(logging.INFO):
        jobs_mod.run_jobs(make_session(), argparse.Namespace(finished=True, days=3, all=False))

    text = "\n".join(r.message for r in caplog.records)
    assert "job 1 " in text
    assert "job 9 " in text
    assert "job 10 " not in text
    assert "1 other active job(s)" in text
