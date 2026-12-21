# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.clean`."""

from __future__ import annotations

import argparse

import pytest
from factories import make_active_job, make_session

import singularity_hpc.actions.clean as clean_mod


def test_clean_temp_vs_idle_guarded_code_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """`temp/*` deletes immediately; `logs/*` and `code/<ref>` require no active project jobs."""
    deleted: list[list[str]] = []
    monkeypatch.setattr(clean_mod, "run_remote", lambda _s, lines: deleted.append(list(lines)))

    clean_mod.run_clean(make_session(), argparse.Namespace(path="temp/scratch"))
    assert len(deleted) == 1

    monkeypatch.setattr(
        clean_mod,
        "fetch_active_jobs",
        lambda _s: [
            make_active_job("7", work_dir="/home/alice/singularity-hpc/projects/demo/code/a")
        ],
    )
    with pytest.raises(ValueError, match=r"active job\(s\)"):
        clean_mod.run_clean(make_session(), argparse.Namespace(path="code/abc123"))

    monkeypatch.setattr(clean_mod, "fetch_active_jobs", lambda _s: [])
    clean_mod.run_clean(make_session(), argparse.Namespace(path="code/abc123"))
    assert len(deleted) == 2

    with pytest.raises(ValueError, match="clean only deletes"):
        clean_mod.run_clean(make_session(), argparse.Namespace(path="outputs/important"))
