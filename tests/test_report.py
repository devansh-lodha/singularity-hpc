# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.report`."""

from __future__ import annotations

import logging

from factories import make_active_job, make_finished_job

from singularity_hpc.report import build_report, format_active_job, format_finished_job


def test_stuck_pending_collapsed_array_emits_valid_stop_hint() -> None:
    """Double-parenthesized stuck reason emits warning and strips `_[...]` from `stop` hint."""
    job = make_active_job(
        "8000_[0-11%2]",
        state="PENDING",
        reason="(DependencyNeverSatisfied)",
        node_list="(null)",
    )
    lines = format_active_job(job)
    warnings = [ln for ln in lines if ln.level == logging.WARNING]
    assert len(warnings) == 1
    assert "(DependencyNeverSatisfied)" in warnings[0].text
    assert "singularity-hpc stop 8000'" in warnings[0].text


def test_running_job_warnings_no_output_and_silent() -> None:
    """Emits warnings when running >=5m with empty log or log silent >=30m."""
    job = make_active_job("10", state="RUNNING", elapsed="00:06:00")
    lines = format_active_job(job, probe=(False, 360, ""))
    assert any("no log output" in ln.text and ln.level == logging.WARNING for ln in lines)

    silent = format_active_job(job, probe=(True, 2400, "epoch 1"))
    assert any("log silent for 40 min" in ln.text and ln.level == logging.WARNING for ln in silent)


def test_finished_job_reports_oom_and_zero_rss() -> None:
    """Abnormal states emit warnings; clean `0.0` MiB RSS formats as `0.00 GiB`."""
    oom = make_finished_job("20", state="OUT_OF_MEMORY", exit_code="0:125", max_rss_mib=4096.0)
    oom_lines = format_finished_job(oom)
    assert any(ln.level == logging.WARNING and "ended abnormally" in ln.text for ln in oom_lines)

    ok = make_finished_job("21", state="COMPLETED", exit_code="0:0", max_rss_mib=0.0)
    ok_lines = build_report([], [ok], {})
    assert len(ok_lines) == 1
    assert "peak RSS 0.00 GiB" in ok_lines[0].text
