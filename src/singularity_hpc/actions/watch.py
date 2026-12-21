# Copyright 2026 Devansh Lodha. MIT License.
"""The `watch` action: rate-limited background monitor that wakes on any warning."""

from __future__ import annotations

import logging
import subprocess
import time
from typing import TYPE_CHECKING

from singularity_hpc.config import MIN_POLL_SECONDS
from singularity_hpc.queries import (
    fetch_active_jobs,
    fetch_finished_jobs,
    fetch_log_probes,
    select_project_active,
)
from singularity_hpc.report import build_report

if TYPE_CHECKING:
    import argparse

    from singularity_hpc.models import FinishedJob
    from singularity_hpc.ssh import Session

CONSECUTIVE_FAILURE_LIMIT = 3

logger = logging.getLogger(__name__)


def _matches_ended(job: FinishedJob, ended_ids: set[str], ended_bases: set[str]) -> bool:
    if job.job_id in ended_ids:
        return True
    base = job.job_id.split("_", 1)[0]
    return base in ended_bases


def run_watch(session: Session, args: argparse.Namespace) -> None:
    """Poll active jobs until none remain, or exit early on any warning (`--stop-on-warning`)."""
    interval = args.interval if args.interval is not None else session.config.poll_seconds
    if interval < MIN_POLL_SECONDS:
        msg = f"--interval must be at least {MIN_POLL_SECONDS}s, got {interval}s"
        raise ValueError(msg)

    seen_lines: set[str] = set()
    active_warnings: set[str] = set()
    tracked_ids: set[str] = set()
    failures = 0

    while True:
        try:
            all_active = fetch_active_jobs(session)
            active = select_project_active(all_active, session.layout, include_all=args.all)
            current_ids = {j.job_id for j in active}
            ended_ids = tracked_ids - current_ids
            tracked_ids |= current_ids

            finished: list[FinishedJob] = []
            if ended_ids:
                ended_bases = {eid.split("_[", 1)[0] for eid in ended_ids if "_[" in eid}
                recent = fetch_finished_jobs(session, days=2)
                finished = [j for j in recent if _matches_ended(j, ended_ids, ended_bases)]

            running_logs = [j.stdout_path for j in active if j.state == "RUNNING"]
            probes = fetch_log_probes(session, running_logs) if running_logs else {}
            lines = build_report(active, finished, probes)
        except subprocess.SubprocessError as err:
            failures += 1
            level = logging.WARNING if failures >= CONSECUTIVE_FAILURE_LIMIT else logging.INFO
            logger.log(level, "%d consecutive poll(s) failed: %s", failures, err)
            if args.stop_on_warning and failures >= CONSECUTIVE_FAILURE_LIMIT:
                msg = "watch stopped after 3 consecutive SSH/Slurm poll failures; run doctor"
                raise RuntimeError(msg) from err
            time.sleep(interval)
            continue

        failures = 0
        current_warnings = {
            line.text for line in lines if line.lasting and line.level > logging.INFO
        }
        seen_lines.difference_update(active_warnings - current_warnings)
        active_warnings = current_warnings

        fresh = [line for line in lines if line.lasting and line.text not in seen_lines]
        for line in fresh:
            logger.log(line.level, "%s", line.text)
            seen_lines.add(line.text)

        if args.stop_on_warning and any(line.level > logging.INFO for line in fresh):
            msg = "watch stopped at the warning above; inspect, resolve, then restart watch"
            raise RuntimeError(msg)

        if not active:
            logger.info("all watched jobs have finished")
            return

        time.sleep(interval)
