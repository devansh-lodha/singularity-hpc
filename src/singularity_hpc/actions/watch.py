# Copyright 2026 Devansh Lodha. MIT License.
"""The `watch` action: rate-limited background monitor that wakes on new warnings."""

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
    is_project_job,
)
from singularity_hpc.report import build_report

if TYPE_CHECKING:
    import argparse

    from singularity_hpc.ssh import Session

CONSECUTIVE_FAILURE_LIMIT = 3

logger = logging.getLogger(__name__)


def run_watch(session: Session, args: argparse.Namespace) -> None:
    """Poll active jobs until none remain, or exit early on a new warning (`--stop-on-warning`).

    Raises:
        ValueError: If `--interval` is below `MIN_POLL_SECONDS`.
        RuntimeError: Under `--stop-on-warning`, when a new warning fires or 3 polls fail in a row.
    """
    interval = args.interval if args.interval is not None else session.config.poll_seconds
    if interval < MIN_POLL_SECONDS:
        msg = f"--interval must be at least {MIN_POLL_SECONDS}s, got {interval}s"
        raise ValueError(msg)

    seen_lines: set[str] = set()
    active_warnings: set[str] = set()
    tracked_ids: set[str] = set()
    first = True
    failures = 0

    while True:
        try:
            all_active = fetch_active_jobs(session)
            active = (
                all_active
                if args.all
                else [
                    j
                    for j in all_active
                    if is_project_job(j.work_dir, j.stdout_path, session.layout)
                ]
            )
            current_ids = {j.job_id for j in active}
            ended_ids = tracked_ids - current_ids
            tracked_ids |= current_ids

            finished = []
            if ended_ids:
                recent = fetch_finished_jobs(session, days=2)
                finished = [j for j in recent if j.job_id in ended_ids]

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
        # Allow a cleared warning to fire again if the condition recurs later.
        seen_lines.difference_update(active_warnings - current_warnings)
        active_warnings = current_warnings

        fresh = [line for line in lines if line.lasting and line.text not in seen_lines]
        for line in fresh:
            logger.log(line.level, "%s", line.text)
            seen_lines.add(line.text)

        if args.stop_on_warning and not first and any(line.level > logging.INFO for line in fresh):
            msg = "watch stopped at the warning above; inspect, resolve, then restart watch"
            raise RuntimeError(msg)

        if not active:
            logger.info("all watched jobs have finished")
            return

        first = False
        time.sleep(interval)
