# Copyright 2026 Devansh Lodha. MIT License.
"""The `jobs` action: list active and optionally finished Slurm jobs with warnings."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from singularity_hpc.queries import (
    fetch_active_jobs,
    fetch_finished_jobs,
    fetch_log_probes,
    is_project_job,
    select_project_active,
)
from singularity_hpc.report import build_report

if TYPE_CHECKING:
    import argparse

    from singularity_hpc.ssh import Session

logger = logging.getLogger(__name__)


def run_jobs(session: Session, args: argparse.Namespace) -> None:
    """Display active jobs (and recent finished jobs with `--finished`) plus anomaly warnings."""
    if args.days < 1:
        msg = f"--days must be at least 1, got {args.days}"
        raise ValueError(msg)

    all_active = fetch_active_jobs(session)
    active = select_project_active(all_active, session.layout, include_all=args.all)

    finished = []
    if args.finished:
        raw_finished = fetch_finished_jobs(session, days=args.days)
        finished = (
            raw_finished
            if args.all
            else [j for j in raw_finished if is_project_job(j.work_dir, "", session.layout)]
        )

    running_logs = [j.stdout_path for j in active if j.state == "RUNNING"]
    probes = fetch_log_probes(session, running_logs) if running_logs else {}
    lines = build_report(active, finished, probes)

    if not lines:
        scope = "across all projects" if args.all else f"in project {session.layout.project!r}"
        logger.info("no jobs found %s", scope)
    else:
        for line in lines:
            logger.log(line.level, "%s", line.text)

    if not args.all and len(all_active) > len(active):
        other = len(all_active) - len(active)
        logger.info(
            "note: %d other active job(s) running outside project %r (pass --all to view)",
            other,
            session.layout.project,
        )
