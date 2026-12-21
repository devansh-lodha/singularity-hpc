# Copyright 2026 Devansh Lodha. MIT License.
"""The `stop` action: cancel owned Slurm jobs via `scancel` after ownership verification."""

from __future__ import annotations

import logging
import shlex
from typing import TYPE_CHECKING

from singularity_hpc.queries import fetch_active_jobs, is_project_job
from singularity_hpc.slurm import JOB_ID_RE
from singularity_hpc.ssh import Session, run_remote

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)


def run_stop(session: Session, args: argparse.Namespace) -> None:
    """Cancel one or more active Slurm jobs belonging to the authenticated user.

    By default, refuses to cancel jobs outside the active project unless `--all` is passed.

    Raises:
        ValueError: If any job ID is malformed, not active, or outside the active project.
    """
    targets: list[str] = list(args.job_ids)
    for job_id in targets:
        if not JOB_ID_RE.fullmatch(job_id):
            msg = f"invalid Slurm job id {job_id!r}"
            raise ValueError(msg)

    active = fetch_active_jobs(session)
    by_id = {job.job_id: job for job in active}
    # Array base IDs also match individual `<base>_<task>` entries.
    base_matches = {job.job_id.split("_", 1)[0]: job for job in active}

    for job_id in targets:
        matched = by_id.get(job_id) or base_matches.get(job_id)
        if matched is None:
            msg = f"job {job_id} is not an active job of yours; nothing cancelled"
            raise ValueError(msg)
        if not args.all and not is_project_job(
            matched.work_dir, matched.stdout_path, session.layout
        ):
            msg = (
                f"job {job_id} belongs to another workspace ({matched.work_dir}); "
                "pass --all to cancel jobs outside the current project"
            )
            raise ValueError(msg)

    run_remote(session, [shlex.join(["scancel", *targets])])
    logger.info("cancelled job(s): %s", ", ".join(targets))
