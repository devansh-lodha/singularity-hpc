# Copyright 2026 Devansh Lodha. MIT License.
"""The `clean` action: guarded deletion inside `temp/`, `logs/`, or `code/<ref>`."""

from __future__ import annotations

import logging
import shlex
from typing import TYPE_CHECKING

from singularity_hpc.guards import check_clean_target
from singularity_hpc.queries import fetch_active_jobs, select_project_active
from singularity_hpc.ssh import Session, run_remote
from singularity_hpc.state import submission_lock

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)


def run_clean(session: Session, args: argparse.Namespace) -> None:
    """Delete an allowed scratch, log, or code-snapshot path inside the active project."""
    target, needs_idle = check_clean_target(session.layout, args.path)
    deletion = shlex.join(["rm", "-rf", "--", target])

    if not needs_idle:
        run_remote(session, [deletion])
    else:
        with submission_lock():
            active = select_project_active(
                fetch_active_jobs(session), session.layout, include_all=False
            )
            if active:
                ids = ", ".join(job.job_id for job in active)
                msg = (
                    f"active job(s) in project {session.layout.project!r} ({ids}); "
                    "wait until they finish before deleting under code/ or logs/"
                )
                raise ValueError(msg)
            run_remote(session, [deletion])

    logger.info("deleted %s", args.path)
