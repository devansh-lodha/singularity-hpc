# Copyright 2026 Devansh Lodha. MIT License.
"""Structured job status reporting and anomaly detection for `jobs` and `watch`."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from singularity_hpc.parsers import parse_slurm_time

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from singularity_hpc.models import ActiveJob, FinishedJob

NO_OUTPUT_WARN_SECONDS = 5 * 60
QUIET_WARN_SECONDS = 30 * 60
MAX_TAIL_CHARS = 160

BAD_TERMINAL_STATES = frozenset(
    {
        "BOOT_FAIL",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "TIMEOUT",
    }
)

STUCK_PENDING_REASONS = frozenset(
    {
        "BadConstraints",
        "DependencyNeverSatisfied",
        "InvalidAccount",
        "InvalidQOS",
        "JobHeldAdmin",
        "JobHeldUser",
        "LaunchFailed",
        "PartitionDown",
        "QOSMinGRES",
    }
)


@dataclass(frozen=True)
class ReportLine:
    """One formatted output line emitted by `jobs` or `watch`."""

    text: str
    level: int = logging.INFO
    lasting: bool = True


def _cancel_hint_id(job_id: str) -> str:
    """Return a valid `stop` target ID even for collapsed pending arrays (`8000_[0-11%2]`)."""
    if "_[" in job_id:
        return job_id.split("_[", 1)[0]
    return job_id


def format_active_job(
    job: ActiveJob,
    probe: tuple[bool, int, str] | None = None,
) -> list[ReportLine]:
    """Build status, progress, and warning lines for one active Slurm job."""
    gpu_str = f"{job.gpus} GPU" if job.gpus == 1 else f"{job.gpus} GPUs"
    node_str = f" on {job.node_list}" if job.node_list and job.node_list != "(null)" else ""
    header = (
        f"job {job.job_id} ({job.name}): {job.state}{node_str} | "
        f"{job.cpus} CPUs, {gpu_str}, req mem {job.memory} | "
        f"{job.elapsed} / {job.time_limit}"
    )
    lines = [ReportLine(header, lasting=job.state != "RUNNING")]

    if job.state == "PENDING" and job.reason and job.reason != "None":
        reason = job.reason.strip("()")
        if reason in STUCK_PENDING_REASONS:
            stop_id = _cancel_hint_id(job.job_id)
            lines.append(
                ReportLine(
                    f"job {job.job_id} ({job.name}): cannot start ({reason}); inspect or cancel "
                    f"with 'singularity-hpc stop {stop_id}'",
                    level=logging.WARNING,
                    lasting=True,
                )
            )
        else:
            lines.append(
                ReportLine(f"job {job.job_id} ({job.name}): waiting ({reason})", lasting=False)
            )

    if job.state == "RUNNING" and probe is not None:
        has_output, quiet_s, tail = probe
        elapsed_s = _safe_seconds(job.elapsed)
        if tail:
            lines.append(
                ReportLine(
                    f"job {job.job_id} ({job.name}): last log: {tail[:MAX_TAIL_CHARS]}",
                    lasting=False,
                )
            )
        if not has_output and elapsed_s >= NO_OUTPUT_WARN_SECONDS:
            lines.append(
                ReportLine(
                    f"job {job.job_id} ({job.name}): running for {job.elapsed} with no log output "
                    "yet; inspect with 'singularity-hpc show logs/...'",
                    level=logging.WARNING,
                    lasting=True,
                )
            )
        elif has_output and quiet_s >= QUIET_WARN_SECONDS:
            minutes = quiet_s // 60
            lines.append(
                ReportLine(
                    f"job {job.job_id} ({job.name}): log silent for {minutes} min; inspect log "
                    "and cancel if hung",
                    level=logging.WARNING,
                    lasting=True,
                )
            )
    return lines


def format_finished_job(job: FinishedJob) -> list[ReportLine]:
    """Build summary and failure warning lines for one completed `sacct` job."""
    rss_str = f"{job.max_rss_mib / 1024:.2f} GiB" if job.max_rss_mib is not None else "n/a"
    gpu_str = f"{job.gpus} GPU" if job.gpus == 1 else f"{job.gpus} GPUs"
    base_state = job.state.split()[0]
    summary = (
        f"job {job.job_id} ({job.name}): {job.state} (exit {job.exit_code}) | "
        f"{job.elapsed} / {job.time_limit} | {job.cpus} CPUs, {gpu_str} | "
        f"peak RSS {rss_str} | node {job.node_list or 'n/a'}"
    )
    lines = [ReportLine(summary, lasting=True)]
    if base_state in BAD_TERMINAL_STATES or (base_state == "COMPLETED" and job.exit_code != "0:0"):
        lines.append(
            ReportLine(
                f"job {job.job_id} ({job.name}): ended abnormally ({job.state}, exit "
                f"{job.exit_code}); read its log with 'singularity-hpc show logs/...'",
                level=logging.WARNING,
                lasting=True,
            )
        )
    return lines


def build_report(
    active: Sequence[ActiveJob],
    finished: Sequence[FinishedJob],
    probes: Mapping[str, tuple[bool, int, str]],
) -> list[ReportLine]:
    """Combine active and finished job lines into a single ordered report."""
    lines: list[ReportLine] = []
    for job in active:
        lines.extend(format_active_job(job, probes.get(job.stdout_path)))
    for job in finished:
        lines.extend(format_finished_job(job))
    return lines


def _safe_seconds(duration: str) -> int:
    try:
        return parse_slurm_time(duration)
    except ValueError:
        return 0
