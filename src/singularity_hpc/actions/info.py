# Copyright 2026 Devansh Lodha. MIT License.
"""The `info` action: live cluster capacity, GPU release ETAs, queue status, QoS, and quota."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from singularity_hpc.parsers import (
    effective_active_usage,
    format_slurm_time,
    pending_gpu_demand,
)
from singularity_hpc.queries import fetch_cluster_snapshot

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence

    from singularity_hpc.models import ClusterJob, LustreQuota, NodeStatus, QosLimits
    from singularity_hpc.ssh import Session

QUOTA_WARN_RATIO = 0.75
QUOTA_CRITICAL_RATIO = 0.85
MAX_RELEASES_SHOWN = 3

logger = logging.getLogger(__name__)


def _is_single_node(node_list: str) -> bool:
    return bool(node_list) and "[" not in node_list and "," not in node_list


def _effective_gpu_target(qos: QosLimits) -> int | None:
    limits = [val for val in (qos.max_gpus, qos.max_gpus_per_job) if val is not None]
    return min(limits) if limits else None


def _running_gpu_releases(cluster_jobs: Sequence[ClusterJob]) -> list[ClusterJob]:
    """Return single-node running GPU jobs with finite time remaining, soonest first."""
    eligible = [
        job
        for job in cluster_jobs
        if job.state == "RUNNING"
        and job.gpus > 0
        and job.time_left_seconds is not None
        and _is_single_node(job.node_list)
    ]
    return sorted(
        eligible,
        key=lambda j: (
            j.time_left_seconds if j.time_left_seconds is not None else 0,
            j.node_list,
            j.user,
            j.job_id,
        ),
    )


def _seconds_until_free(node: NodeStatus, releases: Sequence[ClusterJob], want: int) -> int | None:
    """Seconds until `want` GPUs are free together on `node` (0 now, `None` if unavailable)."""
    if not node.is_allocatable or node.gpus_total < want:
        return None
    free = node.gpus_free
    if free >= want:
        return 0
    for job in releases:
        if job.node_list == node.name and job.time_left_seconds is not None:
            free += job.gpus
            if free >= want:
                return job.time_left_seconds
    return None


def _format_release_item(job: ClusterJob) -> str:
    remaining = format_slurm_time(job.time_left_seconds or 0)
    owner = f" ({job.user})" if job.user else ""
    return f"{job.node_list} +{job.gpus} in {remaining}{owner}"


def format_gpu_releases(
    nodes: Sequence[NodeStatus],
    cluster_jobs: Sequence[ClusterJob],
    together: int | None,
) -> str | None:
    """Summarize when running jobs' time limits free GPUs (upper bound; jobs often end early)."""
    releases = _running_gpu_releases(cluster_jobs)
    if not releases:
        return None
    soonest = ", ".join(_format_release_item(job) for job in releases[:MAX_RELEASES_SHOWN])
    extra = (
        f" (+{len(releases) - MAX_RELEASES_SHOWN} more)"
        if len(releases) > MAX_RELEASES_SHOWN
        else ""
    )
    text = f"GPUs free up (time limits): {soonest}{extra}"
    if together is not None and together > 1:
        times = [
            (wait, node.name)
            for node in nodes
            if (wait := _seconds_until_free(node, releases, together)) is not None
        ]
        if times and min(times)[0] > 0:
            seconds, name = min(times)
            text += f"; {together} on one node: {name} in {format_slurm_time(seconds)}"
    return text


def format_pending_summary(
    cluster_jobs: Sequence[ClusterJob], *, show_hint: bool = True
) -> str | None:
    """Summarize waiting jobs on the partition, or return `None` if the queue is empty."""
    pending_count, pending_gpus = pending_gpu_demand(cluster_jobs)
    if pending_count == 0:
        return None
    hint = " (pass --queue for details)" if show_hint else ""
    return f"Cluster queue: {pending_count} pending job(s) requesting {pending_gpus} GPU(s){hint}"


def _log_queue_details(cluster_jobs: Sequence[ClusterJob]) -> None:
    running = sorted(
        [j for j in cluster_jobs if j.state == "RUNNING" and j.gpus > 0],
        key=lambda j: (
            j.time_left_seconds is None,
            j.time_left_seconds or 0,
            j.node_list,
            j.user,
        ),
    )
    pending = [j for j in cluster_jobs if j.state == "PENDING"]
    for job in running:
        gpu_str = f"{job.gpus} GPU" if job.gpus == 1 else f"{job.gpus} GPUs"
        left = (
            f"{format_slurm_time(job.time_left_seconds)} left"
            if job.time_left_seconds is not None
            else "unlimited"
        )
        logger.info(
            "  running: %s | %s | %s | %s | %s",
            job.node_list or "n/a",
            gpu_str,
            left,
            job.user or "unknown",
            job.name,
        )
    for idx, job in enumerate(pending, start=1):
        gpu_str = f"{job.gpus} GPU" if job.gpus == 1 else f"{job.gpus} GPUs"
        logger.info(
            "  pending %d: %s | %s | %s | %s",
            idx,
            job.user or "unknown",
            job.name,
            gpu_str,
            job.reason or "None",
        )


def _log_quota(quota: LustreQuota | None, quota_gib: float) -> None:
    if quota is None:
        logger.warning("Lustre quota could not be read from lfs")
        return
    ratio = quota.used_gib / quota_gib
    msg = (
        f"Lustre storage: {quota.used_gib:.2f} / {quota_gib:.0f} GiB soft limit "
        f"({ratio * 100:.1f}%, {quota.files} files); files auto-delete 21 days after last update"
    )
    if ratio >= QUOTA_CRITICAL_RATIO:
        logger.warning("CRITICAL >=85%% quota: %s (admins may delete within 24h)", msg)
    elif ratio >= QUOTA_WARN_RATIO:
        logger.warning("WARNING >=75%% quota: %s (pull outputs and clean old scratch)", msg)
    else:
        logger.info("%s", msg)


def run_info(session: Session, args: argparse.Namespace) -> None:
    """Print per-node free resources, GPU release ETAs, queue summary, QoS limits, and quota."""
    snapshot = fetch_cluster_snapshot(session)
    nodes = snapshot.nodes
    qos = snapshot.qos
    show_queue = bool(getattr(args, "queue", False))

    logger.info(
        "Cluster (%s partition): %d/%d %s GPUs free, %d/%d CPUs free across %d nodes",
        session.config.partition,
        sum(n.gpus_free for n in nodes),
        sum(n.gpus_total for n in nodes),
        session.config.gpu_type,
        sum(n.cpus_free for n in nodes),
        sum(n.cpus_total for n in nodes),
        len(nodes),
    )
    for node in nodes:
        logger.info(
            "  %s [%s]: %d/%d GPUs free, %d/%d CPUs free, %.0f/%.0f GiB RAM free, load %.2f",
            node.name,
            node.state,
            node.gpus_free,
            node.gpus_total,
            node.cpus_free,
            node.cpus_total,
            node.free_mem_mib / 1024.0,
            node.real_mem_mib / 1024.0,
            node.cpu_load,
        )

    releases_line = format_gpu_releases(nodes, snapshot.cluster_jobs, _effective_gpu_target(qos))
    if releases_line is not None:
        logger.info("%s", releases_line)

    pending_line = format_pending_summary(snapshot.cluster_jobs, show_hint=not show_queue)
    if pending_line is not None:
        logger.info("%s", pending_line)

    if show_queue:
        _log_queue_details(snapshot.cluster_jobs)

    wall = (
        format_slurm_time(qos.max_wall_seconds) if qos.max_wall_seconds is not None else "unlimited"
    )
    used_cpus, used_gpus, active_count = effective_active_usage(snapshot.active)
    min_gpu_note = f", min {qos.min_gpus} GPU/job" if qos.min_gpus > 0 else ""
    flags_note = " [DenyOnLimit]" if qos.deny_on_limit else ""
    logger.info(
        "Your QoS (%s, account %s): using %d/%s CPUs, %d/%s GPUs, %d active jobs (max wall %s%s)%s",
        qos.name,
        qos.account,
        used_cpus,
        qos.max_cpus if qos.max_cpus is not None else "unlimited",
        used_gpus,
        qos.max_gpus if qos.max_gpus is not None else "unlimited",
        active_count,
        wall,
        min_gpu_note,
        flags_note,
    )
    _log_quota(snapshot.quota, session.config.quota_gib)
