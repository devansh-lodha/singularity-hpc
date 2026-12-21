# Copyright 2026 Devansh Lodha. MIT License.
"""The `info` action: live cluster capacity, QoS limits, and Lustre quota."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from singularity_hpc.queries import (
    fetch_active_jobs,
    fetch_lustre_quota,
    fetch_nodes,
    fetch_qos,
)
from singularity_hpc.slurm import effective_active_usage, format_slurm_time

if TYPE_CHECKING:
    import argparse

    from singularity_hpc.ssh import Session

QUOTA_WARN_RATIO = 0.75
QUOTA_CRITICAL_RATIO = 0.85

logger = logging.getLogger(__name__)


def run_info(session: Session, _args: argparse.Namespace) -> None:
    """Print per-node free GPUs/CPUs/RAM, live user QoS limits, and Lustre usage."""
    nodes = fetch_nodes(session)
    qos = fetch_qos(session)
    active = fetch_active_jobs(session)
    quota = fetch_lustre_quota(session)

    total_free_gpus = sum(n.gpus_free for n in nodes)
    total_gpus = sum(n.gpus_total for n in nodes)
    total_free_cpus = sum(n.cpus_free for n in nodes)
    total_cpus = sum(n.cpus_total for n in nodes)

    logger.info(
        "Cluster (%s partition): %d/%d %s GPUs free, %d/%d CPUs free across %d nodes",
        session.config.partition,
        total_free_gpus,
        total_gpus,
        session.config.gpu_type,
        total_free_cpus,
        total_cpus,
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

    wall = (
        format_slurm_time(qos.max_wall_seconds) if qos.max_wall_seconds is not None else "unlimited"
    )
    used_cpus, used_gpus, active_count = effective_active_usage(active)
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

    if quota is None:
        logger.warning("Lustre quota could not be read from lfs")
        return

    ratio = quota.used_gib / session.config.quota_gib
    msg = (
        f"Lustre storage: {quota.used_gib:.2f} / {session.config.quota_gib:.0f} GiB soft limit "
        f"({ratio * 100:.1f}%, {quota.files} files); files auto-delete 21 days after last update"
    )
    if ratio >= QUOTA_CRITICAL_RATIO:
        logger.warning("CRITICAL >=85%% quota: %s (admins may delete within 24h)", msg)
    elif ratio >= QUOTA_WARN_RATIO:
        logger.warning("WARNING >=75%% quota: %s (pull outputs and clean old scratch)", msg)
    else:
        logger.info("%s", msg)
