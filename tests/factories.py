# Copyright 2026 Devansh Lodha. MIT License.
"""Deterministic in-memory object factories and shell syntax helpers for tests."""

from __future__ import annotations

import shutil
import subprocess

from singularity_hpc.config import ClusterConfig
from singularity_hpc.models import (
    ActiveJob,
    ClusterJob,
    ClusterSnapshot,
    FinishedJob,
    LustreQuota,
    NodeStatus,
    QosLimits,
)
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.ssh import Session


def assert_valid_bash(script: str) -> None:
    """Assert that `script` passes `bash -n` syntax validation."""
    bash = shutil.which("bash")
    assert bash is not None
    res = subprocess.run(  # noqa: S603
        [bash, "-n"], input=script, text=True, check=False, capture_output=True
    )
    assert res.returncode == 0, res.stderr


def make_session(
    project: str = "demo",
    user: str = "alice",
    config: ClusterConfig | None = None,
) -> Session:
    """Create a deterministic in-memory `Session` without touching SSH."""
    cfg = config or ClusterConfig(project=project)
    layout = RemoteLayout(base=cfg.base_root.format(user=user), project=cfg.project)
    return Session(config=cfg, user=user, layout=layout)


def make_standard_qos() -> QosLimits:
    """Return Singularity's verified `32c2g5dw` QoS limits."""
    return QosLimits(
        name="32c2g5dw",
        account="cse",
        max_cpus=32,
        max_gpus=2,
        max_wall_seconds=5 * 86400,
        max_jobs=None,
        max_submit=None,
        min_cpus=0,
        min_gpus=1,
        max_cpus_per_job=32,
        max_gpus_per_job=2,
        deny_on_limit=True,
    )


def make_node(
    name: str = "node1",
    *,
    state: str = "MIXED",
    cpus_alloc: int = 16,
    gpus_alloc: int = 1,
    free_mem_mib: int = 400_000,
) -> NodeStatus:
    """Create a realistic Singularity L40S `NodeStatus`."""
    return NodeStatus(
        name=name,
        state=state,
        cpus_total=128,
        cpus_alloc=cpus_alloc,
        gpus_total=4,
        gpus_alloc=gpus_alloc,
        real_mem_mib=515_146,
        free_mem_mib=free_mem_mib,
        alloc_mem_mib=0,
        cpu_load=8.5,
    )


def make_quota(used_gib: float = 40.0, files: int = 1200) -> LustreQuota:
    """Create a `LustreQuota` for `used_gib` GiB."""
    return LustreQuota(used_kbytes=int(used_gib * 1024 * 1024), files=files)


def make_active_job(  # noqa: PLR0913
    job_id: str = "101",
    *,
    name: str = "train",
    state: str = "RUNNING",
    cpus: int = 8,
    gpus: int = 1,
    elapsed: str = "00:10:00",
    time_limit: str = "02:00:00",
    reason: str = "None",
    node_list: str = "node1",
    work_dir: str = "/home/alice/singularity-hpc/projects/demo/code/abc123",
    stdout_path: str | None = None,
) -> ActiveJob:
    """Create a realistic `ActiveJob`."""
    resolved_stdout = (
        stdout_path
        if stdout_path is not None
        else f"{work_dir.split('/code/', 1)[0]}/logs/{name}-{job_id}.out"
    )
    return ActiveJob(
        job_id=job_id,
        name=name,
        state=state,
        partition="gpu",
        cpus=cpus,
        memory="32G",
        gres=f"gres/gpu:L40S:{gpus}" if gpus else "N/A",
        gpus=gpus,
        elapsed=elapsed,
        time_limit=time_limit,
        reason=reason,
        node_list=node_list,
        submit_time="2026-12-21T10:00:00",
        start_time="2026-12-21T10:00:05",
        work_dir=work_dir,
        stdout_path=resolved_stdout,
    )


def make_cluster_job(  # noqa: PLR0913
    job_id: str = "201",
    *,
    user: str = "alice",
    name: str = "train",
    state: str = "RUNNING",
    node_list: str = "node1",
    gpus: int = 1,
    time_left_seconds: int | None = 3600,
    reason: str = "None",
) -> ClusterJob:
    """Create a realistic partition-wide `ClusterJob`."""
    return ClusterJob(
        job_id=job_id,
        user=user,
        name=name,
        state=state,
        node_list=node_list,
        gpus=gpus,
        time_left_seconds=time_left_seconds,
        reason=reason,
    )


def make_snapshot(
    *,
    nodes: list[NodeStatus] | None = None,
    qos: QosLimits | None = None,
    active: list[ActiveJob] | None = None,
    quota: LustreQuota | None = None,
    cluster_jobs: list[ClusterJob] | None = None,
) -> ClusterSnapshot:
    """Create a `ClusterSnapshot` with sensible Singularity defaults."""
    return ClusterSnapshot(
        nodes=tuple(nodes if nodes is not None else [make_node()]),
        qos=qos if qos is not None else make_standard_qos(),
        active=tuple(active if active is not None else []),
        quota=quota,
        cluster_jobs=tuple(cluster_jobs if cluster_jobs is not None else []),
    )


def make_finished_job(  # noqa: PLR0913
    job_id: str = "101",
    *,
    name: str = "train",
    state: str = "COMPLETED",
    exit_code: str = "0:0",
    elapsed: str = "00:12:00",
    time_limit: str = "02:00:00",
    cpus: int = 8,
    gpus: int = 1,
    max_rss_mib: float | None = 2048.0,
    work_dir: str = "/home/alice/singularity-hpc/projects/demo/code/abc123",
) -> FinishedJob:
    """Create a realistic `FinishedJob`."""
    return FinishedJob(
        job_id=job_id,
        name=name,
        state=state,
        exit_code=exit_code,
        elapsed=elapsed,
        time_limit=time_limit,
        cpus=cpus,
        gpus=gpus,
        max_rss_mib=max_rss_mib,
        total_cpu="00:45:00",
        node_list="node1",
        work_dir=work_dir,
    )
