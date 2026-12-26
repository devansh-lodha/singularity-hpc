# Copyright 2026 Devansh Lodha. MIT License.
"""Immutable data models shared across parsers, batch validation, queries, and reporting."""

from __future__ import annotations

from dataclasses import dataclass

UNAVAILABLE_NODE_STATES = frozenset(
    {"DOWN", "DRAIN", "DRAINED", "DRAINING", "FAIL", "FAILING", "MAINT", "NOT_RESPONDING"}
)


@dataclass(frozen=True)
class NodeStatus:
    """Live resource state of one Slurm compute node."""

    name: str
    state: str
    cpus_total: int
    cpus_alloc: int
    gpus_total: int
    gpus_alloc: int
    real_mem_mib: int
    free_mem_mib: int
    alloc_mem_mib: int
    cpu_load: float

    @property
    def cpus_free(self) -> int:
        """Unallocated Slurm CPUs (hardware threads) on this node."""
        return max(0, self.cpus_total - self.cpus_alloc)

    @property
    def gpus_free(self) -> int:
        """Unallocated GPUs on this node."""
        return max(0, self.gpus_total - self.gpus_alloc)

    @property
    def is_allocatable(self) -> bool:
        """Whether Slurm can schedule new jobs onto this node."""
        tokens = {part.upper() for part in self.state.split("+")}
        return not (tokens & UNAVAILABLE_NODE_STATES)


@dataclass(frozen=True)
class QosLimits:
    """Effective Slurm per-user QoS limits queried from `sacctmgr`."""

    name: str
    account: str
    max_cpus: int | None
    max_gpus: int | None
    max_wall_seconds: int | None
    max_jobs: int | None
    max_submit: int | None
    min_cpus: int = 0
    min_gpus: int = 0
    max_cpus_per_job: int | None = None
    max_gpus_per_job: int | None = None
    deny_on_limit: bool = False


@dataclass(frozen=True)
class LustreQuota:
    """Live Lustre usage for the user on `/iitgn`."""

    used_kbytes: int
    files: int

    @property
    def used_gib(self) -> float:
        """Used storage in binary GiB."""
        return self.used_kbytes / (1024 * 1024)


@dataclass(frozen=True)
class ActiveJob:
    """One queued or running job from `squeue`."""

    job_id: str
    name: str
    state: str
    partition: str
    cpus: int
    memory: str
    gres: str
    gpus: int
    elapsed: str
    time_limit: str
    reason: str
    node_list: str
    submit_time: str
    start_time: str
    work_dir: str
    stdout_path: str


@dataclass(frozen=True)
class FinishedJob:
    """One completed, failed, or cancelled job aggregated from `sacct`."""

    job_id: str
    name: str
    state: str
    exit_code: str
    elapsed: str
    time_limit: str
    cpus: int
    gpus: int
    max_rss_mib: float | None
    total_cpu: str
    node_list: str
    work_dir: str


@dataclass(frozen=True)
class ClusterJob:
    """One running or pending job on the target partition from cluster-wide `squeue`."""

    job_id: str
    user: str
    name: str
    state: str
    node_list: str
    gpus: int
    time_left_seconds: int | None
    reason: str


@dataclass(frozen=True)
class ClusterSnapshot:
    """Batched cluster state returned from a single login-node SSH call."""

    nodes: tuple[NodeStatus, ...]
    qos: QosLimits
    active: tuple[ActiveJob, ...]
    quota: LustreQuota | None
    cluster_jobs: tuple[ClusterJob, ...] = ()


@dataclass(frozen=True)
class JobSpec:
    """Validated specification for one non-interactive Slurm batch submission."""

    name: str
    cpus: int
    gpus: int
    mem: str
    walltime: str
    command: tuple[str, ...]
    workdir: str | None = None
    array: str | None = None
    after: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    offline: bool = False
    keep_env: bool = False
