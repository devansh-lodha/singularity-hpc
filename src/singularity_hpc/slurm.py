# Copyright 2026 Devansh Lodha. MIT License.
"""Slurm 24.05 parsers, limit validation, and batch script generation for Singularity.

Singularity's Slurm installation does not include the `serializer/json` plugin, so every query
uses deterministic parsable text formats (`scontrol show node -o`, `squeue -h -o`,
`sacct -n -P`, `sacctmgr -n -P`, and `lfs quota`).
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from singularity_hpc.guards import check_command_safe
from singularity_hpc.paths import RemoteLayout, resolve_inside
from singularity_hpc.ssh import CLEARED_ENV_VARS, THREAD_ENV_VARS, workspace_env

if TYPE_CHECKING:
    from collections.abc import Sequence

    from singularity_hpc.config import ClusterConfig

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

JOB_ID_RE = re.compile(r"^\d+(?:_\d+)?$")
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MEM_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGT])(?:i?B)?$", re.IGNORECASE)
SLURM_TIME_RE = re.compile(r"^(?:(\d+)-)?(\d+):(\d{2})(?::(\d{2}))?$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ARRAY_SPEC_RE = re.compile(r"^[0-9,\-:]+(?:%(\d+))?$")

# Fixed `|`-delimited squeue -O format (zero field-width truncation, includes real StdOut).
SQUEUE_FORMAT = (
    "JobArrayID:|,Name:|,State:|,Partition:|,NumCPUs:|,MinMemory:|,tres-per-node:|,"
    "TimeUsed:|,TimeLimit:|,Reason:|,NodeList:|,SubmitTime:|,StartTime:|,WorkDir:|,StdOut:"
)
SACCT_FIELDS = (
    "JobID,JobName,State,ExitCode,Elapsed,Timelimit,AllocTRES,MaxRSS,TotalCPU,NodeList,WorkDir"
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
    elapsed: str
    time_limit: str
    reason: str
    node_list: str
    submit_time: str
    start_time: str
    work_dir: str
    stdout_path: str

    @property
    def gpus(self) -> int:
        """Number of GPUs requested by this job."""
        return parse_gres_gpu_count(self.gres)


@dataclass(frozen=True)
class FinishedJob:
    """One completed/failed/cancelled job aggregated from `sacct`."""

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
class JobSpec:
    """Validated specification for a single Slurm batch submission."""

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


def parse_tres_map(raw: str) -> dict[str, str]:
    """Parse a Slurm TRES string such as `cpu=32,gres/gpu=2,mem=515146M`."""
    entries: dict[str, str] = {}
    for item in raw.split(","):
        if "=" in item:
            key, value = item.split("=", 1)
            entries[key.strip()] = value.strip()
    return entries


def parse_gres_gpu_count(raw: str) -> int:
    """Extract GPU count from Slurm GRES strings like `gpu:L40S:2` or `gres/gpu:1`."""
    cleaned = raw.strip()
    if not cleaned or cleaned in {"N/A", "(null)", "none"}:
        return 0
    for item in cleaned.split(","):
        if "gpu" in item.lower():
            tail = item.rsplit(":", 1)[-1].split("(")[0]
            if tail.isdigit():
                return int(tail)
    return 0


def parse_slurm_time(text: str) -> int:
    """Parse a Slurm duration (`D-HH:MM:SS`, `HH:MM:SS`, or `MM:SS`) into seconds.

    Raises:
        ValueError: If the duration string is invalid or non-positive.
    """
    cleaned = text.strip()
    match = SLURM_TIME_RE.fullmatch(cleaned)
    if match is None:
        msg = f"invalid Slurm time {text!r}: expected HH:MM:SS or D-HH:MM:SS"
        raise ValueError(msg)
    days_s, first_s, second_s, third_s = match.groups()
    if days_s is not None and third_s is None:
        # `D-HH:MM` format.
        days, hours, minutes, seconds = int(days_s), int(first_s), int(second_s), 0
    elif third_s is None:
        # `MM:SS` format.
        days, hours, minutes, seconds = 0, 0, int(first_s), int(second_s)
    else:
        days = int(days_s) if days_s is not None else 0
        hours, minutes, seconds = int(first_s), int(second_s), int(third_s)
    total = (
        days * SECONDS_PER_DAY + hours * SECONDS_PER_HOUR + minutes * SECONDS_PER_MINUTE + seconds
    )
    if total <= 0:
        msg = f"Slurm time must be positive, got {text!r}"
        raise ValueError(msg)
    return total


def format_slurm_time(seconds: int) -> str:
    """Format a positive duration in seconds into Slurm `D-HH:MM:SS` or `HH:MM:SS`."""
    days, rem = divmod(seconds, SECONDS_PER_DAY)
    hours, rem = divmod(rem, SECONDS_PER_HOUR)
    minutes, secs = divmod(rem, SECONDS_PER_MINUTE)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_mem_mib(text: str) -> float:
    """Parse a Slurm memory string such as `64G`, `512M`, or `1024K` into MiB.

    Raises:
        ValueError: If the memory specification is malformed or non-positive.
    """
    cleaned = text.strip()
    match = MEM_RE.fullmatch(cleaned)
    if match is None:
        msg = f"invalid memory size {text!r}: expected e.g. 16G, 64G, or 4096M"
        raise ValueError(msg)
    amount = float(match.group(1))
    if amount <= 0:
        msg = f"memory size must be positive, got {text!r}"
        raise ValueError(msg)
    unit = match.group(2).upper()
    multipliers = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}
    return amount * multipliers[unit]


def parse_array_concurrency(spec: str) -> int:
    """Return the maximum concurrent tasks implied by a Slurm `--array` spec.

    Examples:
        `0-15%2` -> `2`, `0-3` -> `4`, `1,3,5` -> `3`, `0-10:2` -> `6`.

    Raises:
        ValueError: If the array spec is malformed.
    """
    cleaned = spec.strip()
    match = ARRAY_SPEC_RE.fullmatch(cleaned)
    if match is None:
        msg = f"invalid Slurm --array spec {spec!r}: expected e.g. '0-15%2' or '0-3'"
        raise ValueError(msg)
    cap_str = match.group(1)
    body = cleaned.split("%", 1)[0]
    total = 0
    for part in body.split(","):
        if not part:
            msg = f"invalid Slurm --array spec {spec!r}"
            raise ValueError(msg)
        if "-" in part:
            range_part, *step_parts = part.split(":")
            start_s, end_s = range_part.split("-", 1)
            start, end = int(start_s), int(end_s)
            step = int(step_parts[0]) if step_parts else 1
            if end < start or step < 1:
                msg = f"invalid range in Slurm --array spec {spec!r}"
                raise ValueError(msg)
            total += ((end - start) // step) + 1
        else:
            int(part)
            total += 1
    if total < 1:
        msg = f"empty Slurm --array spec {spec!r}"
        raise ValueError(msg)
    if cap_str is not None:
        cap = int(cap_str)
        if cap < 1:
            msg = f"array concurrency cap must be >= 1 in {spec!r}"
            raise ValueError(msg)
        return min(total, cap)
    return total


def parse_nodes(text: str) -> list[NodeStatus]:
    """Parse `scontrol show node -o` output into structured `NodeStatus` objects."""
    nodes: list[NodeStatus] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or "NodeName=" not in line:
            continue
        kv: dict[str, str] = {}
        for token in line.split():
            if "=" in token:
                key, value = token.split("=", 1)
                kv[key] = value
        cfg_tres = parse_tres_map(kv.get("CfgTRES", ""))
        alloc_tres = parse_tres_map(kv.get("AllocTRES", ""))
        gpus_total = int(cfg_tres.get("gres/gpu", "0") or 0)
        if gpus_total == 0:
            gpus_total = parse_gres_gpu_count(kv.get("Gres", ""))
        gpus_alloc = int(alloc_tres.get("gres/gpu", "0") or 0)
        free_raw = kv.get("FreeMem", "0")
        load_raw = kv.get("CPULoad", "0")
        nodes.append(
            NodeStatus(
                name=kv["NodeName"],
                state=kv.get("State", "UNKNOWN"),
                cpus_total=int(kv.get("CPUTot", "0")),
                cpus_alloc=int(kv.get("CPUAlloc", "0")),
                gpus_total=gpus_total,
                gpus_alloc=gpus_alloc,
                real_mem_mib=int(kv.get("RealMemory", "0")),
                free_mem_mib=int(free_raw) if free_raw.isdigit() else 0,
                alloc_mem_mib=int(kv.get("AllocMem", "0")),
                cpu_load=float(load_raw) if _is_float(load_raw) else 0.0,
            )
        )
    return nodes


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _parse_qos_row(parts: list[str], account: str) -> QosLimits:
    """Parse either 8-column or legacy 5-column `sacctmgr -n -P show qos` row."""
    qos_name = parts[0]
    if len(parts) >= 8:  # noqa: PLR2004
        max_job_tres = parse_tres_map(parts[1])
        max_user_tres = parse_tres_map(parts[2])
        min_tres = parse_tres_map(parts[3])
        wall_raw, jobs_raw, submit_raw, flags_raw = parts[4], parts[5], parts[6], parts[7]
    else:
        max_job_tres = {}
        max_user_tres = parse_tres_map(parts[1])
        min_tres = {}
        wall_raw, jobs_raw, submit_raw, flags_raw = parts[2], parts[3], parts[4], ""

    return QosLimits(
        name=qos_name,
        account=account,
        max_cpus=_opt_int(max_user_tres.get("cpu")),
        max_gpus=_opt_int(max_user_tres.get("gres/gpu")),
        max_wall_seconds=parse_slurm_time(wall_raw) if wall_raw else None,
        max_jobs=_opt_int(jobs_raw),
        max_submit=_opt_int(submit_raw),
        min_cpus=_opt_int(min_tres.get("cpu")) or 0,
        min_gpus=_opt_int(min_tres.get("gres/gpu")) or 0,
        max_cpus_per_job=_opt_int(max_job_tres.get("cpu")),
        max_gpus_per_job=_opt_int(max_job_tres.get("gres/gpu")),
        deny_on_limit="DenyOnLimit" in flags_raw.split(","),
    )


def _opt_int(raw: str | None) -> int | None:
    if raw is not None and raw.isdigit():
        return int(raw)
    return None


def parse_qos(assoc_text: str, qos_text: str) -> QosLimits:
    """Parse user association and QoS table from `sacctmgr -n -P` outputs."""
    account = "unknown"
    qos_name = "normal"
    for raw in assoc_text.splitlines():
        parts = raw.strip().split("|")
        if len(parts) >= 5 and parts[0]:  # noqa: PLR2004
            account = parts[1] or account
            qos_name = parts[4] or parts[3].split(",")[0] or qos_name
            break

    for raw in qos_text.splitlines():
        parts = raw.strip().split("|")
        if len(parts) >= 5 and parts[0] == qos_name:  # noqa: PLR2004
            return _parse_qos_row(parts, account)

    return QosLimits(
        name=qos_name,
        account=account,
        max_cpus=None,
        max_gpus=None,
        max_wall_seconds=None,
        max_jobs=None,
        max_submit=None,
    )


def parse_lustre_quota(text: str) -> LustreQuota | None:
    """Parse `lfs quota -u "$USER" /iitgn` output into exact kbytes and file count."""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped.startswith("/"):
            continue
        parts = stripped.split()
        if len(parts) >= 6:  # noqa: PLR2004
            kbytes = int(parts[1].rstrip("*"))
            files = int(parts[5].rstrip("*"))
            return LustreQuota(used_kbytes=kbytes, files=files)
    return None


def expand_slurm_log_path(template: str, job_id: str, job_name: str) -> str:
    """Expand Slurm filename tokens (`%j`, `%A`, `%a`, `%x`) in an `squeue` `StdOut` path."""
    cleaned = template.strip()
    if not cleaned or cleaned in {"(null)", "N/A"}:
        return ""
    if "_" in job_id:
        base_id, task_id = job_id.split("_", 1)
    else:
        base_id, task_id = job_id, ""
    out = cleaned.replace("%x", job_name).replace("%A", base_id).replace("%j", job_id)
    if task_id and not task_id.startswith("["):
        out = out.replace("%a", task_id)
    return out


def effective_active_usage(active_jobs: Sequence[ActiveJob]) -> tuple[int, int, int]:
    """Return `(used_cpus, used_gpus, active_count)` excluding array-throttled pending rows.

    Slurm lists throttled array tasks (`JobArrayTaskLimit`) alongside running tasks, which would
    otherwise double-count CPUs and GPUs already bounded by `%K`.
    """
    counted = [
        job
        for job in active_jobs
        if not (job.state == "PENDING" and job.reason.strip("()") == "JobArrayTaskLimit")
    ]
    return (
        sum(job.cpus for job in counted),
        sum(job.gpus for job in counted),
        len(counted),
    )


def parse_squeue(text: str) -> list[ActiveJob]:
    """Parse `squeue -h -O SQUEUE_FORMAT` output into `ActiveJob` records."""
    jobs: list[ActiveJob] = []
    expected_fields = 15
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("|", expected_fields - 1)
        if len(parts) < expected_fields:
            continue
        job_id = parts[0].strip()
        name = parts[1].strip()
        jobs.append(
            ActiveJob(
                job_id=job_id,
                name=name,
                state=parts[2].strip(),
                partition=parts[3].strip(),
                cpus=int(parts[4].strip() or "0"),
                memory=parts[5].strip(),
                gres=parts[6].strip(),
                elapsed=parts[7].strip(),
                time_limit=parts[8].strip(),
                reason=parts[9].strip(),
                node_list=parts[10].strip(),
                submit_time=parts[11].strip(),
                start_time=parts[12].strip(),
                work_dir=parts[13].strip(),
                stdout_path=expand_slurm_log_path(parts[14], job_id, name),
            )
        )
    return jobs


def _collect_sacct_rows(
    text: str,
) -> tuple[list[str], dict[str, dict[str, str]], dict[str, float], dict[str, str]]:
    parents: dict[str, dict[str, str]] = {}
    batch_rss: dict[str, float] = {}
    batch_cpu: dict[str, str] = {}
    order: list[str] = []
    expected_fields = 11

    for raw in text.splitlines():
        parts = raw.split("|") if raw.strip() else []
        if len(parts) < expected_fields:
            continue
        job_id = parts[0].strip()
        if "." in job_id:
            parent_id, step = job_id.split(".", 1)
            if step == "batch":
                if parts[7].strip():
                    batch_rss[parent_id] = _parse_sacct_rss_mib(parts[7].strip())
                if parts[8].strip():
                    batch_cpu[parent_id] = parts[8].strip()
            continue
        if job_id not in parents:
            order.append(job_id)
        parents[job_id] = {
            "name": parts[1].strip(),
            "state": parts[2].strip(),
            "exit_code": parts[3].strip(),
            "elapsed": parts[4].strip(),
            "time_limit": parts[5].strip(),
            "alloc_tres": parts[6].strip(),
            "max_rss": parts[7].strip(),
            "total_cpu": parts[8].strip(),
            "node_list": parts[9].strip(),
            "work_dir": parts[10].strip(),
        }
    return order, parents, batch_rss, batch_cpu


def parse_sacct(text: str) -> list[FinishedJob]:
    """Parse `sacct -n -P --format=SACCT_FIELDS` and merge `.batch` step metrics."""
    order, parents, batch_rss, batch_cpu = _collect_sacct_rows(text)
    results: list[FinishedJob] = []
    for job_id in order:
        row = parents[job_id]
        tres = parse_tres_map(row["alloc_tres"])
        rss = batch_rss.get(job_id)
        if rss is None and row["max_rss"]:
            rss = _parse_sacct_rss_mib(row["max_rss"])
        results.append(
            FinishedJob(
                job_id=job_id,
                name=row["name"],
                state=row["state"],
                exit_code=row["exit_code"],
                elapsed=row["elapsed"],
                time_limit=row["time_limit"],
                cpus=int(tres.get("cpu", "0") or 0),
                gpus=int(tres.get("gres/gpu", "0") or 0),
                max_rss_mib=rss,
                total_cpu=batch_cpu.get(job_id) or row["total_cpu"],
                node_list=row["node_list"],
                work_dir=row["work_dir"],
            )
        )
    return results


def _parse_sacct_rss_mib(raw: str) -> float:
    cleaned = raw.strip()
    if cleaned.isdigit():
        return int(cleaned) / (1024 * 1024)
    return parse_mem_mib(cleaned)


def _validate_static_spec(spec: JobSpec) -> tuple[list[str], int | None, int]:
    problems: list[str] = []
    if not JOB_NAME_RE.fullmatch(spec.name):
        problems.append(
            f"invalid job name {spec.name!r}: use letters, digits, '.', '_', '-' (max 64 chars)"
        )
    if spec.cpus < 1:
        problems.append(f"--cpus must be at least 1, got {spec.cpus}")
    if spec.gpus < 0:
        problems.append(f"--gpus cannot be negative, got {spec.gpus}")

    for check in (lambda: parse_mem_mib(spec.mem), lambda: check_command_safe(spec.command)):
        try:
            check()
        except ValueError as err:
            problems.append(str(err))

    wall_seconds: int | None = None
    try:
        wall_seconds = parse_slurm_time(spec.walltime)
    except ValueError as err:
        problems.append(str(err))

    problems.extend(
        f"invalid --after job id {dep!r}" for dep in spec.after if not JOB_ID_RE.fullmatch(dep)
    )
    problems.extend(
        f"invalid --env variable name {key!r}"
        for key, _ in spec.env
        if not ENV_KEY_RE.fullmatch(key)
    )

    concurrency = 1
    if spec.array is not None:
        try:
            concurrency = parse_array_concurrency(spec.array)
        except ValueError as err:
            problems.append(str(err))
    return problems, wall_seconds, concurrency


def _validate_qos_per_job(spec: JobSpec, qos: QosLimits) -> list[str]:
    problems: list[str] = []
    if qos.min_gpus > 0 and spec.gpus < qos.min_gpus:
        problems.append(
            f"QoS {qos.name} requires at least {qos.min_gpus} GPU per job "
            f"(MinTRES gres/gpu={qos.min_gpus}); pass --gpus {qos.min_gpus} or higher"
        )
    if qos.min_cpus > 0 and spec.cpus < qos.min_cpus:
        problems.append(
            f"QoS {qos.name} requires at least {qos.min_cpus} CPUs per job "
            f"(MinTRES cpu={qos.min_cpus})"
        )
    if qos.max_cpus_per_job is not None and spec.cpus > qos.max_cpus_per_job:
        problems.append(f"--cpus {spec.cpus} exceeds per-job limit {qos.max_cpus_per_job}")
    if qos.max_gpus_per_job is not None and spec.gpus > qos.max_gpus_per_job:
        problems.append(f"--gpus {spec.gpus} exceeds per-job limit {qos.max_gpus_per_job}")
    return problems


def validate_job_spec(
    spec: JobSpec,
    qos: QosLimits,
    active_jobs: Sequence[ActiveJob],
    config: ClusterConfig,
) -> list[str]:
    """Return every limit or policy violation for `spec` before invoking `sbatch`.

    Checks static constraints (job name, positive CPUs, non-negative GPUs, valid memory and
    walltime, safe non-interactive command, valid `--after` IDs and `--env` keys) and live
    resource limits (per-user QoS `MinTRES` / `MaxTRESPU` plus tighter local ceilings).
    """
    problems, wall_seconds, concurrency = _validate_static_spec(spec)
    problems.extend(_validate_qos_per_job(spec, qos))

    cpu_cap = _tightest(qos.max_cpus, config.max_cpus)
    gpu_cap = _tightest(qos.max_gpus, config.max_gpus)
    job_cap = _tightest(qos.max_jobs, config.max_jobs)
    wall_cap = _tightest(
        qos.max_wall_seconds,
        int(config.max_hours * SECONDS_PER_HOUR) if config.max_hours is not None else None,
    )

    used_cpus, used_gpus, used_jobs = effective_active_usage(active_jobs)
    new_cpus = spec.cpus * concurrency
    new_gpus = spec.gpus * concurrency

    if cpu_cap is not None and used_cpus + new_cpus > cpu_cap:
        problems.append(
            f"CPUs would reach {used_cpus + new_cpus} ({used_cpus} active + {new_cpus} requested), "
            f"above limit {cpu_cap}"
        )
    if gpu_cap is not None and used_gpus + new_gpus > gpu_cap:
        problems.append(
            f"GPUs would reach {used_gpus + new_gpus} ({used_gpus} active + {new_gpus} requested), "
            f"above limit {gpu_cap}"
        )
    if job_cap is not None and used_jobs + concurrency > job_cap:
        problems.append(f"active jobs would reach {used_jobs + concurrency}, above limit {job_cap}")
    if wall_cap is not None and wall_seconds is not None and wall_seconds > wall_cap:
        problems.append(f"walltime {spec.walltime} exceeds limit {format_slurm_time(wall_cap)}")
    return problems


def _tightest(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def render_batch_script(spec: JobSpec, layout: RemoteLayout, config: ClusterConfig) -> str:
    """Render a complete, deterministic `#SBATCH` batch script for Singularity.

    Site rules enforced by construction:
    - Never emits `--nodelist` or `--nodes`.
    - Always sets `--mail-type=NONE`.
    - Always uses `--gres=gpu:<gpu_type>:<n>` when GPUs are requested.
    - Caps thread-pool env vars to requested CPUs and pins caches inside the shared workspace.
    """
    workdir = (
        resolve_inside(layout.project_dir, spec.workdir)
        if spec.workdir is not None
        else layout.project_dir
    )
    log_pattern = (
        f"{layout.logs_dir}/{spec.name}-%A_%a.out"
        if spec.array is not None
        else f"{layout.logs_dir}/{spec.name}-%j.out"
    )
    lines: list[str] = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={spec.name}",
        f"#SBATCH --partition={config.partition}",
        f"#SBATCH --cpus-per-task={spec.cpus}",
        f"#SBATCH --mem={spec.mem}",
        f"#SBATCH --time={spec.walltime}",
        f"#SBATCH --output={log_pattern}",
        f"#SBATCH --chdir={workdir}",
        "#SBATCH --mail-type=NONE",
    ]
    if spec.gpus > 0:
        lines.append(f"#SBATCH --gres=gpu:{config.gpu_type}:{spec.gpus}")
    if spec.array is not None:
        lines.append(f"#SBATCH --array={spec.array}")
    if spec.after:
        deps = ":".join(spec.after)
        lines.append(f"#SBATCH --dependency=afterok:{deps}")

    lines.extend(["", "set -euo pipefail", "umask 077"])
    if not spec.keep_env:
        lines.append(shlex.join(["unset", *CLEARED_ENV_VARS]))

    env_map = workspace_env(layout)
    for var in THREAD_ENV_VARS:
        env_map[var] = str(spec.cpus)
    if spec.offline:
        env_map["HF_HUB_OFFLINE"] = "1"
        env_map["HF_DATASETS_OFFLINE"] = "1"
        env_map["TRANSFORMERS_OFFLINE"] = "1"
        env_map["UV_OFFLINE"] = "1"
    for key, value in spec.env:
        env_map[key] = value

    lines.append(f'export PATH={shlex.quote(layout.bin_dir)}:"$PATH"')
    lines.extend(f"export {key}={shlex.quote(value)}" for key, value in sorted(env_map.items()))
    lines.append(shlex.join(["mkdir", "-p", layout.temp_dir, layout.outputs_dir]))
    lines.append(f"exec {shlex.join(spec.command)}")
    return "\n".join(lines) + "\n"
