# Copyright 2026 Devansh Lodha. MIT License.
"""Pure parsers for Slurm 24.05 non-JSON outputs, Lustre `lfs quota`, and log probes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from singularity_hpc.models import (
    ActiveJob,
    ClusterJob,
    FinishedJob,
    LustreQuota,
    NodeStatus,
    QosLimits,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

JOB_ID_RE = re.compile(r"^\d+(?:_\d+)?$")
MEM_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGT])(?:i?B)?$", re.IGNORECASE)
SLURM_TIME_RE = re.compile(r"^(?:(\d+)-)?(\d+):(\d{2})(?::(\d{2}))?$")
ARRAY_SPEC_RE = re.compile(r"^[0-9,\-:]+(?:%(\d+))?$")
COLLAPSED_ARRAY_RE = re.compile(r"^(\d+)_\[([^\]]+)\]$")

# Fixed `|`-delimited `squeue -O` format (zero field-width truncation, includes real `StdOut`).
SQUEUE_FORMAT = (
    "JobArrayID:|,Name:|,State:|,Partition:|,NumCPUs:|,MinMemory:|,tres-per-node:|,"
    "TimeUsed:|,TimeLimit:|,Reason:|,NodeList:|,SubmitTime:|,StartTime:|,WorkDir:|,StdOut:"
)
CLUSTER_SQUEUE_FORMAT = (
    "JobArrayID:|,State:|,NodeList:|,UserName:|,tres-alloc:|,"
    "tres-per-node:|,TimeLeft:|,Reason:|,Name:"
)
SACCT_FIELDS = (
    "JobID,JobName,State,ExitCode,Elapsed,Timelimit,AllocTRES,MaxRSS,TotalCPU,NodeList,WorkDir"
)
PROBE_MARKER = "==SINGULARITY-HPC-PROBE=="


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


def parse_slurm_time(text: str, *, allow_zero: bool = False) -> int:
    """Parse a Slurm duration (`D-HH:MM:SS`, `HH:MM:SS`, or `MM:SS`) into seconds."""
    cleaned = text.strip()
    match = SLURM_TIME_RE.fullmatch(cleaned)
    if match is None:
        msg = f"invalid Slurm time {text!r}: expected HH:MM:SS or D-HH:MM:SS"
        raise ValueError(msg)
    days_s, first_s, second_s, third_s = match.groups()
    if days_s is not None and third_s is None:
        days, hours, minutes, seconds = int(days_s), int(first_s), int(second_s), 0
    elif third_s is None:
        days, hours, minutes, seconds = 0, 0, int(first_s), int(second_s)
    else:
        days = int(days_s) if days_s is not None else 0
        hours, minutes, seconds = int(first_s), int(second_s), int(third_s)
    total = (
        days * SECONDS_PER_DAY + hours * SECONDS_PER_HOUR + minutes * SECONDS_PER_MINUTE + seconds
    )
    if total < 0 or (total == 0 and not allow_zero):
        msg = f"Slurm time must be positive, got {text!r}"
        raise ValueError(msg)
    return total


def format_slurm_time(seconds: int) -> str:
    """Format a non-negative duration in seconds into Slurm `D-HH:MM:SS` or `HH:MM:SS`."""
    clamped = max(0, seconds)
    days, rem = divmod(clamped, SECONDS_PER_DAY)
    hours, rem = divmod(rem, SECONDS_PER_HOUR)
    minutes, secs = divmod(rem, SECONDS_PER_MINUTE)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_mem_mib(text: str, *, allow_zero: bool = False) -> float:
    """Parse a Slurm memory string such as `64G`, `512M`, or `1024K` into MiB."""
    cleaned = text.strip()
    match = MEM_RE.fullmatch(cleaned)
    if match is None:
        msg = f"invalid memory size {text!r}: expected e.g. 16G, 64G, or 4096M"
        raise ValueError(msg)
    amount = float(match.group(1))
    if amount < 0 or (amount == 0 and not allow_zero):
        msg = f"memory size must be positive, got {text!r}"
        raise ValueError(msg)
    unit = match.group(2).upper()
    multipliers = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}
    return amount * multipliers[unit]


def parse_array_concurrency(spec: str) -> int:
    """Return the maximum concurrent tasks implied by a Slurm `--array` spec."""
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
        gpus_total = int(cfg_tres.get("gres/gpu", "0") or 0) or parse_gres_gpu_count(
            kv.get("Gres", "")
        )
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


def _opt_int(raw: str | None) -> int | None:
    if raw is not None and raw.isdigit():
        return int(raw)
    return None


def _opt_wall_seconds(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"UNLIMITED", "PARTITION_LIMIT", "N/A"}:
        return None
    return parse_slurm_time(cleaned)


def _parse_qos_row(parts: list[str], account: str) -> QosLimits:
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
        max_wall_seconds=_opt_wall_seconds(wall_raw),
        max_jobs=_opt_int(jobs_raw),
        max_submit=_opt_int(submit_raw),
        min_cpus=_opt_int(min_tres.get("cpu")) or 0,
        min_gpus=_opt_int(min_tres.get("gres/gpu")) or 0,
        max_cpus_per_job=_opt_int(max_job_tres.get("cpu")),
        max_gpus_per_job=_opt_int(max_job_tres.get("gres/gpu")),
        deny_on_limit="DenyOnLimit" in flags_raw.split(","),
    )


def parse_qos(assoc_text: str, qos_text: str, *, partition: str = "") -> QosLimits:
    """Parse user association (preferring matching `partition`) and QoS table from `sacctmgr`."""
    account = "unknown"
    qos_name = "normal"
    fallback: tuple[str, str] | None = None

    for raw in assoc_text.splitlines():
        parts = raw.strip().split("|")
        if len(parts) < 5 or not parts[0]:  # noqa: PLR2004
            continue
        row_account = parts[1] or "unknown"
        row_part = parts[2]
        row_qos = parts[4] or parts[3].split(",")[0] or "normal"
        if partition and row_part == partition:
            account, qos_name = row_account, row_qos
            break
        if fallback is None or row_part == "":
            fallback = (row_account, row_qos)
    else:
        if fallback is not None:
            account, qos_name = fallback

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
            return LustreQuota(
                used_kbytes=int(parts[1].rstrip("*")),
                files=int(parts[5].rstrip("*")),
            )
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
    """Return `(used_cpus, used_gpus, active_count)` accounting for Slurm array rows.

    Excludes `PENDING (JobArrayTaskLimit)` rows already capped by running siblings, and scales
    collapsed pending array rows (`8000_[0-11%2]`) by their array concurrency cap.
    """
    cpus = 0
    gpus = 0
    count = 0
    for job in active_jobs:
        if job.state == "PENDING" and job.reason.strip("()") == "JobArrayTaskLimit":
            continue
        multiplier = 1
        match = COLLAPSED_ARRAY_RE.fullmatch(job.job_id)
        if match is not None:
            try:
                multiplier = parse_array_concurrency(match.group(2))
            except ValueError:
                multiplier = 1
        cpus += job.cpus * multiplier
        gpus += job.gpus * multiplier
        count += multiplier
    return cpus, gpus, count


def _extract_job_gpus(tres_alloc: str, tres_per_node: str) -> int:
    tres_map = parse_tres_map(tres_alloc)
    direct = tres_map.get("gres/gpu", "")
    if direct.isdigit():
        return int(direct)
    typed_total = sum(
        int(val) for key, val in tres_map.items() if key.startswith("gres/gpu:") and val.isdigit()
    )
    if typed_total > 0:
        return typed_total
    return parse_gres_gpu_count(tres_per_node)


def _opt_time_left_seconds(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"UNLIMITED", "NOT_SET", "INVALID", "N/A"}:
        return None
    if cleaned.startswith("-"):
        return 0
    try:
        return parse_slurm_time(cleaned, allow_zero=True)
    except ValueError:
        return None


def parse_cluster_jobs(text: str) -> list[ClusterJob]:
    """Parse `squeue -h -p <partition> -t R,PD -O CLUSTER_SQUEUE_FORMAT` into `ClusterJob` rows."""
    jobs: list[ClusterJob] = []
    expected_fields = 9
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("|", expected_fields - 1)
        if len(parts) < expected_fields:
            continue
        job_id = parts[0].strip()
        state = parts[1].strip().upper()
        node_list = parts[2].strip()
        user = parts[3].strip()
        gpus = _extract_job_gpus(parts[4].strip(), parts[5].strip())
        time_left = _opt_time_left_seconds(parts[6])
        reason = parts[7].strip().strip("()")
        name = parts[8].strip()
        if not job_id or not state:
            continue
        jobs.append(
            ClusterJob(
                job_id=job_id,
                user=user,
                name=name,
                state=state,
                node_list="" if node_list in {"(null)", "N/A"} else node_list,
                gpus=gpus,
                time_left_seconds=time_left,
                reason=reason,
            )
        )
    return jobs


def pending_gpu_demand(cluster_jobs: Sequence[ClusterJob]) -> tuple[int, int]:
    """Return `(pending_count, pending_gpus)` across waiting partition jobs."""
    count = 0
    gpus = 0
    for job in cluster_jobs:
        if job.state != "PENDING":
            continue
        multiplier = 1
        match = COLLAPSED_ARRAY_RE.fullmatch(job.job_id)
        if match is not None:
            try:
                multiplier = parse_array_concurrency(match.group(2))
            except ValueError:
                multiplier = 1
        count += multiplier
        gpus += job.gpus * multiplier
    return count, gpus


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
        gres = parts[6].strip()
        jobs.append(
            ActiveJob(
                job_id=job_id,
                name=name,
                state=parts[2].strip(),
                partition=parts[3].strip(),
                cpus=int(parts[4].strip() or "0"),
                memory=parts[5].strip(),
                gres=gres,
                gpus=parse_gres_gpu_count(gres),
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


def _parse_sacct_rss_mib(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned) / (1024 * 1024)
    try:
        return parse_mem_mib(cleaned, allow_zero=True)
    except ValueError:
        return None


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
                rss = _parse_sacct_rss_mib(parts[7])
                if rss is not None:
                    batch_rss[parent_id] = rss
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
        if rss is None:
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


def parse_log_probes(raw: str) -> dict[str, tuple[bool, int, str]]:
    """Parse `PROBE_MARKER`-framed stdout probe sections into `(nonempty, quiet_s, last_line)`."""
    results: dict[str, tuple[bool, int, str]] = {}
    prefix = f"{PROBE_MARKER} "
    current_path: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current_path is None or not buffer:
            return
        header = buffer[0].split(None, 1)
        status = header[0]
        quiet = max(0, int(header[1])) if len(header) > 1 and header[1].lstrip("-").isdigit() else 0
        tail = ""
        for candidate in reversed(buffer[1:]):
            if candidate.strip():
                tail = candidate.strip()
                break
        results[current_path] = (status == "NONEMPTY", quiet, tail)

    for line in raw.splitlines():
        if line.startswith(prefix):
            flush()
            current_path = line.removeprefix(prefix).strip()
            buffer = []
        else:
            buffer.append(line)
    flush()
    return results
