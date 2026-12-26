# Copyright 2026 Devansh Lodha. MIT License.
"""Batched read-only Slurm, Lustre, and log-probe queries over SSH."""

from __future__ import annotations

import shlex
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from singularity_hpc.models import ClusterSnapshot
from singularity_hpc.parsers import (
    CLUSTER_SQUEUE_FORMAT,
    PROBE_MARKER,
    SACCT_FIELDS,
    SQUEUE_FORMAT,
    parse_cluster_jobs,
    parse_log_probes,
    parse_lustre_quota,
    parse_nodes,
    parse_qos,
    parse_sacct,
    parse_squeue,
)
from singularity_hpc.ssh import Session, capture_remote

if TYPE_CHECKING:
    from collections.abc import Sequence

    from singularity_hpc.models import (
        ActiveJob,
        FinishedJob,
        QosLimits,
    )
    from singularity_hpc.paths import RemoteLayout

SECTION_MARKER = "==SINGULARITY-HPC-SECTION=="

_ASSOC_CMD = (
    'sacctmgr -n -P show assoc where user="$USER" format=User,Account,Partition,QOS,DefaultQOS'
)
_QOS_CMD = (
    "sacctmgr -n -P show qos "
    "format=Name,MaxTRES,MaxTRESPU,MinTRES,MaxWall,MaxJobsPU,MaxSubmitPU,Flags"
)
_LFS_CMD = 'if command -v lfs >/dev/null 2>&1; then lfs quota -u "$USER" /iitgn || true; fi'


def _sep() -> str:
    return f"printf '%s\\n' {shlex.quote(SECTION_MARKER)}"


def build_cluster_snapshot_lines(partition: str) -> list[str]:
    """Build the single batched bash script fetching nodes, QoS, active, quota, and queue."""
    user_squeue = f'squeue -h -u "$USER" -O {shlex.quote(SQUEUE_FORMAT)}'
    cluster_squeue = (
        f"squeue -h -p {shlex.quote(partition)} -t R,PD "
        f"-O {shlex.quote(CLUSTER_SQUEUE_FORMAT)} || true"
    )
    return [
        "scontrol show node -o",
        _sep(),
        _ASSOC_CMD,
        _sep(),
        _QOS_CMD,
        _sep(),
        user_squeue,
        _sep(),
        _LFS_CMD,
        _sep(),
        cluster_squeue,
    ]


def fetch_cluster_snapshot(session: Session) -> ClusterSnapshot:
    """Fetch nodes, QoS, active user jobs, Lustre quota, and partition queue in one SSH call."""
    raw = capture_remote(session, build_cluster_snapshot_lines(session.config.partition))
    parts = raw.split(SECTION_MARKER)
    while len(parts) < 6:  # noqa: PLR2004
        parts.append("")
    return ClusterSnapshot(
        nodes=tuple(parse_nodes(parts[0])),
        qos=parse_qos(parts[1], parts[2], partition=session.config.partition),
        active=tuple(parse_squeue(parts[3])),
        quota=parse_lustre_quota(parts[4]),
        cluster_jobs=tuple(parse_cluster_jobs(parts[5])),
    )


def fetch_qos_and_active(session: Session) -> tuple[QosLimits, list[ActiveJob]]:
    """Fetch live QoS limits and active user jobs in one batched SSH call."""
    squeue_cmd = f'squeue -h -u "$USER" -O {shlex.quote(SQUEUE_FORMAT)}'
    raw = capture_remote(session, [_ASSOC_CMD, _sep(), _QOS_CMD, _sep(), squeue_cmd])
    parts = raw.split(SECTION_MARKER)
    while len(parts) < 3:  # noqa: PLR2004
        parts.append("")
    qos = parse_qos(parts[0], parts[1], partition=session.config.partition)
    return qos, parse_squeue(parts[2])


def fetch_active_jobs(session: Session) -> list[ActiveJob]:
    """Query queued and running Slurm jobs owned by the authenticated user."""
    cmd = f'squeue -h -u "$USER" -O {shlex.quote(SQUEUE_FORMAT)}'
    return parse_squeue(capture_remote(session, [cmd]))


def fetch_finished_jobs(session: Session, *, days: int = 7) -> list[FinishedJob]:
    """Query completed, failed, and cancelled user jobs from `sacct` over the last `days`."""
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
    cmd = f'sacct -n -P -u "$USER" -S {shlex.quote(since)} --format={shlex.quote(SACCT_FIELDS)}'
    return parse_sacct(capture_remote(session, [cmd]))


def _canonical_home(path: str) -> str:
    """Normalize Singularity's `/iitgn/home/` symlink target to `/home/` for comparison."""
    if path.startswith("/iitgn/home/"):
        return "/home/" + path.removeprefix("/iitgn/home/")
    return path


def is_project_job(work_dir: str, stdout_path: str, layout: RemoteLayout) -> bool:
    """Return True if a job's working directory or log file lies inside the active project."""
    root = _canonical_home(layout.project_dir)
    prefix = f"{root}/"
    wd = _canonical_home(work_dir)
    out = _canonical_home(stdout_path)
    return wd == root or wd.startswith(prefix) or out.startswith(prefix)


def select_project_active(
    active: Sequence[ActiveJob],
    layout: RemoteLayout,
    *,
    include_all: bool,
) -> list[ActiveJob]:
    """Filter active jobs to the current project unless `include_all` is True."""
    if include_all:
        return list(active)
    return [j for j in active if is_project_job(j.work_dir, j.stdout_path, layout)]


def fetch_log_probes(session: Session, paths: Sequence[str]) -> dict[str, tuple[bool, int, str]]:
    r"""Inspect stdout files on the login node: `(exists_nonempty, quiet_seconds, last_line)`.

    Reads only the trailing 8 KiB per file and translates carriage returns (`\r`) to newlines so
    `tqdm`-style progress bars report the latest frame rather than `0%`.
    """
    unique = [p for p in dict.fromkeys(paths) if p and "%" not in p]
    if not unique:
        return {}
    lines: list[str] = ['now="$(date +%s)"']
    for path in unique:
        q = shlex.quote(path)
        tail_cmd = (
            f"    tail -c 8192 {q} | tr '\\r' '\\n' | awk 'NF {{ line = $0 }} END {{ print line }}'"
        )
        lines.extend(
            [
                f"printf '%s %s\\n' {shlex.quote(PROBE_MARKER)} {q}",
                f"if [ -f {q} ]; then",
                f'  mtime="$(stat -c %Y {q} 2>/dev/null || echo "$now")"',
                '  quiet="$((now - mtime))"',
                f"  if [ -s {q} ]; then",
                '    printf "NONEMPTY %s\\n" "$quiet"',
                tail_cmd,
                "  else",
                '    printf "EMPTY %s\\n" "$quiet"',
                "  fi",
                "else",
                '  printf "MISSING 0\\n"',
                "fi",
            ]
        )
    return parse_log_probes(capture_remote(session, lines))
