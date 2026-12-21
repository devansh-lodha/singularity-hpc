# Copyright 2026 Devansh Lodha. MIT License.
"""Read-only Slurm and Lustre remote queries shared across actions."""

from __future__ import annotations

import shlex
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from singularity_hpc.slurm import (
    SACCT_FIELDS,
    SQUEUE_FORMAT,
    ActiveJob,
    FinishedJob,
    LustreQuota,
    NodeStatus,
    QosLimits,
    parse_lustre_quota,
    parse_nodes,
    parse_qos,
    parse_sacct,
    parse_squeue,
)
from singularity_hpc.ssh import Session, capture_remote

if TYPE_CHECKING:
    from collections.abc import Sequence

    from singularity_hpc.paths import RemoteLayout

SECTION_MARKER = "==SINGULARITY-HPC-SECTION=="


def fetch_nodes(session: Session) -> list[NodeStatus]:
    """Query per-node Slurm state from `scontrol show node -o`."""
    raw = capture_remote(session, ["scontrol show node -o"])
    return parse_nodes(raw)


def fetch_qos(session: Session) -> QosLimits:
    """Query the authenticated user's live Slurm association and QoS limits."""
    assoc_cmd = (
        'sacctmgr -n -P show assoc where user="$USER" format=User,Account,Partition,QOS,DefaultQOS'
    )
    qos_cmd = (
        "sacctmgr -n -P show qos "
        "format=Name,MaxTRES,MaxTRESPU,MinTRES,MaxWall,MaxJobsPU,MaxSubmitPU,Flags"
    )
    raw = capture_remote(
        session,
        [
            assoc_cmd,
            f"printf '%s\\n' {shlex.quote(SECTION_MARKER)}",
            qos_cmd,
        ],
    )
    assoc_part, _, qos_part = raw.partition(SECTION_MARKER)
    return parse_qos(assoc_part, qos_part)


def fetch_lustre_quota(session: Session) -> LustreQuota | None:
    """Query instant Lustre byte usage and file count on `/iitgn`."""
    raw = capture_remote(
        session,
        ['if command -v lfs >/dev/null 2>&1; then lfs quota -u "$USER" /iitgn || true; fi'],
    )
    return parse_lustre_quota(raw)


def fetch_active_jobs(session: Session) -> list[ActiveJob]:
    """Query queued and running Slurm jobs owned by the authenticated user."""
    cmd = f'squeue -h -u "$USER" -O {shlex.quote(SQUEUE_FORMAT)}'
    raw = capture_remote(session, [cmd])
    return parse_squeue(raw)


def fetch_finished_jobs(session: Session, *, days: int = 7) -> list[FinishedJob]:
    """Query completed, failed, and cancelled user jobs from `sacct` over the last `days`."""
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
    cmd = f'sacct -n -P -u "$USER" -S {shlex.quote(since)} --format={shlex.quote(SACCT_FIELDS)}'
    raw = capture_remote(session, [cmd])
    return parse_sacct(raw)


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


def fetch_log_probes(session: Session, paths: Sequence[str]) -> dict[str, tuple[bool, int, str]]:
    """Inspect stdout files on the login node: `(exists, quiet_seconds, last_line)`.

    Args:
        session: Active SSH session.
        paths: Absolute remote log paths inside the project workspace.

    Returns:
        Mapping from path to `(exists_and_nonempty, quiet_seconds, last_nonempty_line)`.
    """
    unique = [p for p in dict.fromkeys(paths) if p and "%" not in p]
    if not unique:
        return {}
    lines: list[str] = ['now="$(date +%s)"']
    for path in unique:
        q = shlex.quote(path)
        lines.extend(
            [
                f"printf '==> %s\\n' {q}",
                f"if [ -f {q} ]; then",
                f'  mtime="$(stat -c %Y {q} 2>/dev/null || echo "$now")"',
                '  quiet="$((now - mtime))"',
                f"  if [ -s {q} ]; then",
                '    printf "NONEMPTY %s\\n" "$quiet"',
                f"    tail -n 20 {q} | awk 'NF {{ line = $0 }} END {{ print line }}'",
                "  else",
                '    printf "EMPTY %s\\n" "$quiet"',
                "  fi",
                "else",
                '  printf "MISSING 0\\n"',
                "fi",
            ]
        )
    raw = capture_remote(session, lines)
    return parse_log_probes(raw)


def parse_log_probes(raw: str) -> dict[str, tuple[bool, int, str]]:
    """Parse structured stdout probe output produced by `fetch_log_probes`."""
    results: dict[str, tuple[bool, int, str]] = {}
    current_path: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current_path is None or not buffer:
            return
        header = buffer[0].split(None, 1)
        status = header[0]
        quiet = int(header[1]) if len(header) > 1 and header[1].isdigit() else 0
        tail = buffer[1].strip() if len(buffer) > 1 else ""
        results[current_path] = (status == "NONEMPTY", quiet, tail)

    for line in raw.splitlines():
        if line.startswith("==> "):
            flush()
            current_path = line.removeprefix("==> ").strip()
            buffer = []
        else:
            buffer.append(line)
    flush()
    return results
