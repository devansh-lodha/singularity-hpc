# Copyright 2026 Devansh Lodha. MIT License.
"""The `submit` action: submit a guarded non-interactive Slurm batch job."""

from __future__ import annotations

import json
import logging
import shlex
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from singularity_hpc.guards import submission_lock
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.queries import fetch_active_jobs, fetch_qos
from singularity_hpc.slurm import (
    JobSpec,
    QosLimits,
    render_batch_script,
    validate_job_spec,
)
from singularity_hpc.ssh import Session, capture_remote

if TYPE_CHECKING:
    import argparse

    from singularity_hpc.config import ClusterConfig

logger = logging.getLogger(__name__)


def parse_env_pairs(items: list[str]) -> tuple[tuple[str, str], ...]:
    """Parse repeatable `--env KEY=VALUE` flags into `(key, value)` pairs."""
    pairs: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            msg = f"invalid --env {item!r}: expected KEY=VALUE"
            raise ValueError(msg)
        key, value = item.split("=", 1)
        pairs.append((key, value))
    return tuple(pairs)


def build_job_spec(args: argparse.Namespace) -> JobSpec:
    """Construct a `JobSpec` from parsed CLI arguments."""
    command = list(args.cmd)
    if command and command[0] == "--":
        command = command[1:]
    return JobSpec(
        name=args.name,
        cpus=args.cpus,
        gpus=args.gpus,
        mem=args.mem,
        walltime=args.time,
        command=tuple(command),
        workdir=args.workdir,
        array=args.array,
        after=tuple(args.after or ()),
        env=parse_env_pairs(args.env or []),
        offline=args.offline,
        keep_env=args.keep_env,
    )


def _check_static(spec: JobSpec, config: ClusterConfig) -> None:
    empty_qos = QosLimits(
        name="static",
        account="local",
        max_cpus=None,
        max_gpus=None,
        max_wall_seconds=None,
        max_jobs=None,
        max_submit=None,
    )
    problems = validate_job_spec(spec, empty_qos, [], config)
    if problems:
        raise ValueError("; ".join(problems))


def run_submit_dry_run(config: ClusterConfig, args: argparse.Namespace) -> None:
    """Validate and print the exact `#SBATCH` script locally without touching SSH."""
    spec = build_job_spec(args)
    _check_static(spec, config)
    preview_layout = RemoteLayout(
        base=config.base_root.format(user="<user>"),
        project=config.project,
    )
    script = render_batch_script(spec, preview_layout, config)
    logger.info("dry-run batch script (not submitted):\n%s", script)


def run_submit(session: Session, args: argparse.Namespace) -> None:
    """Validate QoS limits under local lock, submit via `sbatch --parsable`, and log job ID."""
    spec = build_job_spec(args)
    _check_static(spec, session.config)
    script = render_batch_script(spec, session.layout, session.config)

    while True:
        with submission_lock():
            qos = fetch_qos(session)
            active = fetch_active_jobs(session)
            # Check static + single-job ceiling against QoS before waiting.
            alone_problems = validate_job_spec(spec, qos, [], session.config)
            if alone_problems:
                raise ValueError("; ".join(alone_problems))

            problems = validate_job_spec(spec, qos, active, session.config)
            if not problems:
                raw_id = capture_remote(
                    session,
                    ["sbatch --parsable"],
                    ensure_dirs=True,
                    input_text=script,
                ).strip()
                job_id = raw_id.split(";", 1)[0].strip()
                _write_metadata(session, job_id, spec)
                break

        if not args.wait:
            raise ValueError("; ".join(problems))
        logger.info(
            "job %r waiting for QoS headroom (%s); rechecking in %ds",
            spec.name,
            "; ".join(problems),
            session.config.poll_seconds,
        )
        time.sleep(session.config.poll_seconds)

    log_hint = (
        f"logs/{spec.name}-{job_id}_<task>.out"
        if spec.array is not None
        else f"logs/{spec.name}-{job_id}.out"
    )
    logger.info("submitted job %s (%s); log: %s", job_id, spec.name, log_hint)


def _write_metadata(session: Session, job_id: str, spec: JobSpec) -> None:
    meta = {
        "job_id": job_id,
        "project": session.layout.project,
        "name": spec.name,
        "cpus": spec.cpus,
        "gpus": spec.gpus,
        "mem": spec.mem,
        "walltime": spec.walltime,
        "workdir": spec.workdir or ".",
        "array": spec.array,
        "after": list(spec.after),
        "command": list(spec.command),
        "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_path = f"{session.layout.logs_dir}/{job_id}.meta.json"
    capture_remote(
        session,
        [f"cat > {shlex.quote(meta_path)}"],
        ensure_dirs=True,
        input_text=json.dumps(meta, indent=2, sort_keys=True) + "\n",
    )
