# Copyright 2026 Devansh Lodha. MIT License.
"""The `submit` action: submit a guarded non-interactive Slurm batch job."""

from __future__ import annotations

import json
import logging
import shlex
import sys
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from singularity_hpc.batch import render_batch_script, validate_job_spec
from singularity_hpc.models import JobSpec, QosLimits
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.queries import fetch_qos_and_active
from singularity_hpc.ssh import Session, capture_remote
from singularity_hpc.state import submission_lock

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
    """Construct a `JobSpec` from parsed CLI arguments, requiring explicit `--`."""
    command = list(args.cmd)
    if not command or command[0] != "--":
        msg = "submit requires '--' before the job command (e.g. 'submit ... -- python train.py')"
        raise ValueError(msg)
    return JobSpec(
        name=args.name,
        cpus=args.cpus,
        gpus=args.gpus,
        mem=args.mem,
        walltime=args.time,
        command=tuple(command[1:]),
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
    """Validate and print the exact `#SBATCH` script cleanly to stdout without SSH."""
    spec = build_job_spec(args)
    _check_static(spec, config)
    preview_layout = RemoteLayout(
        base=config.base_root.format(user="<user>"),
        project=config.project,
    )
    sys.stdout.write(render_batch_script(spec, preview_layout, config))


def _submit_and_record(session: Session, spec: JobSpec, script: str) -> str:
    """Submit via `sbatch --parsable` and record JSON metadata in one remote round-trip."""
    meta = {
        "project": session.layout.project,
        "name": spec.name,
        "cpus": spec.cpus,
        "gpus": spec.gpus,
        "mem": spec.mem,
        "walltime": spec.walltime,
        "workdir": spec.workdir or ".",
        "array": spec.array,
        "after": list(spec.after),
        "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_json = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    logs_dir = shlex.quote(session.layout.logs_dir)
    lines = [
        'raw="$(sbatch --parsable)"',
        'jid="${raw%%;*}"',
        'printf "%s\\n" "$jid"',
        f'printf %s {shlex.quote(meta_json)} > {logs_dir}/"$jid.meta.json" || true',
    ]
    out = capture_remote(session, lines, ensure_dirs=True, input_text=script)
    last_line = next((ln.strip() for ln in reversed(out.splitlines()) if ln.strip()), "")
    if not last_line.isdigit():
        msg = f"sbatch returned unexpected job id output: {out.strip()!r}"
        raise RuntimeError(msg)
    return last_line


def run_submit(session: Session, args: argparse.Namespace) -> None:
    """Validate QoS limits under local lock, submit via `sbatch --parsable`, and log job ID."""
    spec = build_job_spec(args)
    _check_static(spec, session.config)
    script = render_batch_script(spec, session.layout, session.config)

    while True:
        with submission_lock():
            qos, active = fetch_qos_and_active(session)
            alone_problems = validate_job_spec(spec, qos, [], session.config)
            if alone_problems:
                raise ValueError("; ".join(alone_problems))

            problems = validate_job_spec(spec, qos, active, session.config)
            if not problems:
                job_id = _submit_and_record(session, spec, script)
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
