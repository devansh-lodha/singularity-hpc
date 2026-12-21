# Copyright 2026 Devansh Lodha. MIT License.
"""Compute-node runtime environment, QoS/policy validation, and `#SBATCH` batch script rendering."""

from __future__ import annotations

import re
import shlex
from typing import TYPE_CHECKING

from singularity_hpc.config import DEFAULT_NODE_MAX_MEM_MIB, ClusterConfig
from singularity_hpc.guards import check_command_safe
from singularity_hpc.parsers import (
    JOB_ID_RE,
    SECONDS_PER_HOUR,
    effective_active_usage,
    format_slurm_time,
    parse_array_concurrency,
    parse_mem_mib,
    parse_slurm_time,
)
from singularity_hpc.paths import RemoteLayout, resolve_inside

if TYPE_CHECKING:
    from collections.abc import Sequence

    from singularity_hpc.models import ActiveJob, JobSpec, QosLimits

JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Profile variables cleared before running managed jobs unless `--keep-env` is requested.
CLEARED_ENV_VARS: tuple[str, ...] = (
    "CONDA_DEFAULT_ENV",
    "CONDA_EXE",
    "CONDA_PREFIX",
    "CONDA_PROMPT_MODIFIER",
    "CONDA_PYTHON_EXE",
    "CONDA_SHLVL",
    "LD_LIBRARY_PATH",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
)

# Thread-pool variables capped to requested Slurm CPUs so libraries do not spawn 128 threads.
THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
)


def workspace_env(layout: RemoteLayout) -> dict[str, str]:
    """Return environment variables pinning all tool caches inside the shared cluster root."""
    cache = layout.cache_dir
    return {
        "SINGULARITY_HPC_BASE": layout.base,
        "SINGULARITY_HPC_PROJECT": layout.project,
        "SINGULARITY_HPC_ROOT": layout.project_dir,
        "SINGULARITY_HPC_OUTPUTS": layout.outputs_dir,
        "TMPDIR": layout.temp_dir,
        "UV_CACHE_DIR": f"{cache}/uv",
        "UV_PYTHON_INSTALL_DIR": f"{cache}/python",
        "UV_PYTHON_BIN_DIR": f"{cache}/python/bin",
        "UV_PYTHON_PREFERENCE": "managed",
        "UV_TOOL_DIR": f"{cache}/uv-tools",
        "UV_TOOL_BIN_DIR": f"{cache}/uv-tools/bin",
        "PIP_CACHE_DIR": f"{cache}/pip",
        "HF_HOME": f"{cache}/huggingface",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TORCH_HOME": f"{cache}/torch",
        "CUDA_CACHE_PATH": f"{cache}/nv",
        "TRITON_CACHE_DIR": f"{cache}/triton",
        "MPLCONFIGDIR": f"{cache}/matplotlib",
        "XDG_CACHE_HOME": f"{cache}/xdg/cache",
        "XDG_CONFIG_HOME": f"{cache}/xdg/config",
        "XDG_DATA_HOME": f"{cache}/xdg/data",
        "XDG_STATE_HOME": f"{cache}/xdg/state",
    }


def _tightest(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _validate_basic_fields(spec: JobSpec) -> list[str]:
    problems: list[str] = []
    if not JOB_NAME_RE.fullmatch(spec.name):
        problems.append(
            f"invalid job name {spec.name!r}: use letters, digits, '.', '_', '-' (max 64 chars)"
        )
    if spec.cpus < 1:
        problems.append(f"--cpus must be at least 1, got {spec.cpus}")
    if spec.gpus < 0:
        problems.append(f"--gpus cannot be negative, got {spec.gpus}")
    if spec.workdir is not None:
        try:
            resolve_inside("/home/user/singularity-hpc/projects/p", spec.workdir)
        except ValueError as err:
            problems.append(f"invalid --workdir: {err}")
    problems.extend(
        f"invalid --after job id {dep!r}" for dep in spec.after if not JOB_ID_RE.fullmatch(dep)
    )
    problems.extend(
        f"invalid --env variable name {key!r}"
        for key, _ in spec.env
        if not ENV_KEY_RE.fullmatch(key)
    )
    return problems


def _validate_static_spec(spec: JobSpec) -> tuple[list[str], int | None, int]:
    problems = _validate_basic_fields(spec)
    try:
        mem_mib = parse_mem_mib(spec.mem)
        if mem_mib > DEFAULT_NODE_MAX_MEM_MIB:
            problems.append(
                f"--mem {spec.mem} ({mem_mib / 1024:.0f} GiB) exceeds Singularity node RAM "
                f"({DEFAULT_NODE_MAX_MEM_MIB / 1024:.0f} GiB)"
            )
    except ValueError as err:
        problems.append(str(err))

    try:
        check_command_safe(spec.command)
    except ValueError as err:
        problems.append(str(err))

    wall_seconds: int | None = None
    try:
        wall_seconds = parse_slurm_time(spec.walltime)
    except ValueError as err:
        problems.append(str(err))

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
    """Return every static, QoS, or local-ceiling violation for `spec` before `sbatch`."""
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


def render_batch_script(spec: JobSpec, layout: RemoteLayout, config: ClusterConfig) -> str:
    """Render a deterministic `#SBATCH` batch script enforcing all Singularity site rules."""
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
        lines.append(f"#SBATCH --dependency=afterok:{':'.join(spec.after)}")
        lines.append("#SBATCH --kill-on-invalid-dep=yes")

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
