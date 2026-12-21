# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.batch`."""

from __future__ import annotations

from factories import assert_valid_bash, make_active_job, make_standard_qos

from singularity_hpc.batch import render_batch_script, validate_job_spec
from singularity_hpc.config import ClusterConfig
from singularity_hpc.models import JobSpec
from singularity_hpc.paths import RemoteLayout


def test_render_batch_script_directives_and_bash_syntax() -> None:
    """Rendered script has expected SBATCH directives, managed Python, offline vars, valid bash."""
    spec = JobSpec(
        name="train_1",
        cpus=8,
        gpus=1,
        mem="32G",
        walltime="02:00:00",
        command=("uv", "run", "python", "train.py"),
        workdir="code/abc123",
        array="0-3%2",
        after=("42",),
        env=(("WANDB_MODE", "offline"),),
        offline=True,
    )
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="demo")
    script = render_batch_script(spec, layout, ClusterConfig(project="demo"))

    assert "#SBATCH --gres=gpu:L40S:1" in script
    assert "#SBATCH --dependency=afterok:42" in script
    assert "#SBATCH --kill-on-invalid-dep=yes" in script
    assert "export UV_PYTHON_PREFERENCE=managed" in script
    assert "export UV_OFFLINE=1" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert "export OMP_NUM_THREADS=8" in script
    assert "--nodelist" not in script
    assert_valid_bash(script)


def test_validate_job_spec_catches_workdir_mem_and_qos_violations() -> None:
    """Rejects workdir traversal/newlines, >node RAM, missing MinTRES GPU, and active overflow."""
    cfg = ClusterConfig(project="demo")
    qos = make_standard_qos()

    bad_spec = JobSpec(
        name="bad",
        cpus=8,
        gpus=0,
        mem="600G",
        walltime="01:00:00",
        command=("python", "train.py"),
        workdir="../escape\n#SBATCH --nodelist=node1",
    )
    problems = validate_job_spec(bad_spec, qos, [], cfg)
    joined = " | ".join(problems)
    assert "exceeds Singularity node RAM" in joined
    assert "invalid --workdir" in joined
    assert "requires at least 1 GPU" in joined

    ok_spec = JobSpec(
        name="ok",
        cpus=8,
        gpus=1,
        mem="32G",
        walltime="01:00:00",
        command=("python", "train.py"),
    )
    assert validate_job_spec(ok_spec, qos, [], cfg) == []

    # Active 2 GPUs already saturate the 2-GPU QoS limit.
    busy = [make_active_job("1", cpus=16, gpus=2)]
    overflow = validate_job_spec(ok_spec, qos, busy, cfg)
    assert any("GPUs would reach" in p for p in overflow)
