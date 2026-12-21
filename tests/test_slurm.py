# Copyright 2026 Devansh Lodha. MIT License.
"""Tests for Slurm 24.05 parsers, limit checks, and generated batch script syntax."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from singularity_hpc.config import ClusterConfig
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.slurm import (
    ActiveJob,
    JobSpec,
    QosLimits,
    format_slurm_time,
    parse_array_concurrency,
    parse_lustre_quota,
    parse_mem_mib,
    parse_nodes,
    parse_qos,
    parse_sacct,
    parse_slurm_time,
    parse_squeue,
    render_batch_script,
    validate_job_spec,
)

SCONTROL_FIXTURE = (
    "NodeName=node1 Arch=x86_64 CoresPerSocket=32 CPUAlloc=32 CPUEfctv=128 CPUTot=128 "
    "CPULoad=42.40 Gres=gpu:L40S:4 RealMemory=515146 AllocMem=0 FreeMem=280606 State=MIXED "
    "CfgTRES=cpu=128,mem=515146M,billing=128,gres/gpu=4 AllocTRES=cpu=32,gres/gpu=2\n"
    "NodeName=node2 Arch=x86_64 CoresPerSocket=32 CPUAlloc=0 CPUEfctv=128 CPUTot=128 "
    "CPULoad=0.26 Gres=gpu:L40S:4 RealMemory=515146 AllocMem=0 FreeMem=511217 State=IDLE "
    "CfgTRES=cpu=128,mem=515146M,billing=128,gres/gpu=4 AllocTRES=\n"
)

ASSOC_FIXTURE = "alice|faculty||32c2g5dw|32c2g5dw\n"
QOS_FIXTURE = (
    "normal|0|||||||\n"
    "32c2g5dw|cpu=32,gres/gpu=2|cpu=32,gres/gpu=2|gres/gpu=1|5-00:00:00|||DenyOnLimit\n"
)

LFS_FIXTURE = """\
Disk quotas for usr alice (uid 10089):
     Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace
         /iitgn  1048576       0       0       -     120       0       0       -
uid 10089 is using default block quota setting
"""

SQUEUE_FIXTURE = (
    "9001|train|RUNNING|gpu|8|64G|gres/gpu:L40S:1|00:12:34|04:00:00|None|node1|"
    "2026-12-21T10:00:00|2026-12-21T10:00:05|/home/alice/singularity-hpc/projects/p1/code/abc|"
    "/home/alice/singularity-hpc/projects/p1/logs/train-9001.out\n"
)

SACCT_FIXTURE = """\
9001|train|COMPLETED|0:0|01:23:45|04:00:00|billing=8,cpu=8,gres/gpu=1,node=1||01:10:00|node1|/home/alice/singularity-hpc/projects/p1/code/abc
9001.batch|batch|COMPLETED|0:0|01:23:45||cpu=8,gres/gpu=1,mem=0,node=1|2048M|01:09:50|node1|
"""


def test_parse_nodes_live_singularity_format() -> None:
    """`scontrol show node -o` parses free GPUs, CPUs, and FreeMem accurately."""
    nodes = parse_nodes(SCONTROL_FIXTURE)
    assert len(nodes) == 2
    n1, n2 = nodes
    assert n1.name == "node1"
    assert n1.cpus_free == 96
    assert n1.gpus_free == 2
    assert n1.free_mem_mib == 280606
    assert n1.alloc_mem_mib == 0
    assert n2.name == "node2"
    assert n2.gpus_free == 4
    assert n2.cpus_free == 128


def test_parse_qos_and_lustre() -> None:
    """`sacctmgr` QoS and `lfs quota` outputs parse cleanly."""
    qos = parse_qos(ASSOC_FIXTURE, QOS_FIXTURE)
    assert qos.name == "32c2g5dw"
    assert qos.account == "faculty"
    assert qos.max_cpus == 32
    assert qos.max_gpus == 2
    assert qos.min_gpus == 1
    assert qos.deny_on_limit is True
    assert qos.max_wall_seconds == 5 * 86400

    quota = parse_lustre_quota(LFS_FIXTURE)
    assert quota is not None
    assert quota.used_gib == pytest.approx(1.0)
    assert quota.files == 120


def test_parse_squeue_and_sacct_merges_batch_step() -> None:
    """`squeue` and `sacct` parsers extract GPU counts and merge `.batch` MaxRSS."""
    active = parse_squeue(SQUEUE_FIXTURE)
    assert len(active) == 1
    assert active[0].job_id == "9001"
    assert active[0].gpus == 1
    assert active[0].cpus == 8

    finished = parse_sacct(SACCT_FIXTURE)
    assert len(finished) == 1
    assert finished[0].job_id == "9001"
    assert finished[0].max_rss_mib == pytest.approx(2048.0)
    assert finished[0].total_cpu == "01:09:50"
    assert finished[0].gpus == 1


def test_time_memory_and_array_parsers() -> None:
    """Duration, memory, and array concurrency parsers handle all valid forms."""
    assert parse_slurm_time("02:30:00") == 9000
    assert parse_slurm_time("5-00:00:00") == 5 * 86400
    assert parse_slurm_time("15:00") == 900
    assert format_slurm_time(5 * 86400) == "5-00:00:00"
    assert format_slurm_time(3661) == "01:01:01"

    assert parse_mem_mib("64G") == pytest.approx(65536.0)
    assert parse_mem_mib("512M") == pytest.approx(512.0)

    assert parse_array_concurrency("0-15%2") == 2
    assert parse_array_concurrency("0-3") == 4
    assert parse_array_concurrency("0-10:2") == 6
    assert parse_array_concurrency("1,3,5") == 3

    for bad_arr in ("", "5-1", "0-5%0", "abc"):
        with pytest.raises(ValueError, match="array"):
            parse_array_concurrency(bad_arr)


def test_validate_job_spec_enforces_qos_and_array_concurrency() -> None:
    """QoS limits enforce MinTRES, active jobs, local caps, and `--array` concurrency."""
    qos = QosLimits(
        "32c2g5dw",
        "faculty",
        32,
        2,
        5 * 86400,
        None,
        None,
        min_gpus=1,
        deny_on_limit=True,
    )
    cfg = ClusterConfig(project="p1", max_hours=48.0)
    existing = [
        ActiveJob(
            "1",
            "a",
            "RUNNING",
            "gpu",
            16,
            "32G",
            "gpu:L40S:1",
            "0:10",
            "1:00",
            "",
            "n1",
            "",
            "",
            "/home/u/singularity-hpc/projects/p1",
            "",
        ),
    ]

    ok_spec = JobSpec("run", 8, 1, "32G", "12:00:00", ("python", "train.py"))
    assert validate_job_spec(ok_spec, qos, existing, cfg) == []

    no_gpu = JobSpec("cpu-only", 4, 0, "16G", "01:00:00", ("python", "prep.py"))
    problems = validate_job_spec(no_gpu, qos, [], cfg)
    assert any("requires at least 1 GPU per job" in p for p in problems)

    too_many_gpus = JobSpec("sweep", 8, 1, "32G", "12:00:00", ("python", "train.py"), array="0-5%2")
    problems = validate_job_spec(too_many_gpus, qos, existing, cfg)
    assert any("GPUs would reach 3" in p for p in problems)

    too_long = JobSpec("long", 4, 1, "16G", "3-00:00:00", ("python", "prep.py"))
    problems = validate_job_spec(too_long, qos, [], cfg)
    assert any("exceeds limit 2-00:00:00" in p for p in problems)


def test_render_batch_script_is_valid_bash_and_safe() -> None:
    """Generated `#SBATCH` script passes `bash -n`, caps threads, and never sets node names."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="my-proj")
    cfg = ClusterConfig(project="my-proj")
    spec = JobSpec(
        name="eval-1",
        cpus=8,
        gpus=1,
        mem="64G",
        walltime="02:00:00",
        command=("python", "-c", "print('hello $USER \"world\"')"),
        workdir="code/abc123",
        after=("9001",),
        env=(("MY_FLAG", "a b$c"),),
        offline=True,
    )
    script = render_batch_script(spec, layout, cfg)
    assert "#SBATCH --gres=gpu:L40S:1" in script
    assert "#SBATCH --mail-type=NONE" in script
    assert "#SBATCH --dependency=afterok:9001" in script
    assert "--nodelist" not in script
    assert "--nodes" not in script
    assert "export OMP_NUM_THREADS=8" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert "export UV_OFFLINE=1" in script
    assert "unset CONDA_DEFAULT_ENV" in script

    bash_bin = shutil.which("bash")
    assert bash_bin is not None
    check = subprocess.run(  # noqa: S603
        [bash_bin, "-n"],
        input=script,
        check=False,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr
