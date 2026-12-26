# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.parsers`."""

from __future__ import annotations

import pytest
from factories import make_active_job

from singularity_hpc.parsers import (
    PROBE_MARKER,
    effective_active_usage,
    expand_slurm_log_path,
    format_slurm_time,
    parse_array_concurrency,
    parse_gpu_releases,
    parse_log_probes,
    parse_lustre_quota,
    parse_mem_mib,
    parse_nodes,
    parse_qos,
    parse_sacct,
    parse_slurm_time,
    parse_squeue,
)


def test_parse_nodes_live_shape() -> None:
    """Parses real Singularity `scontrol show node -o` output including free RAM and GPUs."""
    raw = (
        "NodeName=node1 Arch=x86_64 CPUAlloc=16 CPUTot=128 CPULoad=12.34 "
        "Gres=gpu:L40S:4 RealMemory=515146 AllocMem=0 FreeMem=498123 State=MIXED "
        "CfgTRES=cpu=128,mem=515146M,gres/gpu=4 AllocTRES=cpu=16,gres/gpu=1\n"
        "NodeName=node2 CPUAlloc=0 CPUTot=128 CPULoad=0.05 Gres=gpu:L40S:4 "
        "RealMemory=515146 AllocMem=0 FreeMem=510000 State=IDLE "
        "CfgTRES=cpu=128,mem=515146M,gres/gpu=4 AllocTRES=\n"
    )
    nodes = parse_nodes(raw)
    assert len(nodes) == 2
    assert (nodes[0].cpus_free, nodes[0].gpus_free, nodes[0].free_mem_mib) == (112, 3, 498123)
    assert (nodes[1].cpus_free, nodes[1].gpus_free) == (128, 4)


def test_parse_qos_selects_matching_partition_and_handles_unlimited() -> None:
    """Prefers the association matching `partition` and handles `UNLIMITED` `MaxWall`."""
    assoc = "alice|other|cpu_part|normal|normal\nalice|cse|gpu|32c2g5dw|32c2g5dw\n"
    qos_tbl = (
        "normal|||UNLIMITED||||\n"
        "32c2g5dw|cpu=32,gres/gpu=2|cpu=32,gres/gpu=2|gres/gpu=1|5-00:00:00|||DenyOnLimit\n"
    )
    gpu_qos = parse_qos(assoc, qos_tbl, partition="gpu")
    assert (gpu_qos.name, gpu_qos.account) == ("32c2g5dw", "cse")
    assert (gpu_qos.max_cpus, gpu_qos.max_gpus, gpu_qos.min_gpus) == (32, 2, 1)
    assert gpu_qos.max_wall_seconds == 5 * 86400
    assert gpu_qos.deny_on_limit is True

    cpu_qos = parse_qos(assoc, qos_tbl, partition="cpu_part")
    assert cpu_qos.name == "normal"
    assert cpu_qos.max_wall_seconds is None


def test_parse_lustre_quota_with_asterisk() -> None:
    """Handles soft-limit `*` marker on Lustre kbytes and file counts."""
    raw = (
        "Disk quotas for usr alice (uid 1001):\n"
        "     Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace\n"
        "         /iitgn 52428800*      0       0       -   12345       0       0       -\n"
    )
    quota = parse_lustre_quota(raw)
    assert quota is not None
    assert quota.used_gib == pytest.approx(50.0)
    assert quota.files == 12345


def test_parse_squeue_and_token_expansion() -> None:
    """Expands `%x`, `%A`, `%a`, `%j` in `squeue -O` `StdOut` fields."""
    line = (
        "200_3|sweep|RUNNING|gpu|8|32G|gres/gpu:L40S:1|00:05:10|01:00:00|None|node1|"
        "2026-12-21T10:00:00|2026-12-21T10:00:02|/home/alice/p|/home/alice/p/logs/%x-%A_%a.out"
    )
    jobs = parse_squeue(line)
    assert len(jobs) == 1
    assert jobs[0].gpus == 1
    assert jobs[0].stdout_path == "/home/alice/p/logs/sweep-200_3.out"
    assert expand_slurm_log_path("(null)", "200", "sweep") == ""


def test_effective_active_usage_scales_collapsed_arrays_and_skips_task_limit() -> None:
    """Collapsed pending array rows scale by concurrency; `JobArrayTaskLimit` siblings skipped."""
    jobs = [
        make_active_job("8000_0", state="RUNNING", cpus=8, gpus=1),
        make_active_job(
            "8000_[1-5%1]", state="PENDING", reason="(JobArrayTaskLimit)", cpus=8, gpus=1
        ),
        make_active_job("9000_[0-11%2]", state="PENDING", reason="Resources", cpus=4, gpus=1),
    ]
    cpus, gpus, count = effective_active_usage(jobs)
    assert (cpus, gpus, count) == (8 + 8, 1 + 2, 1 + 2)


def test_parse_sacct_handles_zero_rss_and_batch_step() -> None:
    """`0K`/`0M` `MaxRSS` parses as `0.0` MiB rather than `None`."""
    raw = (
        "500|fast|COMPLETED|0:0|00:00:03|00:05:00|cpu=4,gres/gpu=1||00:00:01|node1|/home/alice/p\n"
        "500.batch|batch|COMPLETED|0:0|00:00:03||cpu=4|0K|00:00:01|node1|\n"
        "501|big|OUT_OF_MEMORY|0:125|00:02:00|01:00:00|cpu=8,gres/gpu=1||00:01:00|node2|/home/alice/p\n"
        "501.batch|batch|OUT_OF_MEMORY|0:125|00:02:00||cpu=8|16384M|00:01:00|node2|\n"
    )
    finished = parse_sacct(raw)
    assert len(finished) == 2
    assert finished[0].max_rss_mib == 0.0
    assert finished[1].max_rss_mib == pytest.approx(16384.0)


def test_parse_log_probes_with_marker_and_path_collision() -> None:
    """Log contents containing `---` or `NONEMPTY` cannot corrupt `PROBE_MARKER` framing."""
    raw = (
        f"{PROBE_MARKER} /home/alice/logs/a.out\n"
        "NONEMPTY 12\n"
        "--- not a separator ---\n"
        "step 50/100 loss=0.42\n"
        f"{PROBE_MARKER} /home/alice/logs/b.out\n"
        "EMPTY 400\n"
    )
    probes = parse_log_probes(raw)
    assert probes["/home/alice/logs/a.out"] == (True, 12, "step 50/100 loss=0.42")
    assert probes["/home/alice/logs/b.out"] == (False, 400, "")


def test_time_mem_and_array_parsers() -> None:
    """Time, memory, and array helpers parse valid inputs and reject invalid ones."""
    assert parse_slurm_time("1-02:30:00") == 86400 + 2 * 3600 + 30 * 60
    assert format_slurm_time(parse_slurm_time("02:15:00")) == "02:15:00"
    assert parse_mem_mib("64G") == pytest.approx(65536.0)
    assert parse_mem_mib("0K", allow_zero=True) == 0.0
    assert parse_array_concurrency("0-15%2") == 2
    assert parse_array_concurrency("0-10:2") == 6

    with pytest.raises(ValueError, match="positive"):
        parse_mem_mib("0G")
    with pytest.raises(ValueError, match="invalid Slurm time"):
        parse_slurm_time("forever")
    with pytest.raises(ValueError, match="invalid Slurm --array"):
        parse_array_concurrency("abc")


def test_parse_gpu_releases_skips_unusable_rows_and_sorts() -> None:
    """Only single-node GPU jobs with a finite remaining time count, soonest first."""
    raw = (
        "node2|gres/gpu:L40S:2|1-02:00:00\n"
        "node1|gres/gpu:1|03:30:00\n"
        "node1|N/A|00:10:00\n"
        "node[1-2]|gres/gpu:2|01:00:00\n"
        "node1|gres/gpu:1|UNLIMITED\n"
        "garbage\n"
    )
    assert parse_gpu_releases(raw) == [("node1", 1, 12600), ("node2", 2, 93600)]
