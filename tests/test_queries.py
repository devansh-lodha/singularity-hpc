# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.queries`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from factories import assert_valid_bash, make_active_job, make_session

import singularity_hpc.queries as queries_mod
from singularity_hpc.queries import (
    SECTION_MARKER,
    build_cluster_snapshot_lines,
    fetch_cluster_snapshot,
    fetch_qos_and_active,
    is_project_job,
    select_project_active,
)

if TYPE_CHECKING:
    import pytest


def test_build_cluster_snapshot_lines_passes_bash_syntax_check() -> None:
    """The batched snapshot script passes `bash -n` and scopes cluster `squeue` to partition."""
    lines = build_cluster_snapshot_lines("gpu")
    script = "\n".join(lines)
    assert_valid_bash(script)
    assert "-p gpu" in script
    assert "-t R,PD" in script
    assert "|| true" in lines[-1]


def test_fetch_cluster_snapshot_splits_batched_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Single batched SSH response parses nodes, QoS, active jobs, Lustre quota, and queue."""
    node_row = (
        "NodeName=node1 CPUAlloc=0 CPUTot=128 CPULoad=0.1 Gres=gpu:L40S:4 "
        "RealMemory=515146 AllocMem=0 FreeMem=500000 State=IDLE "
        "CfgTRES=cpu=128,mem=515146M,gres/gpu=4 AllocTRES="
    )
    active_row = (
        "10|train|RUNNING|gpu|8|32G|gres/gpu:L40S:1|00:05:00|01:00:00|None|node1|"
        "2026-12-21T10:00:00|2026-12-21T10:00:01|/home/alice/singularity-hpc/projects/demo|"
        "/home/alice/singularity-hpc/projects/demo/logs/train-10.out"
    )
    cluster_row = "10|RUNNING|node1|alice|cpu=8,gres/gpu=1|gres/gpu:L40S:1|00:55:00|None|train"
    sep = f"\n{SECTION_MARKER}\n"
    payload = sep.join(
        [
            node_row,
            "alice|cse|gpu|32c2g5dw|32c2g5dw",
            "32c2g5dw|cpu=32,gres/gpu=2|cpu=32,gres/gpu=2|gres/gpu=1|5-00:00:00|||DenyOnLimit",
            active_row,
            " /iitgn 1048576 0 0 - 42 0 0 -",
            cluster_row,
        ]
    )
    monkeypatch.setattr(queries_mod, "capture_remote", lambda _s, _lines: payload)
    snapshot = fetch_cluster_snapshot(make_session())
    assert len(snapshot.nodes) == 1
    assert snapshot.qos.name == "32c2g5dw"
    assert len(snapshot.active) == 1
    assert snapshot.quota is not None
    assert snapshot.quota.files == 42
    assert len(snapshot.cluster_jobs) == 1
    assert snapshot.cluster_jobs[0].user == "alice"
    assert snapshot.cluster_jobs[0].time_left_seconds == 3300


def test_fetch_qos_and_active_batched(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fetch_qos_and_active` parses assoc, QoS, and active jobs in one round-trip."""
    sep = f"\n{SECTION_MARKER}\n"
    payload = sep.join(
        [
            "alice|cse|gpu|32c2g5dw|32c2g5dw",
            "32c2g5dw|cpu=32,gres/gpu=2|cpu=32,gres/gpu=2|gres/gpu=1|5-00:00:00|||DenyOnLimit",
            "",
        ]
    )
    monkeypatch.setattr(queries_mod, "capture_remote", lambda _s, _lines: payload)
    qos, active = fetch_qos_and_active(make_session())
    assert qos.min_gpus == 1
    assert active == []


def test_is_project_job_matches_lustre_symlink_and_select_filters() -> None:
    """Handles `/iitgn/home/...` symlink canonicalization from Slurm `WorkDir`."""
    session = make_session(project="demo", user="alice")
    assert is_project_job(
        "/iitgn/home/alice/singularity-hpc/projects/demo/code/x", "", session.layout
    )
    assert not is_project_job(
        "/iitgn/home/alice/singularity-hpc/projects/demo2/code/x", "", session.layout
    )
    jobs = [
        make_active_job("1", work_dir="/iitgn/home/alice/singularity-hpc/projects/demo/code/a"),
        make_active_job("2", work_dir="/home/alice/singularity-hpc/projects/other/code/b"),
    ]
    assert [j.job_id for j in select_project_active(jobs, session.layout, include_all=False)] == [
        "1"
    ]
    assert len(select_project_active(jobs, session.layout, include_all=True)) == 2


def test_fetch_log_probes_generates_valid_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generated log-probe snippet is valid `bash` syntax."""
    captured: list[str] = []

    def fake_capture(_session: object, lines: list[str]) -> str:
        captured.extend(lines)
        return ""

    monkeypatch.setattr(queries_mod, "capture_remote", fake_capture)
    queries_mod.fetch_log_probes(make_session(), ["/home/alice/logs/a b.out"])
    assert_valid_bash("\n".join(captured))
