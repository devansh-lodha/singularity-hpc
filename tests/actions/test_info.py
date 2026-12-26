# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.info`."""

from __future__ import annotations

import argparse
import logging
from typing import TYPE_CHECKING

from factories import (
    make_active_job,
    make_cluster_job,
    make_node,
    make_quota,
    make_session,
    make_snapshot,
    make_standard_qos,
)

import singularity_hpc.actions.info as info_mod

if TYPE_CHECKING:
    import pytest


def test_info_logs_nodes_qos_and_quota_warnings(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`info` prints node summary, effective QoS usage, and warns at >=75% / >=85% quota."""
    snapshot = make_snapshot(
        nodes=[make_node("node1"), make_node("node2", cpus_alloc=0, gpus_alloc=0)],
        qos=make_standard_qos(),
        active=[make_active_job("1", cpus=8, gpus=1)],
        quota=make_quota(430.0, 9999),
    )
    monkeypatch.setattr(info_mod, "fetch_cluster_snapshot", lambda _s: snapshot)

    with caplog.at_level(logging.INFO):
        info_mod.run_info(make_session(), argparse.Namespace(queue=False))

    text = "\n".join(r.message for r in caplog.records)
    assert "7/8 L40S GPUs free" in text
    assert "using 8/32 CPUs, 1/2 GPUs" in text
    assert "GPUs free up" not in text
    assert any(r.levelno == logging.WARNING and ">=85%" in r.message for r in caplog.records)


def test_info_logs_gpu_releases_pending_summary_and_ignores_drained_nodes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Reports soonest GPU releases with owners, skips draining nodes, and summarizes queue."""
    snapshot = make_snapshot(
        nodes=[
            make_node("node1", state="MIXED+DRAIN", gpus_alloc=2),
            make_node("node2", state="ALLOCATED", gpus_alloc=4),
        ],
        qos=make_standard_qos(),
        quota=make_quota(10.0, 10),
        cluster_jobs=[
            make_cluster_job("1", user="alice", node_list="node1", gpus=1, time_left_seconds=1800),
            make_cluster_job("2", user="bob", node_list="node2", gpus=1, time_left_seconds=13500),
            make_cluster_job("3", user="carol", node_list="node2", gpus=1, time_left_seconds=36000),
            make_cluster_job("4", user="dave", node_list="node2", gpus=2, time_left_seconds=90000),
            make_cluster_job(
                "5",
                user="erin",
                name="eval",
                state="PENDING",
                node_list="",
                gpus=2,
                time_left_seconds=None,
                reason="Resources",
            ),
        ],
    )
    monkeypatch.setattr(info_mod, "fetch_cluster_snapshot", lambda _s: snapshot)

    with caplog.at_level(logging.INFO):
        info_mod.run_info(make_session(), argparse.Namespace(queue=False))

    text = "\n".join(r.message for r in caplog.records)
    assert (
        "node1 +1 in 00:30:00 (alice), node2 +1 in 03:45:00 (bob), node2 +1 in 10:00:00 (carol)"
        in text
    )
    assert "(+1 more)" in text
    # `node1` is DRAIN, so 2 GPUs on one allocatable node waits for `node2` at 10:00:00.
    assert "2 on one node: node2 in 10:00:00" in text
    assert "Cluster queue: 1 pending job(s) requesting 2 GPU(s) (pass --queue for details)" in text
    assert "running:" not in text


def test_info_queue_flag_lists_running_holders_and_pending_jobs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`info --queue` prints per-job running GPU holders and waiting entries."""
    snapshot = make_snapshot(
        nodes=[make_node("node1", gpus_alloc=3)],
        qos=make_standard_qos(),
        quota=make_quota(25.0, 50),
        cluster_jobs=[
            make_cluster_job(
                "10", user="alice", name="train-a", node_list="node1", gpus=2, time_left_seconds=0
            ),
            make_cluster_job(
                "11",
                user="bob",
                name="train-b",
                node_list="node1",
                gpus=1,
                time_left_seconds=None,
            ),
            make_cluster_job(
                "12",
                user="carol",
                name="sweep",
                state="PENDING",
                node_list="",
                gpus=1,
                time_left_seconds=None,
                reason="Priority",
            ),
        ],
    )
    monkeypatch.setattr(info_mod, "fetch_cluster_snapshot", lambda _s: snapshot)

    with caplog.at_level(logging.INFO):
        info_mod.run_info(make_session(), argparse.Namespace(queue=True))

    text = "\n".join(r.message for r in caplog.records)
    assert "running: node1 | 2 GPUs | 00:00:00 left | alice | train-a" in text
    assert "running: node1 | 1 GPU | unlimited | bob | train-b" in text
    assert "pending 1: carol | sweep | 1 GPU | Priority" in text
    assert "pass --queue" not in text
