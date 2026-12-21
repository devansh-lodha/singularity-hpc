# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.info`."""

from __future__ import annotations

import argparse
import logging
from typing import TYPE_CHECKING

from factories import make_active_job, make_node, make_quota, make_session, make_standard_qos

import singularity_hpc.actions.info as info_mod

if TYPE_CHECKING:
    import pytest


def test_info_logs_nodes_qos_and_quota_warnings(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`info` prints node summary, effective QoS usage, and warns at >=75% / >=85% quota."""
    monkeypatch.setattr(
        info_mod,
        "fetch_cluster_snapshot",
        lambda _s: (
            [make_node("node1"), make_node("node2", cpus_alloc=0, gpus_alloc=0)],
            make_standard_qos(),
            [make_active_job("1", cpus=8, gpus=1)],
            make_quota(430.0, 9999),
        ),
    )

    with caplog.at_level(logging.INFO):
        info_mod.run_info(make_session(), argparse.Namespace())

    text = "\n".join(r.message for r in caplog.records)
    assert "7/8 L40S GPUs free" in text
    assert "using 8/32 CPUs, 1/2 GPUs" in text
    assert any(r.levelno == logging.WARNING and ">=85%" in r.message for r in caplog.records)
