# Copyright 2026 Devansh Lodha. MIT License.
"""Exhaustive regression and edge-case tests covering every live-verified behavior."""

from __future__ import annotations

import argparse
import io
import json
import logging
import subprocess
import tarfile
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from singularity_hpc.actions.jobs import run_jobs
from singularity_hpc.actions.pull import run_pull
from singularity_hpc.actions.push import run_push
from singularity_hpc.actions.submit import run_submit
from singularity_hpc.actions.watch import run_watch
from singularity_hpc.cli import main
from singularity_hpc.config import ClusterConfig
from singularity_hpc.guards import record_action
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.queries import is_project_job, parse_log_probes
from singularity_hpc.report import format_active_job, format_finished_job
from singularity_hpc.slurm import (
    ActiveJob,
    FinishedJob,
    JobSpec,
    QosLimits,
    effective_active_usage,
    expand_slurm_log_path,
    parse_squeue,
    validate_job_spec,
)
from singularity_hpc.ssh import Session

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _session(project: str = "p1") -> Session:
    cfg = ClusterConfig(project=project, poll_seconds=60)
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project=project)
    return Session(config=cfg, user="alice", layout=layout)


def test_expand_slurm_log_path_and_squeue_array_parsing() -> None:
    """`parse_squeue` expands `%A_%a`, `%j`, and `%x` tokens and handles `(null)`."""
    assert expand_slurm_log_path("/logs/%x-%A_%a.out", "7951_0", "arr") == "/logs/arr-7951_0.out"
    assert expand_slurm_log_path("/logs/demo-%j.out", "7953", "demo") == "/logs/demo-7953.out"
    assert expand_slurm_log_path("(null)", "7953", "demo") == ""
    assert "%a" in expand_slurm_log_path("/logs/arr-%A_%a.out", "7951_[1-3%1]", "arr")

    raw = (
        "7951_1|arr|PENDING|gpu|2|4G|gres/gpu:L40S:1|0:00|5:00|(JobArrayTaskLimit)||"
        "2026-12-21T13:00:00|N/A|/home/alice/singularity-hpc/projects/p1|"
        "/home/alice/singularity-hpc/projects/p1/logs/arr-%A_%a.out\n"
        "7951_0|arr|RUNNING|gpu|2|4G|gres/gpu:L40S:1|0:04|5:00|node1|node1|"
        "2026-12-21T13:00:00|2026-12-21T13:00:01|/home/alice/singularity-hpc/projects/p1|"
        "/home/alice/singularity-hpc/projects/p1/logs/arr-%A_%a.out\n"
    )
    jobs = parse_squeue(raw)
    assert len(jobs) == 2
    assert jobs[1].stdout_path == "/home/alice/singularity-hpc/projects/p1/logs/arr-7951_0.out"
    assert effective_active_usage(jobs) == (2, 1, 1)

    qos = QosLimits("32c2g5dw", "faculty", 32, 2, 5 * 86400, None, None, min_gpus=1)
    second = JobSpec("second", 2, 1, "4G", "00:05:00", ("echo", "ok"))
    assert validate_job_spec(second, qos, jobs, ClusterConfig(project="p1")) == []


def test_is_project_job_normalizes_iitgn_home_symlink() -> None:
    """`/iitgn/home/<user>` and `/home/<user>` match identically for project scoping."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="p1")
    assert is_project_job("/iitgn/home/alice/singularity-hpc/projects/p1/code/abc", "", layout)
    assert is_project_job("", "/iitgn/home/alice/singularity-hpc/projects/p1/logs/a.out", layout)
    assert not is_project_job("/iitgn/home/alice/singularity-hpc/projects/p2", "", layout)


def test_parse_log_probes_and_hang_warnings() -> None:
    """Log probes distinguish nonempty, empty, and missing files and drive hang warnings."""
    raw = (
        "==> /logs/a.out\nNONEMPTY 1900\nepoch 3 loss 0.42\n"
        "==> /logs/b.out\nEMPTY 400\n"
        "==> /logs/c.out\nMISSING 0\n"
    )
    probes = parse_log_probes(raw)
    assert probes["/logs/a.out"] == (True, 1900, "epoch 3 loss 0.42")
    assert probes["/logs/b.out"] == (False, 400, "")
    assert probes["/logs/c.out"] == (False, 0, "")

    silent_job = ActiveJob(
        "10",
        "train",
        "RUNNING",
        "gpu",
        4,
        "16G",
        "gpu:L40S:1",
        "00:40:00",
        "02:00:00",
        "node1",
        "node1",
        "",
        "",
        "/home/alice/singularity-hpc/projects/p1",
        "/logs/a.out",
    )
    lines = format_active_job(silent_job, probes["/logs/a.out"])
    assert any("last log: epoch 3 loss 0.42" in line.text for line in lines)
    assert any(line.level == logging.WARNING and "silent for 31 min" in line.text for line in lines)

    no_out_job = ActiveJob(
        "11",
        "stuck",
        "RUNNING",
        "gpu",
        4,
        "16G",
        "gpu:L40S:1",
        "00:06:00",
        "02:00:00",
        "node1",
        "node1",
        "",
        "",
        "/home/alice/singularity-hpc/projects/p1",
        "/logs/b.out",
    )
    lines2 = format_active_job(no_out_job, probes["/logs/b.out"])
    assert any(
        line.level == logging.WARNING and "no log output yet" in line.text for line in lines2
    )


def test_format_finished_job_warns_on_abnormal_exit() -> None:
    """Non-zero exit code or TIMEOUT triggers a WARNING even if state is COMPLETED."""
    ok = FinishedJob(
        "1",
        "ok",
        "COMPLETED",
        "0:0",
        "00:05:00",
        "01:00:00",
        4,
        1,
        1024.0,
        "00:05:00",
        "node1",
        "/p",
    )
    assert all(line.level == logging.INFO for line in format_finished_job(ok))

    bad = FinishedJob(
        "2", "to", "TIMEOUT", "0:0", "01:00:00", "01:00:00", 4, 1, 2048.0, "01:00:00", "node1", "/p"
    )
    assert any(line.level == logging.WARNING for line in format_finished_job(bad))


def test_push_sync_single_file_vs_directory_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-file sync creates parent dir only, strips group/other perms, and omits `--delete`."""
    sess = _session("p1")
    f = tmp_path / "weights.bin"
    f.write_bytes(b"abc")

    mkdir_calls: list[list[str]] = []
    rsync_calls: list[list[str]] = []

    monkeypatch.setattr(
        "singularity_hpc.actions.push.run_remote",
        lambda _s, lines, **_kw: mkdir_calls.append(list(lines)),
    )
    monkeypatch.setattr(
        "singularity_hpc.actions.push.subprocess.run",
        lambda cmd, **_kw: rsync_calls.append(list(cmd)),
    )

    run_push(
        sess,
        argparse.Namespace(
            source=str(f),
            mode="sync",
            ref="HEAD",
            to="models/weights.bin",
            allow_unpushed=False,
            allow_dirty=False,
        ),
    )
    assert mkdir_calls[0] == ["mkdir -p /home/alice/singularity-hpc/projects/p1/models"]
    assert "--chmod=go-rwx" in rsync_calls[0]
    assert "--delete" not in rsync_calls[0]
    assert rsync_calls[0][-1].endswith("/projects/p1/models/weights.bin")

    # Directory sync creates the directory itself and includes `--delete`.
    d = tmp_path / "src_dir"
    d.mkdir()
    run_push(
        sess,
        argparse.Namespace(
            source=str(d),
            mode="sync",
            ref="HEAD",
            to="code/my-sync",
            allow_unpushed=False,
            allow_dirty=False,
        ),
    )
    assert mkdir_calls[1] == ["mkdir -p /home/alice/singularity-hpc/projects/p1/code/my-sync"]
    assert "--delete" in rsync_calls[1]
    assert rsync_calls[1][-1].endswith("/projects/p1/code/my-sync/")


def test_submit_waits_for_qos_headroom_and_writes_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`submit --wait` retries when QoS is full, then submits and writes JSON metadata."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path))
    sess = _session("p1")
    qos = QosLimits("32c2g5dw", "faculty", 32, 2, 5 * 86400, None, None, min_gpus=1)
    busy = [
        ActiveJob(
            "1",
            "x",
            "RUNNING",
            "gpu",
            8,
            "32G",
            "gpu:L40S:2",
            "0:10",
            "1:00",
            "",
            "n1",
            "",
            "",
            "/home/alice/singularity-hpc/projects/p1",
            "",
        ),
    ]
    active_polls = iter([busy, []])
    captured: list[tuple[list[str], str | None]] = []

    monkeypatch.setattr("singularity_hpc.actions.submit.fetch_qos", lambda _s: qos)
    monkeypatch.setattr(
        "singularity_hpc.actions.submit.fetch_active_jobs", lambda _s: next(active_polls)
    )
    monkeypatch.setattr("singularity_hpc.actions.submit.time.sleep", lambda _s: None)

    def fake_capture(
        _s: Session, lines: list[str], *, input_text: str | None = None, **_kw: object
    ) -> str:
        captured.append((list(lines), input_text))
        return "8001;singularity\n" if lines == ["sbatch --parsable"] else ""

    monkeypatch.setattr("singularity_hpc.actions.submit.capture_remote", fake_capture)

    args = argparse.Namespace(
        name="run1",
        cpus=4,
        gpus=1,
        mem="16G",
        time="01:00:00",
        workdir=None,
        array=None,
        after=None,
        env=None,
        offline=True,
        keep_env=False,
        wait=True,
        cmd=["--", "python", "train.py"],
    )
    run_submit(sess, args)
    assert captured[0][0] == ["sbatch --parsable"]
    assert captured[1][1] is not None
    meta = json.loads(captured[1][1])
    assert meta["job_id"] == "8001"
    assert meta["project"] == "p1"


def test_pull_aborts_on_sha256_mismatch_without_touching_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupted transfer stream fails SHA-256 verification and leaves destination untouched."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    sess = _session("p1")

    manifest = f"{'0' * 64}|5|outputs/a.txt\n"

    @contextmanager
    def bad_stream(_s: Session, _lines: list[str]) -> Generator[io.BytesIO]:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            info = tarfile.TarInfo(name="outputs/a.txt")
            info.size = 5
            tf.addfile(info, io.BytesIO(b"hello"))
        buf.seek(0)
        yield buf

    monkeypatch.setattr("singularity_hpc.actions.pull.capture_remote", lambda _s, _l: manifest)
    monkeypatch.setattr("singularity_hpc.actions.pull.stream_remote_stdout", bad_stream)

    dest = tmp_path / "a.txt"
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        run_pull(
            sess,
            argparse.Namespace(remote_path="outputs/a.txt", local_dest=str(dest), replace=False),
        )
    assert not dest.exists()


def test_watch_stops_after_three_consecutive_ssh_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three consecutive SSH errors stop `watch --stop-on-warning` cleanly."""
    sess = _session("p1")

    def boom(_s: Session) -> list[ActiveJob]:
        raise subprocess.CalledProcessError(255, ["ssh"])

    monkeypatch.setattr("singularity_hpc.actions.watch.fetch_active_jobs", boom)
    monkeypatch.setattr("singularity_hpc.actions.watch.time.sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="3 consecutive SSH/Slurm poll failures"):
        run_watch(sess, argparse.Namespace(stop_on_warning=True, interval=60, all=False))


def test_cli_poll_limit_and_ssh_255_return_clean_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CLI catches poll-limit errors and SSH exit 255 without dumping Python tracebacks."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    record_action("info", {"project": "demo", "ssh_alias": None}, "succeeded", 0.2)
    with caplog.at_level(logging.ERROR):
        code = main(["--project", "demo", "info"])
    assert code == 1
    assert "minimum interval" in caplog.text

    def ssh_down(_cfg: ClusterConfig) -> Session:
        raise subprocess.CalledProcessError(255, ["ssh"])

    monkeypatch.setattr("singularity_hpc.cli.open_session", ssh_down)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        code2 = main(["--project", "demo2", "info"])
    assert code2 == 255
    assert "check IITGN campus network/VPN" in caplog.text


def test_jobs_filters_by_project_and_notes_other_active_jobs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`jobs` hides other projects' active jobs unless `--all` is passed and logs a note."""
    sess = _session("p1")
    other = ActiveJob(
        "9",
        "other",
        "RUNNING",
        "gpu",
        4,
        "16G",
        "gpu:L40S:1",
        "0:10",
        "1:00",
        "node1",
        "node1",
        "",
        "",
        "/home/alice/singularity-hpc/projects/p2",
        "",
    )
    monkeypatch.setattr("singularity_hpc.actions.jobs.fetch_active_jobs", lambda _s: [other])
    with caplog.at_level(logging.INFO):
        run_jobs(sess, argparse.Namespace(finished=False, days=7, all=False))
    assert "no jobs found in project 'p1'" in caplog.text
    assert "1 other active job(s)" in caplog.text
