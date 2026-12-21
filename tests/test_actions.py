# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for actions: show, push, submit, stop, clean, pull, watch, info, and CLI."""

from __future__ import annotations

import hashlib
import io
import logging
import shutil
import subprocess
import tarfile
from argparse import Namespace as SimpleNamespace
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from singularity_hpc.actions.clean import run_clean
from singularity_hpc.actions.info import run_info
from singularity_hpc.actions.pull import build_manifest_lines, run_pull
from singularity_hpc.actions.push import build_git_push_lines
from singularity_hpc.actions.show import build_show_lines, run_show
from singularity_hpc.actions.stop import run_stop
from singularity_hpc.actions.watch import run_watch
from singularity_hpc.cli import main
from singularity_hpc.config import ClusterConfig
from singularity_hpc.paths import RemoteLayout
from singularity_hpc.report import format_active_job
from singularity_hpc.slurm import ActiveJob, FinishedJob, LustreQuota, NodeStatus, QosLimits
from singularity_hpc.ssh import Session, wrap_login_script

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _session(project: str = "p1") -> Session:
    cfg = ClusterConfig(project=project, poll_seconds=60)
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project=project)
    return Session(config=cfg, user="alice", layout=layout)


def _bash_syntax_ok(script: str) -> None:
    bash_bin = shutil.which("bash")
    assert bash_bin is not None
    proc = subprocess.run(  # noqa: S603
        [bash_bin, "-n"],
        input=script,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_generated_remote_scripts_pass_bash_n_with_special_chars() -> None:
    """Every hand-written remote bash snippet stays syntactically valid with tricky names."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="p1")
    tricky = "/home/alice/singularity-hpc/projects/p1/logs/my 'job' $1.out"
    _bash_syntax_ok(wrap_login_script(layout, build_show_lines(tricky, 20), ensure_dirs=False))
    _bash_syntax_ok(
        wrap_login_script(layout, build_git_push_lines(tricky, "abcd"), ensure_dirs=True)
    )
    _bash_syntax_ok(
        wrap_login_script(
            layout, build_manifest_lines(layout.project_dir, "outputs/a b'c"), ensure_dirs=False
        )
    )


def test_cli_submit_dry_run_requires_no_ssh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`submit --dry-run` validates locally and prints the `#SBATCH` script without SSH."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    with caplog.at_level(logging.INFO):
        code = main(
            [
                "--project",
                "demo",
                "submit",
                "--dry-run",
                "--name",
                "pilot",
                "--cpus",
                "4",
                "--gpus",
                "1",
                "--mem",
                "32G",
                "--time",
                "01:00:00",
                "--",
                "python",
                "train.py",
            ]
        )
    assert code == 0
    assert "#SBATCH --gres=gpu:L40S:1" in caplog.text


def test_show_rejects_nonpositive_lines() -> None:
    """`show --lines 0` fails fast before invoking SSH."""
    with pytest.raises(ValueError, match="at least 1"):
        run_show(_session(), SimpleNamespace(path="logs", lines=0))


def test_stop_verifies_ownership_and_project_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """`stop` refuses unknown jobs and jobs in other projects unless `--all` is passed."""
    sess = _session("p1")
    jobs = [
        ActiveJob(
            "101",
            "a",
            "RUNNING",
            "gpu",
            4,
            "16G",
            "",
            "0:10",
            "1:00",
            "",
            "node1",
            "",
            "",
            "/home/alice/singularity-hpc/projects/p1",
            "",
        ),
        ActiveJob(
            "202",
            "b",
            "RUNNING",
            "gpu",
            4,
            "16G",
            "",
            "0:10",
            "1:00",
            "",
            "node1",
            "",
            "",
            "/home/alice/singularity-hpc/projects/other",
            "",
        ),
    ]
    called: list[list[str]] = []
    monkeypatch.setattr("singularity_hpc.actions.stop.fetch_active_jobs", lambda _s: jobs)
    monkeypatch.setattr(
        "singularity_hpc.actions.stop.run_remote",
        lambda _s, lines: called.append(list(lines)),
    )

    with pytest.raises(ValueError, match="not an active job"):
        run_stop(sess, SimpleNamespace(job_ids=["999"], all=False))

    with pytest.raises(ValueError, match="another workspace"):
        run_stop(sess, SimpleNamespace(job_ids=["202"], all=False))

    run_stop(sess, SimpleNamespace(job_ids=["101"], all=False))
    assert called == [["scancel 101"]]

    run_stop(sess, SimpleNamespace(job_ids=["202"], all=True))
    assert called[-1] == ["scancel 202"]


def test_clean_blocks_code_deletion_while_project_job_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`clean code/<ref>` stops while a project job runs, whereas `clean temp/...` proceeds."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path))
    sess = _session("p1")
    active = [
        ActiveJob(
            "101",
            "a",
            "RUNNING",
            "gpu",
            4,
            "16G",
            "",
            "0:10",
            "1:00",
            "",
            "node1",
            "",
            "",
            "/home/alice/singularity-hpc/projects/p1/code/abc",
            "",
        ),
    ]
    deleted: list[list[str]] = []
    monkeypatch.setattr("singularity_hpc.actions.clean.fetch_active_jobs", lambda _s: active)
    monkeypatch.setattr(
        "singularity_hpc.actions.clean.run_remote",
        lambda _s, lines: deleted.append(list(lines)),
    )

    with pytest.raises(ValueError, match=r"active job\(s\)"):
        run_clean(sess, SimpleNamespace(path="code/abc"))

    run_clean(sess, SimpleNamespace(path="temp/scratch"))
    assert len(deleted) == 1


def test_info_warns_above_quota_threshold(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`info` emits a CRITICAL warning once Lustre usage reaches 85% of the 500 GiB limit."""
    sess = _session("p1")
    monkeypatch.setattr(
        "singularity_hpc.actions.info.fetch_nodes",
        lambda _s: [NodeStatus("node1", "IDLE", 128, 0, 4, 0, 515146, 500000, 0, 0.1)],
    )
    monkeypatch.setattr(
        "singularity_hpc.actions.info.fetch_qos",
        lambda _s: QosLimits("32c2g5dw", "faculty", 32, 2, 5 * 86400, None, None),
    )
    monkeypatch.setattr("singularity_hpc.actions.info.fetch_active_jobs", lambda _s: [])
    monkeypatch.setattr(
        "singularity_hpc.actions.info.fetch_lustre_quota",
        lambda _s: LustreQuota(used_kbytes=440 * 1024 * 1024, files=500),
    )
    with caplog.at_level(logging.INFO):
        run_info(sess, SimpleNamespace())
    assert "CRITICAL >=85% quota" in caplog.text


def test_watch_stops_on_new_warning_after_initial_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    """`watch --stop-on-warning` reports initial state without stopping, then stops on failure."""
    sess = _session("p1")
    job = ActiveJob(
        "500",
        "train",
        "RUNNING",
        "gpu",
        8,
        "32G",
        "gpu:L40S:1",
        "00:01:00",
        "01:00:00",
        "None",
        "node1",
        "",
        "",
        "/home/alice/singularity-hpc/projects/p1",
        "/home/alice/singularity-hpc/projects/p1/logs/train-500.out",
    )
    polls = iter([[job], []])
    monkeypatch.setattr("singularity_hpc.actions.watch.fetch_active_jobs", lambda _s: next(polls))
    monkeypatch.setattr(
        "singularity_hpc.actions.watch.fetch_finished_jobs",
        lambda _s, **_kw: [
            FinishedJob(
                "500",
                "train",
                "OUT_OF_MEMORY",
                "0:125",
                "00:02:00",
                "01:00:00",
                8,
                1,
                32768.0,
                "00:02:00",
                "node1",
                "/home/alice/singularity-hpc/projects/p1",
            )
        ],
    )
    monkeypatch.setattr("singularity_hpc.actions.watch.fetch_log_probes", lambda _s, _p: {})
    monkeypatch.setattr("singularity_hpc.actions.watch.time.sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="watch stopped at the warning above"):
        run_watch(sess, SimpleNamespace(stop_on_warning=True, interval=60, all=False))


def test_pull_verifies_sha256_and_protects_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pull` checks SHA-256, skips matching files, blocks overwrite without `--replace`."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    sess = _session("p1")

    payload = b"hello verified artifact\n"
    digest = hashlib.sha256(payload).hexdigest()
    manifest = f"{digest}|{len(payload)}|outputs/result.txt\n"

    def make_tar_bytes(content: bytes) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            info = tarfile.TarInfo(name="outputs/result.txt")
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
        return buf.getvalue()

    @contextmanager
    def fake_stream(_s: Session, _lines: list[str]) -> Generator[io.BytesIO]:
        yield io.BytesIO(make_tar_bytes(payload))

    monkeypatch.setattr("singularity_hpc.actions.pull.capture_remote", lambda _s, _l: manifest)
    monkeypatch.setattr("singularity_hpc.actions.pull.stream_remote_stdout", fake_stream)

    dest = tmp_path / "result.txt"
    run_pull(
        sess, SimpleNamespace(remote_path="outputs/result.txt", local_dest=str(dest), replace=False)
    )
    assert dest.read_bytes() == payload

    # Different local file is refused without --replace.
    dest.write_bytes(b"older local version\n")
    with pytest.raises(ValueError, match="differ from Singularity"):
        run_pull(
            sess,
            SimpleNamespace(remote_path="outputs/result.txt", local_dest=str(dest), replace=False),
        )

    # With --replace, existing file is backed up and replaced.
    run_pull(
        sess, SimpleNamespace(remote_path="outputs/result.txt", local_dest=str(dest), replace=True)
    )
    assert dest.read_bytes() == payload
    backups = list((tmp_path / ".singularity-replaced").rglob("result.txt"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"older local version\n"


def test_stuck_pending_reason_emits_warning_without_double_parens() -> None:
    """`(DependencyNeverSatisfied)` emits a clean WARNING so `watch` wakes up."""
    job = ActiveJob(
        "7944",
        "chain-check",
        "PENDING",
        "gpu",
        2,
        "4G",
        "gpu:L40S:1",
        "0:00",
        "5:00",
        "(DependencyNeverSatisfied)",
        "",
        "",
        "",
        "/home/alice/singularity-hpc/projects/p1",
        "",
    )
    lines = format_active_job(job)
    warnings = [line for line in lines if line.level == logging.WARNING]
    assert len(warnings) == 1
    assert "cannot start (DependencyNeverSatisfied)" in warnings[0].text
    assert "((" not in warnings[0].text
