# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.pull`."""

from __future__ import annotations

import argparse
import hashlib
import io
import tarfile
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest
from factories import assert_valid_bash, make_session

import singularity_hpc.actions.pull as pull_mod
from singularity_hpc.paths import replaced_backup_dir

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _make_tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=f"./{name}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_build_manifest_lines_valid_bash_and_nul_parser() -> None:
    """Manifest generator is valid bash and `parse_manifest` handles spaces and special chars."""
    lines = pull_mod.build_manifest_lines("/home/alice/p", "outputs/run 1")
    assert_valid_bash("\n".join(lines))

    h = hashlib.sha256(b"abc").hexdigest()
    raw = f"{h}\0{3}\0outputs/run 1/file with spaces.txt\0"
    assert pull_mod.parse_manifest(raw) == [(h, 3, "outputs/run 1/file with spaces.txt")]


def test_pull_verifies_sha_and_backs_up_replaced_files_into_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pull` blocks differing files without `--replace` and backs them up under state dir."""
    payload = b"fresh remote metrics\n"
    digest = hashlib.sha256(payload).hexdigest()
    rel = "outputs/run1/metrics.json"
    manifest = f"{digest}\0{len(payload)}\0{rel}\0"

    monkeypatch.setattr(pull_mod, "capture_remote", lambda _s, _l: manifest)
    monkeypatch.setattr(pull_mod, "check_local_disk_space", lambda *_a: None)

    captured_cmds: list[list[str]] = []

    @contextmanager
    def fake_stream(_s: object, lines: list[str], **_kw: object) -> Generator[io.BytesIO]:
        captured_cmds.append(list(lines))
        yield io.BytesIO(_make_tar_bytes({rel: payload}))

    monkeypatch.setattr(pull_mod, "stream_remote_stdout", fake_stream)

    dest_file = tmp_path / "metrics.json"
    dest_file.write_text("old local content\n", encoding="utf-8")

    with pytest.raises(ValueError, match="differ from Singularity"):
        pull_mod.run_pull(
            make_session(),
            argparse.Namespace(remote_path=rel, local_dest=str(dest_file), replace=False),
        )
    assert dest_file.read_text(encoding="utf-8") == "old local content\n"

    pull_mod.run_pull(
        make_session(),
        argparse.Namespace(remote_path=rel, local_dest=str(dest_file), replace=True),
    )
    assert captured_cmds
    tar_line = captured_cmds[0][0]
    assert tar_line.index("-C") < tar_line.index("-T")
    assert dest_file.read_bytes() == payload
    backups = list(replaced_backup_dir().rglob("metrics.json"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "old local content\n"


def test_pull_rejects_dir_collision_and_corrupt_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejects overwriting a local directory with a file, and aborts on SHA-256 mismatch."""
    payload = b"expected\n"
    digest = hashlib.sha256(payload).hexdigest()
    rel = "outputs/run1/data.txt"
    manifest = f"{digest}\0{len(payload)}\0{rel}\0"
    monkeypatch.setattr(pull_mod, "capture_remote", lambda _s, _l: manifest)
    monkeypatch.setattr(pull_mod, "check_local_disk_space", lambda *_a: None)

    # Local directory exists where file `outputs/run1/data.txt` should be written.
    dir_collision = tmp_path / "run1" / "data.txt"
    dir_collision.mkdir(parents=True)
    with pytest.raises(ValueError, match="existing directory"):
        pull_mod.run_pull(
            make_session(),
            argparse.Namespace(
                remote_path="outputs/run1", local_dest=str(tmp_path / "run1"), replace=True
            ),
        )

    # Corrupt tar content fails SHA-256 verification before touching destination.
    @contextmanager
    def corrupt_stream(_s: object, _l: object, **_kw: object) -> Generator[io.BytesIO]:
        yield io.BytesIO(_make_tar_bytes({rel: b"corrupted!\n"}))

    monkeypatch.setattr(pull_mod, "stream_remote_stdout", corrupt_stream)
    target = tmp_path / "fresh.txt"
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        pull_mod.run_pull(
            make_session(),
            argparse.Namespace(remote_path=rel, local_dest=str(target), replace=False),
        )
    assert not target.exists()
