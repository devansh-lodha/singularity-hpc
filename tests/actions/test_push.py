# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.actions.push`."""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import tarfile
from typing import TYPE_CHECKING

import pytest
from factories import assert_valid_bash, make_session

import singularity_hpc.actions.push as push_mod

if TYPE_CHECKING:
    from pathlib import Path


def test_push_remote_scripts_pass_bash_syntax_check() -> None:
    """All three push shell wrappers (`git`, `sync dir`, `sync file`) pass `bash -n`."""
    scripts = [
        push_mod.build_git_push_lines("/home/alice/p/code/abc123", "deadbeef"),
        push_mod.build_sync_dir_lines("/home/alice/p/code/sync dir", "deadbeef"),
        push_mod.build_sync_file_lines("/home/alice/p/code/sync/my file.txt", "deadbeef"),
    ]
    for lines in scripts:
        assert_valid_bash("\n".join(lines))


def test_push_sync_filters_excludes_and_strips_group_other_perms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filtered tar stream excludes `.git`/`.venv`/`__pycache__` and strips mode bits to `0o700`."""
    src = tmp_path / "wheelhouse"
    src.mkdir()
    (src / "good.txt").write_text("hello", encoding="utf-8")
    (src / "good.txt").chmod(0o644)
    (src / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (src / "run.sh").chmod(0o755)
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (src / ".venv").mkdir()
    (src / ".venv" / "pyvenv.cfg").write_text("x", encoding="utf-8")

    captured_tar = bytearray()

    def fake_run_remote(
        _s: object, _lines: object, *, stdin: io.BufferedIOBase, **_kw: object
    ) -> None:
        captured_tar.extend(stdin.read())

    monkeypatch.setattr(push_mod, "run_remote", fake_run_remote)
    args = argparse.Namespace(
        source=str(src),
        mode="sync",
        ref="HEAD",
        to="wheelhouse",
        allow_unpushed=False,
        allow_dirty=False,
    )
    push_mod.run_push(make_session(), args)

    with tarfile.open(fileobj=io.BytesIO(captured_tar), mode="r:") as tf:
        members = {m.name: m.mode for m in tf.getmembers()}
    assert "good.txt" in members
    assert "run.sh" in members
    assert all("__pycache__" not in name and ".venv" not in name for name in members)
    assert members["good.txt"] == 0o600
    assert members["run.sh"] == 0o700


def test_push_auto_selects_sync_for_subdir_and_single_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto mode uses `sync` for a subdirectory inside a git repo and for a single file."""
    git = shutil.which("git")
    assert git is not None
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run([git, "init", "-q"], cwd=repo, check=True)  # noqa: S603
    sub = repo / "sub"
    sub.mkdir()
    single = sub / "script.py"
    single.write_text("print(1)\n", encoding="utf-8")

    modes_called: list[str] = []
    monkeypatch.setattr(
        push_mod, "_push_sync", lambda _s, p, _a: modes_called.append(f"sync:{p.name}")
    )
    monkeypatch.setattr(
        push_mod, "_push_git", lambda _s, p, _a: modes_called.append(f"git:{p.name}")
    )

    base_ns = {
        "mode": "auto",
        "ref": "HEAD",
        "to": None,
        "allow_unpushed": False,
        "allow_dirty": False,
    }
    push_mod.run_push(make_session(), argparse.Namespace(source=str(sub), **base_ns))
    push_mod.run_push(make_session(), argparse.Namespace(source=str(single), **base_ns))
    push_mod.run_push(make_session(), argparse.Namespace(source=str(repo), **base_ns))

    assert modes_called == ["sync:sub", "sync:script.py", "git:repo"]

    with pytest.raises(ValueError, match="requires a git repository directory"):
        push_mod.run_push(
            make_session(), argparse.Namespace(source=str(single), **{**base_ns, "mode": "git"})
        )

    with pytest.raises(FileNotFoundError, match="does not exist"):
        push_mod.run_push(
            make_session(), argparse.Namespace(source=str(tmp_path / "missing"), **base_ns)
        )
