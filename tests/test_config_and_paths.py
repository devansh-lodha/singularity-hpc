# Copyright 2026 Devansh Lodha. MIT License.
"""Tests for configuration loading, validation, and workspace path confinement."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from singularity_hpc.config import (
    DEFAULT_HOST_KEY_SHA256,
    DEFAULT_PORT,
    load_config,
    sanitize_directory_name,
    validate_project_name,
)
from singularity_hpc.paths import RemoteLayout, resolve_inside

if TYPE_CHECKING:
    from pathlib import Path


def test_default_config_loads_without_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defaults work out of the box with project inferred from directory name."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    work = tmp_path / "my_vlm_exp"
    work.mkdir()
    cfg = load_config(cwd=work)
    assert cfg.ssh_alias == "singularity"
    assert cfg.port == DEFAULT_PORT
    assert cfg.host_key_sha256 == DEFAULT_HOST_KEY_SHA256
    assert cfg.project == "my_vlm_exp"


def test_config_precedence_global_project_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI overrides project `.singularity.toml`, which overrides global config."""
    xdg = tmp_path / "xdg"
    global_cfg = xdg / "singularity-hpc" / "config.toml"
    global_cfg.parent.mkdir(parents=True)
    global_cfg.write_text(
        'ssh_alias = "global-alias"\nmax_gpus = 2\npoll_seconds = 120\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    repo = tmp_path / "repo"
    sub = repo / "nested" / "dir"
    sub.mkdir(parents=True)
    (repo / ".singularity.toml").write_text(
        'project = "proj-from-toml"\nmax_gpus = 1\n',
        encoding="utf-8",
    )

    cfg = load_config(cwd=sub, ssh_alias="cli-alias")
    assert cfg.ssh_alias == "cli-alias"
    assert cfg.project == "proj-from-toml"
    assert cfg.max_gpus == 1
    assert cfg.poll_seconds == 120


def test_unknown_config_key_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Typo keys in TOML fail loudly instead of being silently ignored."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    bad = tmp_path / "bad.toml"
    bad.write_text('not_a_real_key = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration keys"):
        load_config(cwd=tmp_path, config_file=bad)


@pytest.mark.parametrize(
    ("body", "exc", "pattern"),
    [
        ('max_gpus = "2"\n', TypeError, "positive integer"),
        ("max_gpus = true\n", TypeError, "positive integer"),
        ("poll_seconds = 10\n", ValueError, "at least 60"),
        ('base_root = "relative/{user}"\n', ValueError, "absolute path"),
        ('base_root = "/home/static"\n', ValueError, r"\{user\}"),
        ('project = "../escape"\n', ValueError, "invalid project name"),
    ],
)
def test_invalid_config_values_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    exc: type[Exception],
    pattern: str,
) -> None:
    """Malformed config types and unsafe values fail validation."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    bad = tmp_path / "bad.toml"
    bad.write_text(body, encoding="utf-8")
    with pytest.raises(exc, match=pattern):
        load_config(cwd=tmp_path, config_file=bad)


def test_sanitize_and_validate_project_names() -> None:
    """Sanitizer produces valid project names even from spaces or punctuation."""
    assert validate_project_name("llm-eval_2.0") == "llm-eval_2.0"
    assert sanitize_directory_name("My Cool Project!!!") == "My-Cool-Project"
    assert sanitize_directory_name("...") == "default"


def test_remote_layout_and_resolve_inside() -> None:
    """Two-level layout shares bin/cache and isolates project directories."""
    layout = RemoteLayout(base="/home/alice/singularity-hpc", project="vlm")
    assert layout.bin_dir == "/home/alice/singularity-hpc/bin"
    assert layout.cache_dir == "/home/alice/singularity-hpc/cache"
    assert layout.project_dir == "/home/alice/singularity-hpc/projects/vlm"
    assert layout.logs_dir == "/home/alice/singularity-hpc/projects/vlm/logs"
    assert layout.outputs_dir == "/home/alice/singularity-hpc/projects/vlm/outputs"

    assert resolve_inside(layout.project_dir, "outputs/ckpt.pt") == (
        "/home/alice/singularity-hpc/projects/vlm/outputs/ckpt.pt"
    )
    for bad in ("/etc/passwd", "../other", "outputs/../../etc", "", ".", "a\x00b"):
        with pytest.raises(ValueError, match=r"workspace|NUL"):
            resolve_inside(layout.project_dir, bad)
