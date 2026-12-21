# Copyright 2026 Devansh Lodha. MIT License.
"""Unit tests for `singularity_hpc.config`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from singularity_hpc.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_SSH_ALIAS,
    load_config,
    sanitize_directory_name,
    validate_base_root,
    validate_identifier,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_load_config_defaults_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI flags override project `.singularity.toml`, which overrides global config."""
    global_cfg = tmp_path / "xdg_config" / "singularity-hpc" / "config.toml"
    global_cfg.parent.mkdir(parents=True)
    global_cfg.write_text('ssh_alias = "custom-sing"\npoll_seconds = 120\n', encoding="utf-8")

    proj_dir = tmp_path / "my-proj"
    proj_dir.mkdir()
    (proj_dir / ".singularity.toml").write_text(
        'project = "from-toml"\npoll_seconds = 240\nmax_gpus = 1\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(proj_dir)

    cfg = load_config(cwd=proj_dir)
    assert cfg.ssh_alias == "custom-sing"
    assert cfg.project == "from-toml"
    assert cfg.poll_seconds == 240
    assert cfg.max_gpus == 1

    overridden = load_config(cwd=proj_dir, project="cli-proj", ssh_alias="cli-alias")
    assert overridden.project == "cli-proj"
    assert overridden.ssh_alias == "cli-alias"


@pytest.mark.parametrize(
    "line",
    [
        'ssh_alias = "evil-host"',
        'host = "attacker.example.com"',
        "port = 2222",
        'host_key_sha256 = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"',
        'base_root = "/tmp/{user}/evil"',
        'partition = "other"',
        'gpu_type = "H100"',
    ],
)
def test_project_local_toml_cannot_override_trust_anchors(tmp_path: Path, line: str) -> None:
    """Untrusted `.singularity.toml` in a cloned repo must never override trust anchors."""
    proj_dir = tmp_path / "untrusted"
    proj_dir.mkdir()
    (proj_dir / ".singularity.toml").write_text(f"{line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot override trust-anchor keys"):
        load_config(cwd=proj_dir)


def test_explicit_config_file_allows_trust_anchors(tmp_path: Path) -> None:
    """Explicit `--config` files are user-trusted and may set cluster trust keys."""
    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text(
        'ssh_alias = "alt"\nhost = "hpc.example.edu"\nport = 2200\n',
        encoding="utf-8",
    )
    cfg = load_config(cwd=tmp_path, config_file=cfg_file)
    assert cfg.ssh_alias == "alt"
    assert cfg.host == "hpc.example.edu"
    assert cfg.port == 2200


@pytest.mark.parametrize("bad", ["-oProxyCommand=id", "bad alias", "foo/bar", "", ".hidden"])
def test_validate_identifier_rejects_flags_and_injection(bad: str) -> None:
    """SSH aliases, project names, partitions, and GPU types reject flag-like/unsafe values."""
    with pytest.raises(ValueError, match="invalid"):
        validate_identifier("ssh_alias", bad)


@pytest.mark.parametrize(
    "bad_root",
    [
        "relative/{user}/dir",
        "/home/static-no-placeholder",
        "/home/{user}/{user}",
        "/home/{user}/../escape",
        "/home/{user}/{other}",
        "/home/{user}/bad;cmd",
    ],
)
def test_validate_base_root_rejects_unsafe_patterns(bad_root: str) -> None:
    """`base_root` must be a safe absolute POSIX path with exactly one `{user}` placeholder."""
    with pytest.raises(ValueError, match="base_root"):
        validate_base_root(bad_root)


def test_removed_and_unknown_config_keys_rejected(tmp_path: Path) -> None:
    """Unknown or removed keys (such as dead `uv_version`) fail fast."""
    cfg_file = tmp_path / "bad.toml"
    cfg_file.write_text('uv_version = "0.14.0"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration keys"):
        load_config(cwd=tmp_path, config_file=cfg_file)


def test_validation_rejects_bad_types_and_ranges(tmp_path: Path) -> None:
    """Poll floor, port bounds, boolean-as-int, and host-key format are enforced."""
    cfg_file = tmp_path / "poll.toml"
    cfg_file.write_text("poll_seconds = 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 60"):
        load_config(cwd=tmp_path, config_file=cfg_file)

    cfg_file.write_text("port = true\n", encoding="utf-8")
    with pytest.raises(TypeError, match="positive integer"):
        load_config(cwd=tmp_path, config_file=cfg_file)

    cfg_file.write_text('host_key_sha256 = "not-a-hash"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid host_key_sha256"):
        load_config(cwd=tmp_path, config_file=cfg_file)


def test_sanitize_directory_name_and_missing_config(tmp_path: Path) -> None:
    """Folder names sanitize cleanly and missing explicit `--config` raises FileNotFoundError."""
    assert sanitize_directory_name("My Research (2027)!") == "My-Research-2027"
    assert sanitize_directory_name("___") == "default"

    cfg = load_config(cwd=tmp_path)
    assert (cfg.ssh_alias, cfg.host, cfg.port) == (DEFAULT_SSH_ALIAS, DEFAULT_HOST, DEFAULT_PORT)

    with pytest.raises(FileNotFoundError):
        load_config(cwd=tmp_path, config_file=tmp_path / "nope.toml")
