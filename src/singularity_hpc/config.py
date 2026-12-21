# Copyright 2026 Devansh Lodha. MIT License.
"""Configuration loading, trust-anchor separation, and strict validation.

Precedence (highest to lowest):
1. Explicit CLI flags (`--project`, `--ssh-alias`, `--config`).
2. Project-local `.singularity.toml` (restricted to workspace & ceiling keys only; never
   allowed to override SSH trust anchors like `host`, `port`, `host_key_sha256`, or `base_root`).
3. User-global `~/.config/singularity-hpc/config.toml`.
4. Built-in defaults for IIT Gandhinagar's Singularity cluster.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_SSH_ALIAS = "singularity"
DEFAULT_HOST = "singularity.iitgn.ac.in"
DEFAULT_PORT = 2022
DEFAULT_HOST_KEY_SHA256 = "SHA256:FgSL45urHOPep4A6zjyEZWFjc70G35PZ6ezNf+KzROw"
DEFAULT_PARTITION = "gpu"
DEFAULT_GPU_TYPE = "L40S"
DEFAULT_BASE_ROOT = "/home/{user}/singularity-hpc"
DEFAULT_POLL_SECONDS = 180
MIN_POLL_SECONDS = 60
DEFAULT_QUOTA_GIB = 500.0
DEFAULT_MIN_LOCAL_FREE_GIB = 10.0
DEFAULT_NODE_MAX_MEM_MIB = 515146

CONFIG_FILENAME = ".singularity.toml"

IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,253}$")
HOST_KEY_RE = re.compile(r"^SHA256:[A-Za-z0-9+/=]{43,44}$")
SAFE_ROOT_RE = re.compile(r"^/[A-Za-z0-9._/{}-]+$")

# Keys allowed in untrusted project-local `.singularity.toml` files.
PROJECT_CONFIG_KEYS = frozenset(
    {
        "project",
        "poll_seconds",
        "max_gpus",
        "max_cpus",
        "max_jobs",
        "max_hours",
    }
)

# Trust anchors and cluster-wide defaults allowed only in user-global or explicit `--config` files.
TRUST_CONFIG_KEYS = frozenset(
    {
        "ssh_alias",
        "host",
        "port",
        "host_key_sha256",
        "partition",
        "gpu_type",
        "base_root",
        "quota_gib",
        "min_local_free_gib",
    }
)

ALL_CONFIG_KEYS = PROJECT_CONFIG_KEYS | TRUST_CONFIG_KEYS


@dataclass(frozen=True)
class ClusterConfig:
    """Validated settings for interacting with Singularity."""

    ssh_alias: str = DEFAULT_SSH_ALIAS
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    host_key_sha256: str = DEFAULT_HOST_KEY_SHA256
    partition: str = DEFAULT_PARTITION
    gpu_type: str = DEFAULT_GPU_TYPE
    base_root: str = DEFAULT_BASE_ROOT
    project: str = "default"
    poll_seconds: int = DEFAULT_POLL_SECONDS
    quota_gib: float = DEFAULT_QUOTA_GIB
    min_local_free_gib: float = DEFAULT_MIN_LOCAL_FREE_GIB
    max_gpus: int | None = None
    max_cpus: int | None = None
    max_jobs: int | None = None
    max_hours: float | None = None


def validate_identifier(label: str, value: str) -> str:
    """Ensure `value` is a safe single-token identifier (no flags, spaces, or control chars)."""
    if not IDENTIFIER_RE.fullmatch(value):
        msg = (
            f"invalid {label} {value!r}: must start with a letter or digit and contain "
            "only letters, digits, '.', '_', or '-' (max 64 chars)"
        )
        raise ValueError(msg)
    return value


def validate_project_name(name: str) -> str:
    """Validate and return a safe remote project workspace name."""
    return validate_identifier("project name", name)


def validate_base_root(value: str) -> str:
    """Validate `base_root` has a single `{user}` placeholder, no traversal, and safe chars."""
    if not SAFE_ROOT_RE.fullmatch(value) or value.count("{user}") != 1:
        msg = "config 'base_root' must be an absolute safe POSIX path with one '{user}' placeholder"
        raise ValueError(msg)
    # Reject unknown format braces like `{other}` or `{{user}}`.
    stripped = value.replace("{user}", "user")
    if "{" in stripped or "}" in stripped:
        msg = "config 'base_root' may only use the '{user}' placeholder"
        raise ValueError(msg)
    parts = PurePosixPath(stripped).parts
    if ".." in parts:
        msg = "config 'base_root' must not contain '..'"
        raise ValueError(msg)
    return value


def sanitize_directory_name(raw: str) -> str:
    """Turn an arbitrary local folder name into a valid project name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("._-")
    if not cleaned:
        return "default"
    return cleaned[:64]


def detect_default_project(cwd: Path | None = None) -> str:
    """Infer a project name from the enclosing git repo root or current directory."""
    start = (cwd or Path.cwd()).resolve()
    git_bin = shutil.which("git")
    if git_bin is None:
        return sanitize_directory_name(start.name)
    result = subprocess.run(  # noqa: S603
        [git_bin, "rev-parse", "--show-toplevel"],
        cwd=start,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        return sanitize_directory_name(Path(result.stdout.strip()).name)
    return sanitize_directory_name(start.name)


def global_config_path() -> Path:
    """Return `~/.config/singularity-hpc/config.toml` (honoring `XDG_CONFIG_HOME`)."""
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base is not None and base else Path.home() / ".config"
    return root / "singularity-hpc" / "config.toml"


def find_project_config(cwd: Path | None = None) -> Path | None:
    """Walk up from `cwd` looking for `.singularity.toml`."""
    current = (cwd or Path.cwd()).resolve()
    for folder in (current, *current.parents):
        candidate = folder / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _read_toml(path: Path, *, allow_trust_keys: bool) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    unknown = sorted(set(data) - ALL_CONFIG_KEYS)
    if unknown:
        msg = f"{path}: unknown configuration keys: {', '.join(unknown)}"
        raise ValueError(msg)
    if not allow_trust_keys:
        forbidden = sorted(set(data) & TRUST_CONFIG_KEYS)
        if forbidden:
            msg = (
                f"{path}: project-local {CONFIG_FILENAME} cannot override trust-anchor keys "
                f"({', '.join(forbidden)}); set them in {global_config_path()} or via --config"
            )
            raise ValueError(msg)
    return data


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"config {name!r} must be a positive integer, got {value!r}"
        raise TypeError(msg)
    return value


def _check_positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        msg = f"config {name!r} must be a positive number, got {value!r}"
        raise TypeError(msg)
    return float(value)


def _check_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = f"config {name!r} must be a non-empty string, got {value!r}"
        raise TypeError(msg)
    return value.strip()


def _coerce_config_values(values: dict[str, Any]) -> ClusterConfig:
    updates: dict[str, Any] = {}
    str_keys = (
        "ssh_alias",
        "host",
        "host_key_sha256",
        "partition",
        "gpu_type",
        "base_root",
        "project",
    )
    for key in str_keys:
        if key in values:
            updates[key] = _check_nonempty_str(key, values[key])
    for key in ("port", "poll_seconds", "max_gpus", "max_cpus", "max_jobs"):
        if key in values:
            updates[key] = _check_positive_int(key, values[key])
    for key in ("quota_gib", "min_local_free_gib", "max_hours"):
        if key in values:
            updates[key] = _check_positive_number(key, values[key])
    return replace(ClusterConfig(), **updates)


def _validate_merged(values: dict[str, Any]) -> ClusterConfig:
    merged = _coerce_config_values(values)
    validate_identifier("project name", merged.project)
    validate_identifier("ssh_alias", merged.ssh_alias)
    validate_identifier("partition", merged.partition)
    validate_identifier("gpu_type", merged.gpu_type)
    validate_base_root(merged.base_root)
    if not HOSTNAME_RE.fullmatch(merged.host):
        msg = f"invalid host {merged.host!r}"
        raise ValueError(msg)
    if not HOST_KEY_RE.fullmatch(merged.host_key_sha256):
        msg = f"invalid host_key_sha256 {merged.host_key_sha256!r}: expected SHA256:<base64>"
        raise ValueError(msg)
    if merged.port > 65535:  # noqa: PLR2004
        msg = f"invalid port {merged.port}: must be between 1 and 65535"
        raise ValueError(msg)
    if merged.poll_seconds < MIN_POLL_SECONDS:
        msg = (
            f"config 'poll_seconds' must be at least {MIN_POLL_SECONDS}, got {merged.poll_seconds}"
        )
        raise ValueError(msg)
    return merged


def load_config(
    *,
    cwd: Path | None = None,
    config_file: Path | None = None,
    project: str | None = None,
    ssh_alias: str | None = None,
) -> ClusterConfig:
    """Load, merge, and validate configuration from global, project, and CLI sources."""
    merged: dict[str, Any] = {"project": detect_default_project(cwd)}

    global_cfg = global_config_path()
    if global_cfg.is_file():
        merged.update(_read_toml(global_cfg, allow_trust_keys=True))

    if config_file is not None:
        if not config_file.is_file():
            msg = f"config file not found: {config_file}"
            raise FileNotFoundError(msg)
        merged.update(_read_toml(config_file, allow_trust_keys=True))
    elif (project_cfg := find_project_config(cwd)) is not None:
        merged.update(_read_toml(project_cfg, allow_trust_keys=False))

    if project is not None:
        merged["project"] = project
    if ssh_alias is not None:
        merged["ssh_alias"] = ssh_alias

    return _validate_merged(merged)
