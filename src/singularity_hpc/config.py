# Copyright 2026 Devansh Lodha. MIT License.
"""Configuration loading and validation for singularity-hpc.

Precedence (highest to lowest):
1. Explicit CLI flags (--project, --ssh-alias, --config).
2. Project-local `.singularity.toml` found by walking up from the current directory.
3. User-global `~/.config/singularity-hpc/config.toml`.
4. Built-in defaults tuned for IIT Gandhinagar's Singularity cluster.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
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
DEFAULT_UV_VERSION = "0.14.0"
DEFAULT_UV_URL = (
    "https://github.com/astral-sh/uv/releases/download/"
    f"{DEFAULT_UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
)
DEFAULT_UV_SHA256 = "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9"

PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CONFIG_FILENAME = ".singularity.toml"

ALLOWED_KEYS = frozenset(
    {
        "ssh_alias",
        "host",
        "port",
        "host_key_sha256",
        "partition",
        "gpu_type",
        "base_root",
        "project",
        "poll_seconds",
        "quota_gib",
        "min_local_free_gib",
        "max_gpus",
        "max_cpus",
        "max_jobs",
        "max_hours",
        "uv_version",
        "uv_url",
        "uv_sha256",
    }
)


@dataclass(frozen=True)
class ClusterConfig:
    """Validated settings for interacting with Singularity.

    Attributes:
        ssh_alias: Host alias defined in `~/.ssh/config`.
        host: Cluster hostname for `doctor` checks.
        port: SSH port on Singularity.
        host_key_sha256: Expected ED25519 SSH host key fingerprint.
        partition: Default Slurm partition name.
        gpu_type: Slurm GRES GPU type requested via `--gres=gpu:<type>:<n>`.
        base_root: Template path for the shared workspace root; must contain `{user}`.
        project: Active project workspace name under `<base_root>/projects/<project>`.
        poll_seconds: Minimum interval between repeated read-only status checks.
        quota_gib: Soft storage policy cap in GiB used for warnings.
        min_local_free_gib: Minimum local disk space left free by `pull`.
        max_gpus: Optional local ceiling on concurrent user GPUs (tighter than QoS).
        max_cpus: Optional local ceiling on concurrent user CPUs (tighter than QoS).
        max_jobs: Optional local ceiling on concurrent user jobs.
        max_hours: Optional local ceiling on single-job walltime in hours.
        uv_version: Pinned `uv` release version for bootstrap recipes.
        uv_url: Official release tarball URL for `uv` on Linux x86_64.
        uv_sha256: Expected SHA-256 checksum for `uv_url`.
    """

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
    uv_version: str = DEFAULT_UV_VERSION
    uv_url: str = DEFAULT_UV_URL
    uv_sha256: str = DEFAULT_UV_SHA256


def validate_project_name(name: str) -> str:
    """Validate and return a safe remote project workspace name.

    Args:
        name: Candidate project name.

    Returns:
        The validated project name.

    Raises:
        ValueError: If the name is empty or contains unsafe path characters.
    """
    if not PROJECT_NAME_RE.fullmatch(name):
        msg = (
            f"invalid project name {name!r}: must start with a letter or digit and contain "
            "only letters, digits, '.', '_', or '-' (max 64 chars)"
        )
        raise ValueError(msg)
    return name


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


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    unknown = sorted(set(data) - ALLOWED_KEYS)
    if unknown:
        msg = f"{path}: unknown configuration keys: {', '.join(unknown)}"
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


def _validate_merged(values: dict[str, Any]) -> ClusterConfig:
    cfg = ClusterConfig()
    updates: dict[str, Any] = {}
    str_keys = (
        "ssh_alias",
        "host",
        "host_key_sha256",
        "partition",
        "gpu_type",
        "base_root",
        "project",
        "uv_version",
        "uv_url",
        "uv_sha256",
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

    merged = replace(cfg, **updates)
    validate_project_name(merged.project)
    if not merged.base_root.startswith("/") or "{user}" not in merged.base_root:
        msg = "config 'base_root' must be an absolute path containing '{user}'"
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
    """Load, merge, and validate configuration from global, project, and CLI sources.

    Args:
        cwd: Working directory for project auto-detection and `.singularity.toml` lookup.
        config_file: Optional explicit TOML config file path.
        project: Optional CLI override for the active project name.
        ssh_alias: Optional CLI override for the SSH config host alias.

    Returns:
        Validated `ClusterConfig`.

    Raises:
        FileNotFoundError: If an explicit `config_file` does not exist.
        TypeError: If any config value has the wrong type.
        ValueError: If unknown keys or invalid constraints appear.
    """
    merged: dict[str, Any] = {"project": detect_default_project(cwd)}

    global_cfg = global_config_path()
    if global_cfg.is_file():
        merged.update(_read_toml(global_cfg))

    if config_file is not None:
        if not config_file.is_file():
            msg = f"config file not found: {config_file}"
            raise FileNotFoundError(msg)
        merged.update(_read_toml(config_file))
    elif (project_cfg := find_project_config(cwd)) is not None:
        merged.update(_read_toml(project_cfg))

    if project is not None:
        merged["project"] = project
    if ssh_alias is not None:
        merged["ssh_alias"] = ssh_alias

    return _validate_merged(merged)
