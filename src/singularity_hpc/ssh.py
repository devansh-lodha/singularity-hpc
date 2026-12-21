# Copyright 2026 Devansh Lodha. MIT License.
"""Non-interactive SSH transport and clean remote environment builders.

All cluster actions run locally and invoke fixed, quoted bash scripts on Singularity's login
node over system `ssh`. Data transfers use a dedicated connection (`ControlPath=none`) so large
uploads or downloads never stall lightweight queue checks.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from typing import IO, TYPE_CHECKING

from singularity_hpc.paths import RemoteLayout

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from singularity_hpc.config import ClusterConfig

SSH_EXIT_ERROR = 255

SSH_BASE_OPTIONS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=4",
)
SSH_TRANSFER_OPTIONS: tuple[str, ...] = ("-o", "ControlPath=none")

USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Profile variables cleared before running managed jobs unless `--keep-env` is requested.
CLEARED_ENV_VARS: tuple[str, ...] = (
    "CONDA_DEFAULT_ENV",
    "CONDA_EXE",
    "CONDA_PREFIX",
    "CONDA_PROMPT_MODIFIER",
    "CONDA_PYTHON_EXE",
    "CONDA_SHLVL",
    "LD_LIBRARY_PATH",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
)

# Thread-pool variables capped to requested Slurm CPUs so libraries do not spawn 128 threads.
THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
)


@dataclass(frozen=True)
class Session:
    """Resolved SSH session to Singularity for one user and project."""

    config: ClusterConfig
    user: str
    layout: RemoteLayout


def require_binary(name: str) -> str:
    """Return the absolute path to a required local binary, or raise `FileNotFoundError`."""
    found = shutil.which(name)
    if found is None:
        msg = f"required local command {name!r} is not installed or not on PATH"
        raise FileNotFoundError(msg)
    return found


def open_session(config: ClusterConfig) -> Session:
    """Query the login node for the authenticated username and build the workspace layout.

    Args:
        config: Validated cluster configuration.

    Returns:
        An active `Session`.

    Raises:
        ValueError: If the login node does not return a single clean username.
        subprocess.CalledProcessError: If SSH cannot connect.
    """
    cmd = [require_binary("ssh"), *SSH_BASE_OPTIONS, config.ssh_alias, "id -un"]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)  # noqa: S603
    user = result.stdout.strip()
    if not USERNAME_RE.fullmatch(user):
        msg = f"login node returned an unexpected username: {user!r}"
        raise ValueError(msg)
    base = config.base_root.format(user=user)
    return Session(config=config, user=user, layout=RemoteLayout(base=base, project=config.project))


def workspace_env(layout: RemoteLayout) -> dict[str, str]:
    """Return environment variables pinning all tool caches inside the shared cluster root."""
    cache = layout.cache_dir
    return {
        "SINGULARITY_HPC_BASE": layout.base,
        "SINGULARITY_HPC_PROJECT": layout.project,
        "SINGULARITY_HPC_ROOT": layout.project_dir,
        "SINGULARITY_HPC_OUTPUTS": layout.outputs_dir,
        "TMPDIR": layout.temp_dir,
        "UV_CACHE_DIR": f"{cache}/uv",
        "UV_PYTHON_INSTALL_DIR": f"{cache}/python",
        "UV_PYTHON_BIN_DIR": f"{cache}/python/bin",
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_TOOL_DIR": f"{cache}/uv-tools",
        "UV_TOOL_BIN_DIR": f"{cache}/uv-tools/bin",
        "PIP_CACHE_DIR": f"{cache}/pip",
        "HF_HOME": f"{cache}/huggingface",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TORCH_HOME": f"{cache}/torch",
        "CUDA_CACHE_PATH": f"{cache}/nv",
        "TRITON_CACHE_DIR": f"{cache}/triton",
        "MPLCONFIGDIR": f"{cache}/matplotlib",
        "XDG_CACHE_HOME": f"{cache}/xdg/cache",
        "XDG_CONFIG_HOME": f"{cache}/xdg/config",
        "XDG_DATA_HOME": f"{cache}/xdg/data",
        "XDG_STATE_HOME": f"{cache}/xdg/state",
    }


def wrap_login_script(layout: RemoteLayout, lines: Sequence[str], *, ensure_dirs: bool) -> str:
    """Build a strict bash script for lightweight login-node commands.

    Args:
        layout: Remote directory layout.
        lines: Pre-quoted shell lines to execute.
        ensure_dirs: Whether to create managed project folders before `cd`.

    Returns:
        A complete bash script string.
    """
    header: list[str] = [
        "set -euo pipefail",
        "umask 077",
    ]
    if ensure_dirs:
        header.append(
            shlex.join(
                [
                    "mkdir",
                    "-p",
                    layout.bin_dir,
                    layout.cache_dir,
                    layout.code_dir,
                    layout.logs_dir,
                    layout.temp_dir,
                    layout.outputs_dir,
                ]
            )
        )
        header.append(shlex.join(["cd", layout.project_dir]))
    return "\n".join([*header, *lines])


def build_ssh_command(
    ssh_alias: str,
    script_text: str,
    *,
    transfer: bool = False,
) -> list[str]:
    """Build the local `ssh` argument list that runs `script_text` via `bash -c`."""
    opts = (*SSH_BASE_OPTIONS, *SSH_TRANSFER_OPTIONS) if transfer else SSH_BASE_OPTIONS
    remote = shlex.join(["bash", "-c", script_text])
    return [require_binary("ssh"), *opts, ssh_alias, remote]


def run_remote(
    session: Session,
    lines: Sequence[str],
    *,
    ensure_dirs: bool = False,
    transfer: bool = False,
    stdin: IO[bytes] | None = None,
) -> None:
    """Execute lightweight commands on the login node with output streamed to console."""
    script_text = wrap_login_script(session.layout, lines, ensure_dirs=ensure_dirs)
    cmd = build_ssh_command(
        session.config.ssh_alias,
        script_text,
        transfer=transfer or stdin is not None,
    )
    subprocess.run(cmd, check=True, stdin=stdin)  # noqa: S603


def capture_remote(
    session: Session,
    lines: Sequence[str],
    *,
    ensure_dirs: bool = False,
    input_text: str | None = None,
) -> str:
    """Execute lightweight commands on the login node and return stdout as text."""
    script_text = wrap_login_script(session.layout, lines, ensure_dirs=ensure_dirs)
    cmd = build_ssh_command(session.config.ssh_alias, script_text, transfer=False)
    result = subprocess.run(  # noqa: S603
        cmd,
        check=True,
        input=input_text,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout


@contextmanager
def stream_remote_stdout(
    session: Session,
    lines: Sequence[str],
    *,
    ensure_dirs: bool = False,
) -> Generator[IO[bytes]]:
    """Run a transfer command on its own SSH connection and yield raw stdout bytes."""
    script_text = wrap_login_script(session.layout, lines, ensure_dirs=ensure_dirs)
    cmd = build_ssh_command(session.config.ssh_alias, script_text, transfer=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:  # noqa: S603
        if proc.stdout is None:
            msg = "ssh transfer process opened without stdout pipe"
            raise RuntimeError(msg)
        yield proc.stdout
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
