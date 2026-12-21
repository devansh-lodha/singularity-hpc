# Copyright 2026 Devansh Lodha. MIT License.
"""Pure OpenSSH transport layer for lightweight login-node commands and dedicated transfers."""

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
CONTROL_TIMEOUT_SECONDS = 60
BANNER_MARKER = "==SINGULARITY-HPC-BEGIN=="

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


def strip_banner(raw: str) -> str:
    """Discard any remote `.bashrc` or login MOTD text emitted before `BANNER_MARKER`."""
    marker_line = f"{BANNER_MARKER}\n"
    if marker_line in raw:
        return raw.split(marker_line, 1)[1]
    return raw


def open_session(config: ClusterConfig) -> Session:
    """Query the login node for the authenticated username and build the workspace layout."""
    probe = f"printf '%s\\n' {shlex.quote(BANNER_MARKER)} && id -un"
    cmd = [
        require_binary("ssh"),
        *SSH_BASE_OPTIONS,
        "--",
        config.ssh_alias,
        shlex.join(["bash", "-c", probe]),
    ]
    result = subprocess.run(  # noqa: S603
        cmd,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=CONTROL_TIMEOUT_SECONDS,
    )
    user = strip_banner(result.stdout).strip()
    if not USERNAME_RE.fullmatch(user):
        msg = f"login node returned an unexpected username: {user!r}"
        raise ValueError(msg)
    base = config.base_root.format(user=user)
    return Session(config=config, user=user, layout=RemoteLayout(base=base, project=config.project))


def wrap_login_script(
    layout: RemoteLayout,
    lines: Sequence[str],
    *,
    ensure_dirs: bool,
    emit_marker: bool = False,
) -> str:
    """Build a strict bash script for lightweight login-node commands."""
    header: list[str] = ["set -euo pipefail", "umask 077"]
    if emit_marker:
        header.append(f"printf '%s\\n' {shlex.quote(BANNER_MARKER)}")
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
    """Build the local `ssh` argument list (always separating host alias with `--`)."""
    opts = (*SSH_BASE_OPTIONS, *SSH_TRANSFER_OPTIONS) if transfer else SSH_BASE_OPTIONS
    remote = shlex.join(["bash", "-c", script_text])
    return [require_binary("ssh"), *opts, "--", ssh_alias, remote]


def run_remote(
    session: Session,
    lines: Sequence[str],
    *,
    ensure_dirs: bool = False,
    transfer: bool = False,
    stdin: IO[bytes] | None = None,
) -> None:
    """Execute lightweight commands on the login node with output streamed to console."""
    is_transfer = transfer or stdin is not None
    script_text = wrap_login_script(session.layout, lines, ensure_dirs=ensure_dirs)
    cmd = build_ssh_command(session.config.ssh_alias, script_text, transfer=is_transfer)
    effective_timeout = None if is_transfer else CONTROL_TIMEOUT_SECONDS
    subprocess.run(cmd, check=True, stdin=stdin, timeout=effective_timeout)  # noqa: S603


def capture_remote(
    session: Session,
    lines: Sequence[str],
    *,
    ensure_dirs: bool = False,
    input_text: str | None = None,
    timeout: int = CONTROL_TIMEOUT_SECONDS,
) -> str:
    """Run lightweight login-node commands and return stdout after the banner marker."""
    script_text = wrap_login_script(
        session.layout,
        lines,
        ensure_dirs=ensure_dirs,
        emit_marker=True,
    )
    cmd = build_ssh_command(session.config.ssh_alias, script_text, transfer=False)
    result = subprocess.run(  # noqa: S603
        cmd,
        check=True,
        input=input_text,
        stdout=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return strip_banner(result.stdout)


@contextmanager
def stream_remote_stdout(
    session: Session,
    lines: Sequence[str],
    *,
    ensure_dirs: bool = False,
    input_bytes: bytes | None = None,
) -> Generator[IO[bytes]]:
    """Run a transfer command on its own SSH connection and yield raw stdout bytes."""
    script_text = wrap_login_script(session.layout, lines, ensure_dirs=ensure_dirs)
    cmd = build_ssh_command(session.config.ssh_alias, script_text, transfer=True)
    stdin_mode = subprocess.PIPE if input_bytes is not None else None
    with subprocess.Popen(cmd, stdin=stdin_mode, stdout=subprocess.PIPE) as proc:  # noqa: S603
        if proc.stdout is None:
            msg = "ssh transfer process opened without stdout pipe"
            raise RuntimeError(msg)
        if input_bytes is not None and proc.stdin is not None:
            proc.stdin.write(input_bytes)
            proc.stdin.close()
        yield proc.stdout
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
