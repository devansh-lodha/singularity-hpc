# Copyright 2026 Devansh Lodha. MIT License.
"""Pure policy validators enforced locally before touching Singularity."""

from __future__ import annotations

import re
import shutil
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from singularity_hpc.paths import RemoteLayout, resolve_inside

if TYPE_CHECKING:
    from collections.abc import Sequence

BYTES_PER_GIB = 1024**3

INTERACTIVE_SHELLS = frozenset({"bash", "sh", "zsh", "fish", "csh", "tcsh"})
INTERACTIVE_LONG_FLAGS = frozenset({"--interactive", "--login"})
INTERACTIVE_SHORT_CHARS = frozenset({"i", "l"})
BANNED_CMD_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:[^\s\"'();|&]+/)?(srun|salloc)(?![A-Za-z0-9_.-])"
)
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _skip_env_prefix(command: Sequence[str]) -> list[str]:
    """Strip leading `env` wrapper options and `KEY=VAL` assignments to find the real binary."""
    items = list(command)
    idx = 0
    while idx < len(items):
        token = items[idx]
        name = PurePosixPath(token).name
        if name == "env":
            idx += 1
            while idx < len(items) and items[idx].startswith("-"):
                flag = items[idx]
                idx += 2 if flag in {"-u", "--unset", "-C", "--chdir"} else 1
            continue
        if ENV_ASSIGN_RE.match(token):
            idx += 1
            continue
        break
    return items[idx:]


def _has_interactive_shell_flag(args: Sequence[str]) -> bool:
    """Inspect shell flags strictly before `-c`, `--`, or the script filename."""
    for arg in args:
        if arg in {"--", "-c"} or not arg.startswith("-") or arg == "-":
            return False
        if arg in INTERACTIVE_LONG_FLAGS:
            return True
        if arg.startswith("--"):
            continue
        # Clustered short flags such as `-ic`, `-lc`, `-euo`: stop scanning after `c`.
        chars = arg[1:]
        if any(ch in INTERACTIVE_SHORT_CHARS for ch in chars):
            return True
        if "c" in chars:
            return False
    return False


def check_command_safe(command: Sequence[str]) -> None:
    """Reject empty commands or interactive invocations forbidden by Singularity policy.

    Raises:
        ValueError: If `command` is empty or invokes `srun`, `salloc`, or an interactive shell.
    """
    if not command:
        msg = "submit requires a command after '--'"
        raise ValueError(msg)

    for token in command:
        match = BANNED_CMD_RE.search(token)
        if match is not None:
            banned = match.group(1)
            msg = (
                f"command references {banned!r}, which Singularity forbids "
                "(interactive jobs carry a 1-week account ban)"
            )
            raise ValueError(msg)

    effective = _skip_env_prefix(command)
    if not effective:
        msg = "submit requires an executable command after env prefix"
        raise ValueError(msg)
    head = PurePosixPath(effective[0]).name
    if head in INTERACTIVE_SHELLS and (
        len(effective) == 1 or _has_interactive_shell_flag(effective[1:])
    ):
        msg = f"interactive shell invocation ({head}) is forbidden"
        raise ValueError(msg)


def check_clean_target(layout: RemoteLayout, relative: str) -> tuple[str, bool]:
    """Validate that `relative` is an allowed deletion target inside the active project.

    Returns:
        Tuple `(absolute_remote_path, needs_idle_project)`.
    """
    absolute = resolve_inside(layout.project_dir, relative)
    rel = PurePosixPath(relative)
    parts = rel.parts
    if parts[0] == "temp" and len(parts) > 1:
        return absolute, False
    if parts[0] == "logs" and len(parts) > 1:
        return absolute, True
    if parts[0] == "code" and len(parts) == 2:  # noqa: PLR2004
        return absolute, True
    msg = (
        f"clean only deletes inside temp/, inside logs/, or a single snapshot under code/<ref>, "
        f"not {relative!r} (outputs/ and workspace roots are protected)"
    )
    raise ValueError(msg)


def check_local_disk_space(needed_bytes: int, destination: Path, min_free_gib: float) -> None:
    """Stop a pull before transfer if it would breach the local free-space margin."""
    probe = destination
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free
    margin_bytes = int(min_free_gib * BYTES_PER_GIB)
    if needed_bytes + margin_bytes > free_bytes:
        msg = (
            f"pull needs {needed_bytes / BYTES_PER_GIB:.2f} GiB, but only "
            f"{free_bytes / BYTES_PER_GIB:.2f} GiB is free on {probe} "
            f"(minimum {min_free_gib:.1f} GiB must remain free)"
        )
        raise ValueError(msg)
