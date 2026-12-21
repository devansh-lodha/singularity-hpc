# Copyright 2026 Devansh Lodha. MIT License.
"""Safety guards enforced locally before touching Singularity.

Guards live in tested Python code rather than prompts alone:
- Interactive Slurm command bans (`srun`, `salloc`, interactive shells carry a 1-week ban).
- Strict deletion confinement (`clean` only targets inside `temp/`, `logs/`, or `code/<ref>`).
- Rate-limited polling on identical read-only queries.
- Local file lock (`fcntl.flock`) serializing limit checks and submissions.
- Local audit log (`actions.jsonl`) storing no usernames or absolute remote paths.
- Local disk-space guard before pulling files.
"""

from __future__ import annotations

import fcntl
import json
import shutil
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from singularity_hpc.paths import (
    RemoteLayout,
    action_log_path,
    resolve_inside,
    submission_lock_path,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

BYTES_PER_GIB = 1024**3

# Commands banned by Singularity policy (interactive jobs carry a 1-week account block).
BANNED_BINARIES = frozenset({"srun", "salloc"})
INTERACTIVE_SHELLS = frozenset({"bash", "sh", "zsh", "fish", "csh", "tcsh"})
INTERACTIVE_FLAGS = frozenset({"-i", "--interactive", "-l", "--login"})

# Read-only actions subject to duplicate-query rate limiting.
RATE_LIMITED_ACTIONS = frozenset({"info", "jobs", "show"})


def check_command_safe(command: Sequence[str]) -> None:
    """Reject empty commands or interactive invocations forbidden by Singularity policy.

    Args:
        command: The argv list passed after `--` to `submit`.

    Raises:
        ValueError: If `command` is empty or invokes `srun`, `salloc`, or an interactive shell.
    """
    if not command:
        msg = "submit requires a command after '--'"
        raise ValueError(msg)
    tokens = [PurePosixPath(part).name for part in command]
    for token in tokens:
        if token in BANNED_BINARIES:
            msg = (
                f"command contains {token!r}, which Singularity forbids "
                "(interactive jobs carry a 1-week account ban)"
            )
            raise ValueError(msg)
    head = tokens[0]
    if head in INTERACTIVE_SHELLS and any(flag in command[1:] for flag in INTERACTIVE_FLAGS):
        msg = f"interactive shell invocation ({head} with interactive flags) is forbidden"
        raise ValueError(msg)
    # Catch `bash -c "srun ..."` or similar nested calls.
    joined = " ".join(command)
    for banned in sorted(BANNED_BINARIES):
        for piece in joined.replace(";", " ").replace("&&", " ").replace("|", " ").split():
            if PurePosixPath(piece).name == banned:
                msg = (
                    f"command references {banned!r}, which Singularity forbids "
                    "(interactive jobs carry a 1-week account ban)"
                )
                raise ValueError(msg)


def check_clean_target(layout: RemoteLayout, relative: str) -> tuple[str, bool]:
    """Validate that `relative` is an allowed deletion target inside the active project.

    Allowed targets:
    - Anything strictly inside `temp/` (e.g. `temp/scratch`).
    - Anything strictly inside `logs/` (e.g. `logs/run-123.out`).
    - One snapshot directory under `code/` (e.g. `code/a1b2c3d4`).

    Disallowed targets:
    - `outputs/`, workspace root, `temp` itself, `logs` itself, `code` itself, or anything outside.

    Args:
        layout: Remote directory layout.
        relative: Path relative to `layout.project_dir`.

    Returns:
        Tuple `(absolute_remote_path, needs_idle_project)`. Deletions in `logs/` or `code/`
        require no active jobs in the project.

    Raises:
        ValueError: If the target is outside allowed cleanup scopes.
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
    """Stop a pull before transfer if it would breach the local free-space margin.

    Args:
        needed_bytes: Total bytes to pull.
        destination: Local target path (parent directory must exist or be creatable).
        min_free_gib: Minimum free GiB to keep on the destination filesystem.

    Raises:
        ValueError: If free space after transfer would drop below `min_free_gib`.
    """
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


@contextmanager
def submission_lock() -> Generator[None]:
    """Acquire an exclusive local lock around limit checks, submissions, and cleanups."""
    lock_path = submission_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def check_poll_limit(
    action: str,
    options: dict[str, object],
    poll_seconds: int,
    now: datetime | None = None,
) -> None:
    """Block repeating an identical read-only query sooner than `poll_seconds`.

    Args:
        action: CLI subcommand name.
        options: Normalized options dict for the action.
        poll_seconds: Required wait window between identical successful looks.
        now: Optional UTC timestamp override for deterministic tests.

    Raises:
        RuntimeError: If an identical look succeeded within `poll_seconds`.
    """
    if action not in RATE_LIMITED_ACTIONS:
        return
    log_path = action_log_path()
    if not log_path.exists():
        return
    current = now or datetime.now(UTC)
    for raw in reversed(log_path.read_text(encoding="utf-8").splitlines()):
        if not raw.strip():
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if (
            entry.get("outcome") != "succeeded"
            or entry.get("action") != action
            or entry.get("options") != options
        ):
            continue
        age = (current - datetime.fromisoformat(entry["time"])).total_seconds()
        if 0 <= age < poll_seconds:
            wait = poll_seconds - age
            msg = (
                f"identical {action!r} ran {age:.0f}s ago (minimum interval {poll_seconds}s); "
                f"use 'singularity-hpc watch' to monitor jobs, or retry in {wait:.0f}s"
            )
            raise RuntimeError(msg)
        return


def record_action(
    action: str,
    options: dict[str, object],
    outcome: str,
    duration_seconds: float,
) -> None:
    """Append one privacy-safe JSONL audit entry to the local action log."""
    log_path = action_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "action": action,
        "options": options,
        "outcome": outcome,
        "seconds": round(duration_seconds, 2),
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
