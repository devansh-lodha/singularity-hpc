# Copyright 2026 Devansh Lodha. MIT License.
"""Local stateful coordination: file locking, rate-limited polling, and private audit logs."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from singularity_hpc.paths import action_log_path, submission_lock_path

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

RATE_LIMITED_ACTIONS = frozenset({"info", "jobs", "show"})


@contextmanager
def submission_lock() -> Generator[None]:
    """Acquire an exclusive local lock around limit checks, submissions, and cleanups."""
    lock_path = submission_lock_path()
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def sanitize_audit_options(
    raw: Mapping[str, object], *, resolved_project: str
) -> dict[str, object]:
    """Redact secrets (`--env` values), raw command strings, and absolute local paths."""
    clean: dict[str, object] = {}
    for key, value in sorted(raw.items()):
        if key in {"action", "config"}:
            continue
        if key == "project":
            clean[key] = resolved_project
        elif key == "env":
            items = value if isinstance(value, list) else []
            clean[key] = [str(item).split("=", 1)[0] for item in items]
        elif key == "cmd":
            items = value if isinstance(value, list) else []
            clean["cmd_len"] = len(items)
        elif key in {"source", "local_dest"} and value is not None:
            clean[key] = Path(str(value)).name
        elif isinstance(value, Path):
            clean[key] = value.name
        else:
            clean[key] = value
    return clean


def check_poll_limit(
    action: str,
    options: Mapping[str, object],
    poll_seconds: int,
    now: datetime | None = None,
) -> None:
    """Block repeating an identical read-only query sooner than `poll_seconds`."""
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
    options: Mapping[str, object],
    outcome: str,
    duration_seconds: float,
) -> None:
    """Append one privacy-safe JSONL audit entry to `actions.jsonl` with mode `0o600`."""
    log_path = action_log_path()
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "action": action,
        "options": options,
        "outcome": outcome,
        "seconds": round(duration_seconds, 2),
    }
    fd = os.open(log_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
