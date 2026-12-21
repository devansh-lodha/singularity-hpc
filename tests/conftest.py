# Copyright 2026 Devansh Lodha. MIT License.
"""Shared pytest fixtures for the `singularity_hpc` test suite."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every test completely isolated from the developer's `~/.config` and `~/.local/state`."""
    monkeypatch.setenv("SINGULARITY_HPC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    return tmp_path
