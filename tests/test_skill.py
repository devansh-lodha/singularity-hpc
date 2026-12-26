# Copyright 2026 Devansh Lodha. MIT License.
"""Validation tests for Agent Skill metadata, templates, and repository invariants."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from singularity_hpc import __version__
from singularity_hpc.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_skill_md_frontmatter_and_references() -> None:
    """`SKILL.md` satisfies agentskills.io frontmatter and links only existing references."""
    content = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert content.startswith("---\n")
    frontmatter = content.split("---", 2)[1]
    assert "name: singularity-hpc" in frontmatter
    assert "description:" in frontmatter
    assert "license: MIT" in frontmatter

    for rel in re.findall(r"`(references/[a-zA-Z0-9._-]+)`", content):
        assert (REPO_ROOT / rel).is_file(), f"missing referenced file: {rel}"


def test_version_matches_across_pyproject_package_and_skill() -> None:
    """SemVer stays synchronized across `pyproject.toml`, `__init__.py`, and `SKILL.md`."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert __version__ == version
    skill = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert f'version: "{version}"' in skill


def test_claude_settings_permission_invariants() -> None:
    """`claude-settings.json` denies `srun`/`salloc`, asks on mutations/pull, and allows reads."""
    data = json.loads((REPO_ROOT / "assets" / "claude-settings.json").read_text(encoding="utf-8"))
    perms = data["permissions"]
    deny = set(perms["deny"])
    ask = set(perms["ask"])
    allow = set(perms["allow"])

    assert "Bash(srun *)" in deny
    assert "Bash(salloc *)" in deny

    for required_ask in (
        "Bash(ssh)",
        "Bash(ssh *)",
        "Bash(scp *)",
        "Bash(rsync *)",
        "Bash(singularity-hpc push *)",
        "Bash(singularity-hpc submit *)",
        "Bash(singularity-hpc stop *)",
        "Bash(singularity-hpc pull *)",
        "Bash(singularity-hpc clean *)",
    ):
        assert required_ask in ask

    # No rule in `allow` should be shadowed by a mutating command or allow `pull`/`submit`/`srun`.
    for rule in allow:
        assert not any(bad in rule for bad in ("push", "submit", "stop", "pull", "clean", "srun"))


def test_example_project_toml_loads_as_project_config(tmp_path: Path) -> None:
    """`assets/singularity.example.toml` parses cleanly as a project-local `.singularity.toml`."""
    example = (REPO_ROOT / "assets" / "singularity.example.toml").read_text(encoding="utf-8")
    proj = tmp_path / "sample"
    proj.mkdir()
    (proj / ".singularity.toml").write_text(example, encoding="utf-8")
    cfg = load_config(cwd=proj)
    assert cfg.project == "my-research-project"
