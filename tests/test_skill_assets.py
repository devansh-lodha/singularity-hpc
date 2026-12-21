# Copyright 2026 Devansh Lodha. MIT License.
"""Validation tests for the agentskills.io SKILL.md, references, and asset templates."""

from __future__ import annotations

import json
import re
from pathlib import Path

from singularity_hpc.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_skill_frontmatter_follows_agentskills_spec() -> None:
    """`SKILL.md` satisfies agentskills.io frontmatter rules and links existing files."""
    skill_md = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", skill_md, flags=re.DOTALL)
    assert match is not None, "SKILL.md must begin with YAML frontmatter"
    front = match.group(1)

    name_match = re.search(r"^name:\s*(.+)$", front, flags=re.MULTILINE)
    desc_match = re.search(r"^description:\s*(.+)$", front, flags=re.MULTILINE)
    assert name_match is not None
    assert desc_match is not None

    name = name_match.group(1).strip()
    desc = desc_match.group(1).strip()
    assert name == "singularity-hpc"
    assert re.fullmatch(r"[a-z0-9-]{1,64}", name)
    assert 20 <= len(desc) <= 1024

    for ref in ("references/cluster.md", "references/workflows.md", "references/permissions.md"):
        assert ref in skill_md
        assert (REPO_ROOT / ref).is_file()


def test_assets_are_valid_and_loadable() -> None:
    """Permission JSON, SSH snippet, and example TOML all validate cleanly."""
    perms = json.loads((REPO_ROOT / "assets" / "claude-settings.json").read_text(encoding="utf-8"))
    assert "permissions" in perms
    assert "Bash(singularity-hpc info)" in perms["permissions"]["allow"]
    assert "Bash(singularity-hpc submit *)" in perms["permissions"]["ask"]
    assert "Bash(ssh *)" in perms["permissions"]["ask"]

    ssh_txt = (REPO_ROOT / "assets" / "ssh-config.txt").read_text(encoding="utf-8")
    assert "HostName singularity.iitgn.ac.in" in ssh_txt
    assert "Port 2022" in ssh_txt
    assert "<your-username>" in ssh_txt

    cfg = load_config(config_file=REPO_ROOT / "assets" / "singularity.example.toml")
    assert cfg.project == "my-research-project"
    assert cfg.ssh_alias == "singularity"
