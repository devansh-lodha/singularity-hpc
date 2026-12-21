# Agent Permission Templates

`singularity-hpc` separates read-only observation from state-changing actions so your coding agent can inspect cluster status autonomously while requiring human approval before pushing files, submitting jobs, cancelling jobs, pulling files to your local disk, or deleting remote paths.

## Read-only vs mutating split

- Always deny (`deny`): `srun` and `salloc` (interactive jobs carry a 1-week account ban on Singularity).
- Always gate with human approval (`ask`): `push`, `submit` (including `--dry-run`, because Claude Code evaluates `ask` before `allow`), `stop`, `pull` (writes to local disk), `clean`, and any raw `ssh`, `scp`, `sftp`, or `rsync`.
- Safe to auto-allow (`allow`): `doctor`, `info`, `jobs`, `watch`, and `show`.

Place global flags after the subcommand (for example `singularity-hpc info --project my-proj` rather than `singularity-hpc --project my-proj info`) so prefix-based allow rules match consistently.

## Claude Code (`.claude/settings.json`)

Copy `assets/claude-settings.json` into your project's `.claude/settings.json` (or merge its `permissions` keys):

```json
{
  "$schema": "https://json.schemastore.org/claude-code-settings.json",
  "permissions": {
    "deny": [
      "Bash(srun *)",
      "Bash(salloc *)"
    ],
    "ask": [
      "Bash(ssh)",
      "Bash(ssh *)",
      "Bash(scp *)",
      "Bash(sftp *)",
      "Bash(rsync *)",
      "Bash(singularity-hpc push)",
      "Bash(singularity-hpc push *)",
      "Bash(singularity-hpc submit *)",
      "Bash(singularity-hpc stop *)",
      "Bash(singularity-hpc pull *)",
      "Bash(singularity-hpc clean *)"
    ],
    "allow": [
      "Bash(singularity-hpc doctor)",
      "Bash(singularity-hpc doctor *)",
      "Bash(singularity-hpc info)",
      "Bash(singularity-hpc info *)",
      "Bash(singularity-hpc jobs)",
      "Bash(singularity-hpc jobs *)",
      "Bash(singularity-hpc watch)",
      "Bash(singularity-hpc watch *)",
      "Bash(singularity-hpc show)",
      "Bash(singularity-hpc show *)"
    ]
  }
}
```

Claude Code evaluates permission rules strictly in `deny` -> `ask` -> `allow` order: any matching `deny` blocks execution, and any matching `ask` prompts regardless of `allow` rules. Keeping `pull *` in `ask` prevents unprompted writes to local disk and eliminates flag-order bypasses around `--replace`.

## Antigravity / Codex / Cursor

Apply the same boundary in your agent client's command approval settings:

- Block: `srun`, `salloc`.
- Auto-approve prefix patterns: `singularity-hpc doctor`, `singularity-hpc info`, `singularity-hpc jobs`, `singularity-hpc watch`, `singularity-hpc show`.
- Require manual confirmation for: `singularity-hpc push`, `singularity-hpc submit`, `singularity-hpc stop`, `singularity-hpc pull`, `singularity-hpc clean`, and raw `ssh`/`scp`/`sftp`/`rsync`.
