# Agent Permission Templates

`singularity-hpc` separates read-only observation from state-changing actions so your coding agent can inspect cluster status autonomously while requiring human approval before pushing files, submitting jobs, cancelling jobs, overwriting local files, or deleting remote paths.

## Read-only vs mutating split

- Safe to auto-allow: `doctor`, `info`, `jobs`, `watch`, `show`, `submit --dry-run`, and `pull` (without `--replace`, since `pull` refuses to overwrite differing local files).
- Always gate with human approval (`ask`): `push`, `submit` (real submission), `stop`, `clean`, `pull --replace`, and any raw `ssh`, `scp`, `sftp`, or `rsync`.

## Claude Code (`.claude/settings.json`)

Copy `assets/claude-settings.json` into your project's `.claude/settings.json` (or merge its `permissions` keys):

```json
{
  "$schema": "https://json.schemastore.org/claude-code-settings.json",
  "permissions": {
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
      "Bash(singularity-hpc show *)",
      "Bash(singularity-hpc pull *)",
      "Bash(singularity-hpc submit --dry-run *)"
    ],
    "ask": [
      "Bash(ssh *)",
      "Bash(scp *)",
      "Bash(sftp *)",
      "Bash(rsync *)",
      "Bash(singularity-hpc push)",
      "Bash(singularity-hpc push *)",
      "Bash(singularity-hpc submit *)",
      "Bash(singularity-hpc stop *)",
      "Bash(singularity-hpc clean *)",
      "Bash(singularity-hpc pull * --replace)",
      "Bash(singularity-hpc pull --replace *)"
    ]
  }
}
```

Note: In Claude Code, `ask` rules take precedence over matching `allow` rules when more specific, so `pull --replace` prompts even when plain `pull` is allowed. Keep `ssh`, `scp`, `sftp`, and `rsync` under `ask` so the agent cannot bypass the guarded CLI.

## Antigravity / Codex / Cursor

Apply the same boundary in your agent client's command approval settings:

- Auto-approve prefix patterns: `singularity-hpc doctor`, `singularity-hpc info`, `singularity-hpc jobs`, `singularity-hpc watch`, `singularity-hpc show`, `singularity-hpc submit --dry-run`.
- Require manual confirmation for: `singularity-hpc push`, `singularity-hpc submit`, `singularity-hpc stop`, `singularity-hpc clean`, `singularity-hpc pull --replace`, and raw `ssh`/`scp`/`rsync`.
