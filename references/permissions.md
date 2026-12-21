# Agent Permission Rules

`singularity-hpc` separates read-only observation from state-changing and local-write actions so an AI coding agent can inspect cluster status autonomously while requiring human approval for mutations.

## Recommended boundary

- Always deny (`deny`): `srun` and `salloc` (interactive jobs carry a 1-week account ban on Singularity).
- Always require approval (`ask`): `push`, `submit`, `stop`, `pull` (writes to local disk), `clean`, and any raw `ssh`, `scp`, `sftp`, or `rsync`.
- Safe to auto-allow (`allow`): `doctor`, `info`, `jobs`, `watch`, and `show`.

Place global flags after the subcommand (for example `singularity-hpc info --project my-proj`) so prefix-based allow rules match cleanly.

## Drop-in JSON template

A ready-to-merge `permissions` JSON template (evaluated in `deny` -> `ask` -> `allow` order) is provided in [assets/claude-settings.json](../assets/claude-settings.json). Apply the same allow/ask/deny boundary in whichever agent client you use.
