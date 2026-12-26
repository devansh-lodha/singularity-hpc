# Changelog

All notable changes to `singularity-hpc` are documented in this file.

## [Unreleased]

### Added

- `info` prints one line on when GPUs free up: the next running-job releases by time limit (an upper bound, since jobs often end early) and the earliest moment a full QoS share of GPUs is free on one node.

## [0.1.0] - 2026-12-21

### Added

- Zero-dependency Python 3.14 CLI (`singularity-hpc`) with 10 orthogonal basis commands: `doctor`, `info`, `jobs`, `watch`, `show`, `push`, `submit`, `stop`, `pull`, and `clean`.
- Live Slurm 24.05 non-JSON parsers (`scontrol`, `squeue`, `sacct`, `sacctmgr`) and instant Lustre quota parsing (`lfs quota`).
- Local safety guards: interactive command bans (`srun`/`salloc`), QoS `MinTRES` and `MaxTRESPU` enforcement under `fcntl.flock`, workspace path confinement, rate-limited polling, dedicated `ControlPath=none` transfer connections, and SHA-256 verified pulls with backup on `--replace`.
- `agentskills.io`-compliant `SKILL.md`, progressive-disclosure references (`cluster.md`, `workflows.md`, `permissions.md`), and drop-in templates (`ssh-config.txt`, `claude-settings.json`, `singularity.example.toml`).
- Full `pytest` suite including `bash -n` syntax checks and GitHub Actions CI.
