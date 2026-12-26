# Changelog

All notable changes to `singularity-hpc` are documented in this file.

## [Unreleased]

### Added

- `info` now reports when running GPU jobs reach their time limits (with owner usernames and earliest time a full per-job GPU share frees on one allocatable node) plus a pending queue summary, batched inside the existing single SSH round-trip.
- `info --queue` lists per-job running GPU holders and waiting queue entries for the partition.

## [0.1.0] - 2026-12-21

### Added

- Zero-dependency Python 3.14 CLI (`singularity-hpc`) with 10 orthogonal basis commands: `doctor`, `info`, `jobs`, `watch`, `show`, `push`, `submit`, `stop`, `pull`, and `clean`.
- Live Slurm 24.05 non-JSON parsers (`scontrol`, `squeue`, `sacct`, `sacctmgr`) and instant Lustre quota parsing (`lfs quota`).
- Local safety guards: interactive command bans (`srun`/`salloc`), QoS `MinTRES` and `MaxTRESPU` enforcement under `fcntl.flock`, workspace path confinement, rate-limited polling, dedicated `ControlPath=none` transfer connections, and SHA-256 verified pulls with backup on `--replace`.
- `agentskills.io`-compliant `SKILL.md`, progressive-disclosure references (`cluster.md`, `workflows.md`, `permissions.md`), and drop-in templates (`ssh-config.txt`, `claude-settings.json`, `singularity.example.toml`).
- Full `pytest` suite including `bash -n` syntax checks and GitHub Actions CI.
