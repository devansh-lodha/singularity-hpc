---
name: singularity-hpc
description: Safely operate IIT Gandhinagar's Singularity Slurm GPU cluster through the guarded `singularity-hpc` CLI. Use whenever checking Singularity GPUs or quota, pushing code, bootstrapping uv environments, submitting or chaining non-interactive Slurm batch jobs, monitoring active jobs, pulling verified outputs, or cleaning scratch space on Singularity.
license: MIT
compatibility: Requires OpenSSH client (`ssh`), IITGN campus network or VPN access, and `uv` (or Python 3.14+).
metadata:
  author: devansh-lodha
  version: "0.1.0"
  cluster: iitgn-singularity
---

# Singularity HPC

Operate IIT Gandhinagar's Singularity Slurm cluster exclusively through the guarded `singularity-hpc` CLI. Never run raw `ssh`, `scp`, `rsync`, `srun`, or `salloc`, and never run Python, package installs, downloads, or compute on the login node.

Read `references/cluster.md` before your first Singularity session for hardware limits, CUDA compatibility, and storage rules. Read `references/workflows.md` for `uv` environment builds, PyTorch multi-GPU training, job arrays, and dependency chaining. Read `references/permissions.md` to configure allow/ask rules for your agent client.

## Hard rules

- Never run computation, `python`, `uv`, `pip`, downloads, or large archive unpacking on the login node. Singularity enforces a 1-week account ban.
- Never submit or invoke interactive jobs (`srun`, `salloc`, or interactive shells). Singularity enforces a 1-week account ban.
- Never specify node names (`--nodelist`) or node counts (`-N`). Request only `--cpus`, `--gpus`, `--mem`, and `--time`.
- Run read-only commands (`doctor`, `info`, `jobs`, `watch`, `show`) freely.
- Before any mutating command (`push`, `submit`, `stop`, `clean`, or `pull --replace`), explain to the user what will change and why, and wait for approval.
- Treat Singularity storage as scratch: `/home` has a 500 GiB soft quota (alerts at 75% and 85%, deletion within 24 h past 85%), auto-deletes files 21 days after last update, and has no backups. Always `pull` important results locally.

## Standard workflow

1. Verify access once per session:
   ```bash
   singularity-hpc doctor
   singularity-hpc info
   ```
   Check free L40S GPUs, live QoS limits, and Lustre usage before submitting.

2. Push code cleanly (no cluster credentials):
   ```bash
   singularity-hpc push
   ```
   In a git repository, this streams an immutable `git archive` snapshot to `code/<short-sha>/`. Use `--mode sync` for non-git folders.

3. Build environments in a CPU-only Slurm job (never on the login node):
   - Bootstrap checksum-verified `uv` into shared `bin/uv` once, then run `uv sync --locked` in a CPU-only batch job (`--gpus 0 --cpus 4 --mem 16G --time 00:30:00`). See `references/workflows.md` for exact commands.
   - Always prefer `uv` with pinned Python and `uv.lock` over `anaconda3-2024` or system Python 3.6.8.

4. Preview and submit batch jobs:
   ```bash
   singularity-hpc submit --dry-run --name train --cpus 8 --gpus 1 --mem 64G --time 04:00:00 \
     --workdir code/<short-sha> -- .venv/bin/python train.py
   ```
   Verify the generated `#SBATCH` script, size resources from a short pilot run (using `jobs --finished` peak RSS and elapsed time plus margin), then submit without `--dry-run`. Chain compute behind a setup job with `--after <build_job_id>`.

5. Monitor jobs in the background:
   ```bash
   singularity-hpc watch --stop-on-warning
   ```
   Run `watch` as a background task. Never write custom polling loops; `info`, `jobs`, and `show` enforce a minimum polling interval in code.

6. Act on warnings:
   - Running >= 5 min with no log output: inspect with `singularity-hpc show logs/<name>-<id>.out`; cancel and resubmit if hung.
   - Log silent >= 30 min: inspect the tail with `show`; cancel with `stop <id>` only after user approval.
   - Abnormal exit (`OUT_OF_MEMORY`, `TIMEOUT`, non-zero exit): read the log tail with `show`, check `jobs --finished` for peak RSS and elapsed time, fix the cause or resize, and resubmit.
   - Quota >= 75%: pull finished outputs immediately and clean stale `temp/`, `logs/`, or old `code/<sha>` snapshots.

7. Pull verified results and clean scratch:
   ```bash
   singularity-hpc pull outputs/run-01 ./results/run-01
   singularity-hpc clean temp/scratch
   ```
   `pull` checks local free disk space (leaving >= 10 GiB free) and verifies SHA-256 checksums for every file before replacing anything.
