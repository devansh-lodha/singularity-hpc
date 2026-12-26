---
name: singularity-hpc
description: Safely operate IIT Gandhinagar's Singularity Slurm GPU cluster through the guarded `singularity-hpc` CLI. Use whenever checking Singularity GPUs or quota, pushing code, staging offline assets or uv environments, submitting or chaining non-interactive Slurm batch jobs, monitoring active jobs, pulling verified outputs, or cleaning scratch space on Singularity.
license: MIT
compatibility: Requires OpenSSH client (`ssh`), IIT Gandhinagar campus network or ISTF VPN access, and `uv` (or Python 3.14+).
metadata:
  author: devansh-lodha
  version: "0.1.0"
  cluster: iit-gandhinagar-singularity
---

# Singularity HPC

Operate IIT Gandhinagar's Singularity Slurm cluster exclusively through the guarded `singularity-hpc` CLI. Never run raw `ssh`, `scp`, `rsync`, `srun`, or `salloc`, and never run Python, package installs, downloads, or compute on the login node.

Read `references/cluster.md` before your first Singularity session for access (including ISTF VPN), hardware limits, air-gapped compute-node networking, Slurm QoS `MinTRES` / `DenyOnLimit`, CUDA compatibility, and storage rules. Read `references/workflows.md` for offline `uv` and Python staging, PyTorch multi-GPU training, job arrays, and dependency chaining. Read `references/permissions.md` to configure deny/ask/allow rules for your agent client.

## Hard rules

- Never run computation, `python`, `uv`, `pip`, downloads, or heavy archive unpacking on the login node. Singularity enforces a 1-week account ban.
- Never submit or invoke interactive jobs (`srun`, `salloc`, or interactive shells). Singularity enforces a 1-week account ban.
- Never specify node names (`--nodelist`) or node counts (`-N`). Request only `--cpus`, `--gpus`, `--mem`, and `--time`.
- Respect live QoS minimums and flags: standard QoS `32c2g5dw` requires at least 1 GPU per job (`MinTRES = gres/gpu=1`) and rejects over-limit submissions immediately (`DenyOnLimit`). Always pass `--gpus 1` (or `2`), and pass `--wait` when queueing behind your own active jobs.
- Assume compute nodes have no outbound internet (`node1` and `node2` time out on external HTTPS). Stage code, standalone Python, wheels, and model weights from your local machine via `push` and pass `--offline` to `submit`.
- Run read-only commands (`doctor`, `info`, `jobs`, `watch`, `show`) freely. Pass `--project` after the subcommand (for example `singularity-hpc info --project foo`) so permission rules match cleanly.
- Before any mutating or local-write command (`push`, `submit`, `stop`, `pull`, `clean`), explain to the user what will change and why, and wait for approval.
- Treat Singularity storage as scratch: `/home` has a 500 GiB soft quota (alerts at 75% and 85%, deletion within 24 h past 85%), auto-deletes files 21 days after last update, and has no backups. Always `pull` important results locally.

## Standard workflow

1. Verify access once per session (requires IIT Gandhinagar campus network or ISTF VPN):
   ```bash
   singularity-hpc doctor
   singularity-hpc info
   ```
   Confirm live free L40S GPUs, GPU release ETAs, QoS `MinTRES` / `MaxTRESPU`, and Lustre usage. Pass `singularity-hpc info --queue` when GPUs are busy to inspect current GPU holders and waiting jobs.

2. Push code cleanly (no credentials stored on Singularity):
   ```bash
   singularity-hpc push
   ```
   At a git repository root, this streams an immutable `git archive` snapshot to `code/<short-sha>/`. Use `--mode sync` for subdirectories, single files, non-git folders, local wheelhouses, or prefetched model weights.

3. Stage `uv`, standalone Python, and offline assets (never run installs on the login node):
   - If `doctor` reports `uv` missing, ask the user to run the one-time human setup in `references/workflows.md` (Section 1) to stage Linux x86_64 `uv` and a standalone Linux x86_64 CPython build into shared `bin/` and `cache/python/`.
   - Always prefer `uv` with a managed Python and `uv.lock` over `anaconda3-2024` or system Python 3.6.8.

4. Preview and submit batch jobs:
   ```bash
   singularity-hpc submit --dry-run --name train --cpus 8 --gpus 1 --mem 64G --time 04:00:00 \
     --workdir code/<short-sha> --offline -- .venv/bin/python train.py
   ```
   Verify the generated `#SBATCH` script, size resources from a short pilot run (`jobs --finished` peak RSS and elapsed time plus margin), then submit without `--dry-run`. Chain dependent steps with `--after <job_id>`.

5. Monitor jobs in the background:
   ```bash
   singularity-hpc watch --stop-on-warning
   ```
   Run `watch` as a background task. Never write custom polling loops; `info`, `jobs`, and `show` enforce a minimum polling interval in code.

6. Act on warnings:
   - Stuck pending reason (`DependencyNeverSatisfied`, `JobHeldAdmin`, `JobHeldUser`): inspect parent job logs with `show` and cancel the stuck job with `stop <id>` after user approval.
   - Running >= 5 min with no log output or log silent >= 30 min: inspect with `singularity-hpc show logs/<name>-<id>.out`; cancel if hung.
   - Abnormal exit (`OUT_OF_MEMORY`, `TIMEOUT`, non-zero exit): read the log tail with `show`, check `jobs --finished`, fix the cause or resize, and resubmit.
   - Quota >= 75%: pull finished outputs immediately and clean stale `temp/`, `logs/`, or old `code/<sha>` snapshots.

7. Pull verified results and clean scratch:
   ```bash
   singularity-hpc pull outputs/run-01 ./results/run-01
   singularity-hpc clean temp/scratch
   ```
   `pull` checks local free disk space (leaving >= 10 GiB free) and verifies SHA-256 checksums for every file before touching local files. With `--replace`, displaced local files are backed up under `~/.local/state/singularity-hpc/replaced/`.
