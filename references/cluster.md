# IITGN Singularity Cluster Reference

Verified facts for IIT Gandhinagar's Singularity Slurm cluster (live-checked 2026-12-21).

## Getting access (IITGN users)

- Singularity account: submit the CSE Singularity access form listed on https://cse.iitgn.ac.in/facilities/singularity/ and follow up with `office.cse@iitgn.ac.in` (keeping your faculty supervisor in copy, stating project duration and needed software).
- Off-campus VPN access: Singularity is reachable only from the IITGN campus network or the IITGN campus VPN. If you need access from outside IITGN, write to **ISTF (Information Systems & Technology Facility, IITGN)** to request campus VPN access before setting up SSH.
- SSH host and port: `singularity.iitgn.ac.in`, port `2022`.
- ED25519 host key fingerprint: `SHA256:FgSL45urHOPep4A6zjyEZWFjc70G35PZ6ezNf+KzROw`.
- First-time SSH key setup:
  1. Generate a key locally if you do not have one: `ssh-keygen -t ed25519`
  2. Copy `assets/ssh-config.txt` into `~/.ssh/config` and replace `<your-username>`.
  3. Install your public key once: `ssh-copy-id -i ~/.ssh/id_ed25519.pub singularity`
  4. Make your remote home directory private once: `ssh singularity 'chmod 700 ~'`
  5. Verify everything with `singularity-hpc doctor`.

## Hardware

- Login node: 1 master/login node for lightweight shell commands and Slurm submission only.
- Compute nodes: 2 GPU nodes (`node1`, `node2`) in the single default partition `gpu`.
- Per compute node:
  - 2 Intel Xeon Gold 6548Y+ CPUs (64 physical cores total, 2 threads per core = 128 Slurm CPUs).
  - 503 GiB RAM (`RealMemory=515146` MiB).
  - 4 NVIDIA L40S GPUs (49,140 MiB VRAM each, Ada Lovelace compute capability 8.9).
  - Local disk: 3.4 TB at `/`, 252 GB RAM disk at `/dev/shm`.
- Shared storage: 172 TB Lustre parallel filesystem mounted at `/iitgn` (`/home` symlinks to `/iitgn/home`).
- Interconnect: 100 Gb/s EDR InfiniBand (`ib0`) between compute nodes and Lustre.

## Network isolation (verified 2026-12-21)

- Login node: reaches GitHub and PyPI over HTTPS, but forbids compute, Python execution, package installs, and heavy downloads.
- Compute nodes (`node1`, `node2`): live probes confirmed outbound HTTPS connections to `pypi.org`, `huggingface.co`, and `github.com` time out (no direct internet route on compute nodes).
- Consequence: stage code, Linux `uv` binaries, offline wheel caches, and model weights from your local machine via `singularity-hpc push`, and pass `--offline` on batch jobs (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `UV_OFFLINE=1`) so jobs fail fast instead of hanging on network timeouts.

## Software environment

- OS: Rocky Linux 8.8 (`glibc 2.28`, kernel `4.18.0-477.27.1.el8_8.x86_64`).
- NVIDIA driver: `570.86.10`, supporting CUDA up to `12.8` (live-verified via `nvidia-smi` on `node1`). Use PyTorch CUDA `12.6` or `12.8` wheels (`cu126` or `cu128`), not CUDA `13.x` builds.
- Slurm: `24.05.5`. The `serializer/json` plugin is not installed (`--json` flags fail); `singularity-hpc` uses structured parsable text flags (`scontrol show node -o`, `squeue -h -o`, `sacct -n -P`, `sacctmgr -n -P`).
- Login node tools: `git 2.39.3`, `curl`, `tar`, `rsync 3.1.3`, `lfs`, Slurm commands, and legacy system `python3` (`3.6.8`).
- Missing globally: `uv`, `tmux`, `docker`, `apptainer`.
- System `module` packages (`/apps/utils/modulefiles`): `cuda-12.1`, `cuda-12.8`, `gcc-13.1.0`, `openmpi-5.0.0`, `mpich-4.2.1`, `nvhpc-25.1`, `scalapck-2.2.2`, `spack`, and `anaconda3-2024`.
- Recommendation: avoid `anaconda3-2024` and system Python 3.6.8. Use `uv` with pinned Python and `uv.lock`.

## Slurm scheduling and QoS limits

- Partition: `gpu` (the only partition, default, `OverSubscribe=NO`, `PreemptMode=OFF`).
- Standard QoS `32c2g5dw` (live-checked via `sacctmgr`):
  - `MaxTRES` and `MaxTRESPU`: `cpu=32, gres/gpu=2` (32 Slurm CPUs = 16 physical cores, 2 L40S GPUs).
  - `MinTRES`: `gres/gpu=1` — every job under `32c2g5dw` must request at least 1 GPU; `--gpus 0` jobs are rejected with `sbatch: error: QOSMinGRES`. `singularity-hpc submit` checks `MinTRES` locally before invoking `sbatch`.
  - `MaxWall`: `5-00:00:00` (5 days).
  - `Flags`: `DenyOnLimit` — Slurm rejects submissions immediately if active + queued resources would exceed your QoS cap rather than holding them in the queue. Use `singularity-hpc submit --wait` to queue locally until room opens.
- GPU request syntax: `--gres=gpu:L40S:<n>` (emitted automatically by `singularity-hpc submit --gpus <n>`).
- Never specify node names (`--nodelist`) or node counts (`-N`). Site policy forbids it, and `singularity-hpc` does not expose those flags.
- Memory tracking note: `scontrol show node` reports `AllocMem=0` even on busy nodes, so Slurm may not enforce `--mem` strictly. Always pass an accurate `--mem` request anyway, check `FreeMem` in `singularity-hpc info`, inspect `MaxRSS` via `singularity-hpc jobs --finished`, and never oversubscribe a node's 503 GiB RAM.
- Thread capping: `singularity-hpc submit` caps `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `POLARS_MAX_THREADS`, and `RAYON_NUM_THREADS` to `--cpus` so libraries do not spawn 128 threads.

## Storage rules and workspace layout

- Home path: `/home/<user>` (on `/iitgn/home`).
- Quota: 500 GiB soft limit per user. Lustre sets no hard block quota; admins send email alerts at 75% (375 GiB) and 85% (425 GiB) and may delete files within 24 hours after 85%.
- Instant usage check: `lfs quota -u "$USER" /iitgn` reports exact byte usage and file count in milliseconds (used by `singularity-hpc info` and `doctor`).
- Retention: files in `/home` are automatically deleted 21 days after their last modification time, with no backups.
- Managed workspace layout:
  ```text
  /home/<user>/singularity-hpc/
  ├── bin/                    # Shared checksum-verified uv binary
  ├── cache/                  # Shared uv, Python, HF, Torch, pip, XDG caches
  └── projects/<project>/     # Isolated per-project workspace
      ├── code/<ref>/         # Immutable pushed code snapshots + .venv
      ├── logs/               # Slurm stdout/stderr + <job_id>.meta.json
      ├── temp/               # Job TMPDIR and scratch files
      └── outputs/            # Results to pull off the cluster
  ```

## Policy and security hygiene

- No login-node compute and no interactive jobs (`srun`, `salloc`): penalty is a 1-week account block.
- Keep your home directory private (`chmod 700 ~`, verified by `singularity-hpc doctor`) and keep `umask 077` in jobs.
- Do not store passwords, API tokens, SSH private keys, or the sole copy of important data on Singularity.
- Prefer `singularity-hpc push` over cloning private repos on the cluster so zero GitHub credentials live on Singularity. If you ever use `git` over SSH from the cluster to GitHub, add an explicit `Host github.com` block with `StrictHostKeyChecking yes` above any wildcard entries in remote `~/.ssh/config`.
- Department contact: https://cse.iitgn.ac.in/facilities/singularity/ and `office.cse@iitgn.ac.in`.
- Off-campus VPN requests: IITGN ISTF (Information Systems & Technology Facility).
