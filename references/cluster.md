# IITGN Singularity Cluster Reference

Verified facts for IIT Gandhinagar's Singularity Slurm cluster (checked live 2026-12-21).

## Network and SSH access

- Host: `singularity.iitgn.ac.in`, SSH port `2022`.
- Reachability: IITGN campus network or IITGN campus VPN only. DNS for the hostname resolves on campus/VPN.
- ED25519 host key fingerprint: `SHA256:FgSL45urHOPep4A6zjyEZWFjc70G35PZ6ezNf+KzROw`.
- Configure `~/.ssh/config` from `assets/ssh-config.txt` and install your SSH public key once with `ssh-copy-id -i ~/.ssh/id_ed25519.pub singularity`.
- Never use password prompts inside agent runs; `singularity-hpc` enforces `BatchMode=yes`.

## Hardware

- Login node: 1 master/login node for lightweight shell commands and Slurm submission only.
- Compute nodes: 2 GPU nodes (`node1`, `node2`) in the single default partition `gpu`.
- Per node:
  - 2 Intel Xeon Gold 6548Y+ CPUs (64 physical cores total, 2 threads per core = 128 Slurm CPUs).
  - 503 GiB RAM (`RealMemory=515146` MiB).
  - 4 NVIDIA L40S GPUs (48 GB VRAM each, Ada Lovelace compute capability 8.9).
  - Local disk: 3.4 TB at `/`, 252 GB RAM disk at `/dev/shm`.
- Shared storage: 172 TB Lustre parallel filesystem mounted at `/iitgn` (`/home` symlinks to `/iitgn/home`).
- Interconnect: 100 Gb/s EDR InfiniBand between compute nodes and Lustre.

## Software environment

- OS: Rocky Linux 8.8 (`glibc 2.28`, kernel `4.18.0-477`).
- NVIDIA driver: `570.86.10` (supports CUDA up to `12.8`). Use PyTorch CUDA `12.6` or `12.8` wheels (`cu126` or `cu128`), not CUDA `13.x` builds.
- Slurm: `24.05.5`. Note that `serializer/json` is not installed (`--json` flags fail); `singularity-hpc` uses structured parsable text flags instead.
- Login node tools: `git 2.39.3`, `curl`, `tar`, `rsync 3.1.3`, `lfs`, `sbatch`, `squeue`, `sacct`, `scancel`, `scontrol`, `sacctmgr`, `sprio`, `sshare`, and legacy system `python3` (`3.6.8`).
- Missing by default: `uv`, `tmux`, `docker`, `apptainer`.
- System `module` packages (`/apps/utils/modulefiles`): `cuda-12.1`, `cuda-12.8`, `gcc-13.1.0`, `openmpi-5.0.0`, `mpich-4.2.1`, `nvhpc-25.1`, `scalapck-2.2.2`, `spack`, and `anaconda3-2024`.
- Network from compute nodes: both login and GPU nodes reach GitHub, PyPI, PyTorch wheel indexes, and Hugging Face Hub.
- Recommendation: avoid `anaconda3-2024` and system Python 3.6.8. Bootstrap `uv` into `/home/<user>/singularity-hpc/bin/uv` via a short CPU-only Slurm job and manage reproducible Python 3.12+ / 3.14 environments with `uv.lock`.

## Slurm scheduling and limits

- Partition: `gpu` (default, no partition-level walltime cap).
- Per-user limits come from your Slurm QoS, checked live via `sacctmgr`. Standard QoS `32c2g5dw` allows up to 32 Slurm CPUs (16 physical cores), 2 L40S GPUs, and 5 days (`5-00:00:00`) walltime per user.
- GPU request syntax: `--gres=gpu:L40S:<n>` (emitted automatically by `singularity-hpc submit --gpus <n>`).
- Never specify node names (`--nodelist`) or node counts (`-N`). Site policy forbids it, and `singularity-hpc` does not expose those flags.
- Memory tracking note: `scontrol show node` reports `AllocMem=0` even on active nodes, indicating Slurm may not enforce `--mem` strictly. Always pass an accurate `--mem` request anyway, inspect actual `MaxRSS` with `singularity-hpc jobs --finished`, and never oversubscribe a node's 503 GiB RAM.
- Thread capping: because compute nodes have 128 hardware threads, libraries like OpenMP, OpenBLAS, MKL, PyTorch, and Polars can oversubscribe CPUs unless capped. `singularity-hpc submit` automatically sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `POLARS_MAX_THREADS`, and `RAYON_NUM_THREADS` to `--cpus`.

## Storage rules and workspace layout

- Home path: `/home/<user>` (on `/iitgn/home`).
- Quota: 500 GiB soft limit per user. Lustre enforces no hard block quota, so admins send email alerts at 75% (375 GiB) and 85% (425 GiB) and may delete files within 24 hours of the second alert.
- Instant usage check: `lfs quota -u "$USER" /iitgn` reports exact usage in milliseconds (used by `singularity-hpc info`).
- Retention: files in `/home` are deleted automatically 21 days after their last modification time, and there are no backups.
- Managed workspace layout created by `singularity-hpc`:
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
- Sharing `cache/` across projects lets `uv` hard-link wheels into each project's `.venv` without duplicating large PyTorch or Hugging Face downloads against the 500 GiB limit.

## Policy and security hygiene

- No login-node compute and no interactive jobs (`srun`, `salloc`): penalty is a 1-week account block.
- Keep your home directory private: verify `chmod 700 ~` (`singularity-hpc doctor` checks this automatically) and use `umask 077` for job outputs.
- Do not store passwords, API tokens, SSH private keys, or the sole copy of important data on the cluster.
- If you ever use `git` over SSH from the cluster to GitHub, add an explicit `Host github.com` block with `StrictHostKeyChecking yes` above any wildcard entries in your remote `~/.ssh/config`. Prefer `singularity-hpc push`, which streams committed files over your local SSH connection and stores zero GitHub credentials on Singularity.
- Department information and support: https://cse.iitgn.ac.in/facilities/singularity/ and `office.cse@iitgn.ac.in`.
