# Singularity Workflows

Practical, policy-safe patterns using `singularity-hpc`. Every compute, install, and download step runs inside a non-interactive Slurm batch job, never on the login node.

## 1. Bootstrap `uv` once (CPU-only Slurm job)

Singularity has no `uv` binary installed globally. Install the official pinned `uv 0.14.0` Linux x86_64 release into shared `/home/<user>/singularity-hpc/bin/uv` with SHA-256 verification inside a 5-minute CPU job:

```bash
singularity-hpc submit \
  --name bootstrap-uv \
  --cpus 2 --gpus 0 --mem 4G --time 00:10:00 \
  -- bash -c '
    set -euo pipefail
    URL="https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz"
    SHA="5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9"
    TMP="$(mktemp -d)"
    trap "rm -rf \"$TMP\"" EXIT
    curl -fsSL "$URL" -o "$TMP/uv.tar.gz"
    echo "$SHA  $TMP/uv.tar.gz" | sha256sum --check --strict -
    tar -xzf "$TMP/uv.tar.gz" -C "$TMP" --strip-components=1
    mkdir -p "$SINGULARITY_HPC_BASE/bin"
    install -m 700 "$TMP/uv" "$TMP/uvx" "$SINGULARITY_HPC_BASE/bin/"
    "$SINGULARITY_HPC_BASE/bin/uv" --version
  '
```

Because `submit` prepends `$SINGULARITY_HPC_BASE/bin` to `PATH` and redirects `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` to shared `$SINGULARITY_HPC_BASE/cache/`, every subsequent job can invoke `uv` directly.

## 2. Push code and build a locked Python environment

Pin PyTorch to CUDA 12.6 or 12.8 on Linux in your project's `pyproject.toml` (Singularity's driver 570.86.10 supports CUDA <= 12.8):

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

Push your committed snapshot and build `.venv` in a CPU-only Slurm job:

```bash
singularity-hpc push
# Output notes the remote workdir, e.g. code/a1b2c3d4e5f6

singularity-hpc submit \
  --name env-sync \
  --cpus 4 --gpus 0 --mem 16G --time 00:30:00 \
  --workdir code/a1b2c3d4e5f6 \
  -- uv sync --locked --no-dev
```

## 3. Chain a GPU job behind the environment build

Never block waiting manually when you can chain with `--after`:

```bash
singularity-hpc submit \
  --name train-pilot \
  --cpus 8 --gpus 1 --mem 64G --time 01:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  --after <env_sync_job_id> \
  -- .venv/bin/python train.py --epochs 1 --output-dir "$SINGULARITY_HPC_OUTPUTS/pilot"
```

After the pilot completes, inspect peak memory and runtime before scaling up:

```bash
singularity-hpc jobs --finished --days 1
```

Size your full run from the measured `MaxRSS` (+25% margin) and elapsed time (+50% margin).

## 4. Prefetch Hugging Face models once, then run offline

Download large models or datasets once in a CPU-only job so GPU hours are never spent waiting on network I/O, then run GPU jobs with `--offline`:

```bash
singularity-hpc submit \
  --name prefetch-data \
  --cpus 4 --gpus 0 --mem 16G --time 01:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  -- .venv/bin/python scripts/prefetch.py

singularity-hpc submit \
  --name eval-full \
  --cpus 8 --gpus 1 --mem 64G --time 04:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  --after <prefetch_job_id> \
  --offline \
  -- .venv/bin/python scripts/eval.py
```

## 5. Multi-GPU training on 2 L40S GPUs

Standard QoS allows 2 GPUs per user. Launch PyTorch DistributedDataParallel with `torchrun` inside a single 2-GPU batch job (never `srun`):

```bash
singularity-hpc submit \
  --name ddp-train \
  --cpus 16 --gpus 2 --mem 128G --time 12:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  -- .venv/bin/torchrun --standalone --nproc_per_node=2 train.py
```

## 6. Parameter sweeps with Slurm job arrays

Use `--array` with a concurrency cap (`%2` keeps at most 2 tasks running simultaneously, matching a 2-GPU QoS):

```bash
singularity-hpc submit \
  --name sweep \
  --cpus 8 --gpus 1 --mem 48G --time 02:00:00 \
  --array 0-11%2 \
  --workdir code/a1b2c3d4e5f6 \
  -- bash -c '.venv/bin/python sweep.py --task-id "$SLURM_ARRAY_TASK_ID"'
```

## 7. Background monitoring and artifact retrieval

Start a background watcher that wakes you on completion or the first failure/stall warning:

```bash
singularity-hpc watch --stop-on-warning
```

Pull outputs locally with SHA-256 verification and clean temporary files:

```bash
singularity-hpc pull outputs/pilot ./results/pilot
singularity-hpc clean temp/scratch
```
