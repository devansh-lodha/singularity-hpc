# Singularity Workflows

Practical, policy-safe patterns using `singularity-hpc`. Every pattern respects three live-verified Singularity constraints:

1. No compute, installs, or heavy downloads on the login node (1-week ban).
2. Standard QoS `32c2g5dw` requires at least 1 GPU per Slurm job (`MinTRES = gres/gpu=1`) and sets `DenyOnLimit`.
3. Compute nodes (`node1`, `node2`) have no outbound internet, so stage binaries, standalone Python, offline wheels, and model weights from your local machine and pass `--offline` on batch jobs.

## 1. One-time human setup: stage `uv` and Linux x86_64 Python

Run these steps once manually on your local machine (AI agents should never run raw `ssh`/`scp`; ask the user to run this if `singularity-hpc doctor` reports `uv` missing).

Download and SHA-256-verify the official Linux x86_64 `uv 0.14.0` release locally, then copy `uv` and `uvx` into Singularity's shared `bin/` folder (on Linux, use `sha256sum --check -` instead of `shasum -a 256 --check -`):

```bash
TMP="$(mktemp -d)"
curl -fsSL "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz" -o "$TMP/uv.tar.gz"
echo "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9  $TMP/uv.tar.gz" | shasum -a 256 --check -
tar -xzf "$TMP/uv.tar.gz" -C "$TMP" --strip-components=1
ssh singularity 'mkdir -p ~/singularity-hpc/bin ~/singularity-hpc/cache/python && chmod 700 ~/singularity-hpc/bin ~/singularity-hpc/cache/python'
scp "$TMP/uv" "$TMP/uvx" singularity:~/singularity-hpc/bin/
rm -rf "$TMP"
singularity-hpc doctor
```

Because Singularity's system Python is `3.6.8` and compute nodes are air-gapped, also stage a standalone Linux `x86_64` CPython build once into `~/singularity-hpc/cache/python` (for example by installing a `cpython-3.12-linux-x86_64-gnu` build locally via `uv python install --install-dir "$TMP/py" cpython-3.12-linux-x86_64-gnu` and uploading that directory via `scp -r` into `~/singularity-hpc/cache/python/`).

Because `submit` prepends `$SINGULARITY_HPC_BASE/bin` to `PATH` and sets `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR=$SINGULARITY_HPC_BASE/cache/python`, and `UV_PYTHON_PREFERENCE=managed`, every project shares the binary, standalone Python, and hard-linked cache offline.

## 2. Prepare an offline Python environment (PyTorch CUDA 12.8)

Pin PyTorch to CUDA 12.6 or 12.8 on Linux in your project's `pyproject.toml` (Singularity's driver `570.86.10` supports CUDA <= `12.8`):

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

Export your locked Linux wheels on your local machine into a wheelhouse directory, sync them into your project workspace, and build `.venv` offline inside a short 1-GPU Slurm job:

```bash
# Push your committed code snapshot
singularity-hpc push
# Output notes the remote workdir, e.g. code/a1b2c3d4e5f6

# Sync pre-downloaded Linux x86_64 wheels (built locally with `pip download --platform manylinux2014_x86_64 ...`)
singularity-hpc push ./wheelhouse --mode sync --to wheelhouse

# Build .venv offline on a compute node (never on the login node)
singularity-hpc submit \
  --name env-sync \
  --cpus 4 --gpus 1 --mem 16G --time 00:15:00 \
  --workdir code/a1b2c3d4e5f6 \
  --offline \
  -- uv sync --locked --no-dev --offline --find-links "$SINGULARITY_HPC_ROOT/wheelhouse"
```

## 3. Chain a GPU pilot job behind environment setup

Use `--after <job_id>` so the training job starts automatically once setup succeeds (`submit` automatically adds `#SBATCH --kill-on-invalid-dep=yes` so Slurm cancels the dependent job if the parent fails):

```bash
singularity-hpc submit \
  --name train-pilot \
  --cpus 8 --gpus 1 --mem 64G --time 01:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  --after <env_sync_job_id> \
  --offline \
  -- .venv/bin/python train.py --epochs 1 --output-dir "$SINGULARITY_HPC_OUTPUTS/pilot"
```

After the pilot completes, check measured `MaxRSS` and elapsed time before scaling:

```bash
singularity-hpc jobs --finished --days 1
```

Size the full run from measured `MaxRSS` (+25% margin) and elapsed time (+50% margin).

## 4. Stage Hugging Face models offline

Download model weights or datasets locally with `hf download` into a local folder, sync them into your project workspace, and point your job at the staged directory with `--offline`:

```bash
singularity-hpc push ./staged-models --mode sync --to models

singularity-hpc submit \
  --name eval-full \
  --cpus 8 --gpus 1 --mem 64G --time 04:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  --offline \
  -- .venv/bin/python eval.py --model-dir "$SINGULARITY_HPC_ROOT/models/my-model"
```

## 5. Multi-GPU training on 2 L40S GPUs

Standard QoS `32c2g5dw` allows 2 L40S GPUs (96 GB combined VRAM) per user. Launch PyTorch DistributedDataParallel with `torchrun` inside one 2-GPU batch job (never `srun`):

```bash
singularity-hpc submit \
  --name ddp-train \
  --cpus 16 --gpus 2 --mem 128G --time 12:00:00 \
  --workdir code/a1b2c3d4e5f6 \
  --offline \
  -- .venv/bin/torchrun --standalone --nproc_per_node=2 train.py
```

## 6. Parameter sweeps with Slurm job arrays and `--wait`

Use `--array` with `%2` concurrency so at most 2 tasks run at once (fitting `32c2g5dw`'s 2-GPU cap and `DenyOnLimit`):

```bash
singularity-hpc submit \
  --name sweep \
  --cpus 8 --gpus 1 --mem 48G --time 02:00:00 \
  --array 0-11%2 \
  --workdir code/a1b2c3d4e5f6 \
  --offline \
  -- bash -c '.venv/bin/python sweep.py --task-id "$SLURM_ARRAY_TASK_ID"'
```

If you already have 2 GPUs running, pass `--wait` to queue locally until Slurm QoS headroom opens instead of failing immediately under `DenyOnLimit`.

## 7. Monitor, pull verified outputs, and clean scratch

```bash
# Follow active jobs in the background; wakes on completion or first warning
singularity-hpc watch --stop-on-warning

# Pull outputs with local disk-space and SHA-256 verification
singularity-hpc pull outputs/pilot ./results/pilot

# Clean temporary files or old snapshots (outputs/ is always protected)
singularity-hpc clean temp/scratch
singularity-hpc clean code/a1b2c3d4e5f6
```
