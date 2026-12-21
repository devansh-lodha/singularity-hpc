# singularity-hpc

[![CI](https://github.com/devansh-lodha/singularity-hpc/actions/workflows/ci.yml/badge.svg)](https://github.com/devansh-lodha/singularity-hpc/actions/workflows/ci.yml)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/runtime%20deps-0-2ea44f.svg)](pyproject.toml)
[![Agent Skills](https://img.shields.io/badge/agentskills.io-compatible-6e5494.svg)](SKILL.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A guarded, zero-dependency Python 3.14 CLI and [`agentskills.io`](https://agentskills.io)-compliant Agent Skill for **IIT Gandhinagar's Singularity** Slurm GPU cluster (2 nodes, 8 NVIDIA L40S 48 GB GPUs, 256 Slurm CPUs, 172 TB Lustre).

Built so both IITGN researchers and AI coding agents (Claude Code, Codex, Antigravity, Cursor) can run reproducible batch workloads safely without risking Singularity's 1-week ban for login-node compute or interactive jobs.

## How it works

```mermaid
flowchart LR
    Local["Local Machine\nsingularity-hpc CLI\n(guards, QoS check, SHA-256, audit log)"]
    Login["Singularity Login Node\n(singularity.iitgn.ac.in:2022)\nlightweight Slurm, lfs quota, tar/rsync only"]
    Compute["Compute Nodes (node1, node2)\n8x NVIDIA L40S (48 GB), air-gapped\nnon-interactive sbatch jobs (--offline)"]
    Lustre["Shared Lustre (/iitgn/home)\n500 GiB soft limit, 21-day retention\nbin/, cache/, projects/<project>/"]

    Local -- "SSH ControlMaster\n(read-only & sbatch)" --> Login
    Local -- "Dedicated SSH\n(ControlPath=none push/pull)" --> Login
    Login -- "sbatch (MinTRES >= 1 GPU)" --> Compute
    Compute <--> Lustre
```

## Getting started at IITGN

### 1. Cluster account and off-campus VPN access

- Singularity account: request access through the CSE department form at https://cse.iitgn.ac.in/facilities/singularity/ and email `office.cse@iitgn.ac.in` with your supervisor in copy.
- Off-campus access: Singularity is reachable only on the IITGN campus network or the IITGN campus VPN. If you are working from outside IITGN, write to **ISTF (Information Systems & Technology Facility, IITGN)** to request VPN access first.

### 2. Configure SSH keys

Generate an ED25519 key if you do not have one (`ssh-keygen -t ed25519`), add [assets/ssh-config.txt](assets/ssh-config.txt) to `~/.ssh/config` with your username, install your key once, and lock down your remote home permissions:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub singularity
ssh singularity 'chmod 700 ~'
```

Verify the ED25519 host key fingerprint on first connection:
`SHA256:FgSL45urHOPep4A6zjyEZWFjc70G35PZ6ezNf+KzROw`

### 3. Install the CLI

Install globally with [`uv`](https://docs.astral.sh/uv/) (automatically provisions Python 3.14, zero third-party runtime dependencies):

```bash
uv tool install git+https://github.com/devansh-lodha/singularity-hpc
```

Or run ephemerally without installing:

```bash
uvx --from git+https://github.com/devansh-lodha/singularity-hpc singularity-hpc doctor
```

### 4. Install the Agent Skill

This repository follows the open [Agent Skills](https://agentskills.io) root layout (`SKILL.md`, `references/`, `assets/`):

```bash
npx skills add devansh-lodha/singularity-hpc
```

Copy the allow/ask permission rules from [assets/claude-settings.json](assets/claude-settings.json) (see [references/permissions.md](references/permissions.md)) so read-only commands run smoothly while mutating actions always ask for approval.

### 5. Verify your setup

```bash
singularity-hpc doctor
singularity-hpc info
```

## The 10 basis commands

| Command | Mode | What it does |
|---|---|---|
| `doctor` | Read-only | Checks SSH config, VPN reachability, pinned host key, key auth, `chmod 700 ~`, `uv` status, live QoS, and Lustre quota |
| `info` | Read-only | Live per-node L40S GPUs, CPUs, real free RAM, live QoS (`MinTRES`, `MaxTRESPU`, `DenyOnLimit`), and instant Lustre usage (`lfs quota`) |
| `jobs [--finished] [--days N] [--all]` | Read-only | Active (`squeue`) and completed (`sacct`) jobs with `MaxRSS`, exit codes, log tails, stuck-pending warnings, and hang/OOM alerts |
| `watch [--stop-on-warning] [--interval S]` | Read-only | Rate-limited background job monitor that exits on completion or the first new warning |
| `show [path] [--lines N]` | Read-only | List a project directory or tail a non-binary text file inside the project workspace |
| `push [source] [--mode auto\|git\|sync]` | Mutating | Stream an immutable `git archive` snapshot (or filtered `rsync`) into `projects/<project>/code/` |
| `submit [flags] -- <command>` | Mutating | Validate QoS/policy locally and submit a non-interactive `sbatch` job (`--dry-run`, `--array`, `--after`, `--offline`, `--wait`) |
| `stop <job_id>...` | Mutating | Cancel your active Slurm job(s) after verifying ownership and project scope |
| `pull <remote_path> [local_dest] [--replace]` | Transfer | Pull files/folders over a dedicated connection with local disk-space and SHA-256 verification |
| `clean <path>` | Mutating | Delete strictly inside `temp/`, `logs/`, or one `code/<ref>` snapshot (never `outputs/` or workspace roots) |

## Remote workspace layout

To share heavy caches cleanly within Singularity's 500 GiB soft quota while isolating each project:

```text
/home/<user>/singularity-hpc/
├── bin/                    # Shared checksum-verified uv binary
├── cache/                  # Shared uv, Python, Hugging Face, Torch, pip, XDG caches
└── projects/<project>/     # Isolated per-project workspace
    ├── code/<ref>/         # Immutable pushed code snapshots + .venv (hard-linked)
    ├── logs/               # Slurm stdout/stderr + <job_id>.meta.json
    ├── temp/               # Job TMPDIR and scratch files
    └── outputs/            # Results to pull locally before 21-day auto-deletion
```

## Safety guards built into code

- Blocks interactive commands (`srun`, `salloc`, interactive shells) and never exposes `--nodelist` or `-N`.
- Queries live Slurm QoS limits (`MinTRES`, `MaxTRESPU`, `MaxWall`, `DenyOnLimit`) via `sacctmgr` under a local `fcntl.flock` lock before every submission.
- Caps OpenMP, BLAS, MKL, PyTorch, Polars, and Rayon thread pools to requested `--cpus`.
- Sets `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `UV_OFFLINE=1` with `--offline` for air-gapped compute nodes.
- Enforces minimum polling intervals on repeated identical read-only queries and writes a privacy-safe audit log to `~/.local/state/singularity-hpc/actions.jsonl` (no usernames or absolute remote paths).
- Uses dedicated `ControlPath=none` SSH connections for `push` and `pull` so large transfers never block status checks.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Could not resolve hostname singularity.iitgn.ac.in` | Off campus without VPN | Connect to IITGN campus VPN (write to ISTF if you need VPN access) |
| `Permission denied (publickey)` | SSH key not installed or wrong identity offered | Run `ssh-copy-id -i ~/.ssh/id_ed25519.pub singularity` and verify `IdentitiesOnly yes` in `~/.ssh/config` |
| `QoS 32c2g5dw requires at least 1 GPU per job` | QoS `MinTRES` sets `gres/gpu=1` | Pass `--gpus 1` (or `2`) on `singularity-hpc submit` |
| `Connection timed out` inside a running job | Compute nodes have no outbound internet | Stage wheels/models locally with `singularity-hpc push --mode sync` and pass `--offline` |
| `cannot start (DependencyNeverSatisfied)` | Parent `--after` job failed | Read parent log with `singularity-hpc show logs/...`, cancel with `singularity-hpc stop <id>`, and fix the parent job |

## Documentation

- [SKILL.md](SKILL.md): Agent operational playbook.
- [references/cluster.md](references/cluster.md): Verified hardware, Slurm QoS, networking, CUDA 12.8 / driver 570.86.10, storage, and security hygiene.
- [references/workflows.md](references/workflows.md): Offline `uv` setup, PyTorch `cu128` builds, DDP, arrays, chaining, and artifact retrieval.
- [references/permissions.md](references/permissions.md): Permission templates for Claude Code, Antigravity, Codex, and Cursor.
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md).

## Development

```bash
uv sync
just check   # ruff format --check, ruff check, ty check, pytest
just fmt     # auto-format and apply safe lint fixes
```
