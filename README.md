# singularity-hpc

[![CI](https://github.com/devansh-lodha/singularity-hpc/actions/workflows/ci.yml/badge.svg)](https://github.com/devansh-lodha/singularity-hpc/actions/workflows/ci.yml)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/runtime%20deps-0-2ea44f.svg)](pyproject.toml)
[![Agent Skills](https://img.shields.io/badge/agentskills.io-compatible-6e5494.svg)](SKILL.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A guarded, zero-dependency Python 3.14 CLI and [`agentskills.io`](https://agentskills.io)-compliant Agent Skill for **IIT Gandhinagar's Singularity** Slurm GPU cluster (2 nodes, 8 NVIDIA L40S 48 GB GPUs, 256 Slurm CPUs, 172 TB Lustre).

Built so IIT Gandhinagar researchers and AI coding agents can run reproducible Slurm batch workloads safely without risking Singularity's 1-week ban for login-node compute or interactive jobs.

## Getting started with the Singularity cluster

### 1. Cluster account and off-campus VPN

- Request a Singularity account via https://cse.iitgn.ac.in/facilities/singularity/ and email `office.cse@iitgn.ac.in` with your faculty supervisor in copy.
- Singularity is reachable only on the IIT Gandhinagar campus network or campus VPN. For off-campus access, email ISTF at `helpdesk.istf@iitgn.ac.in` to request VPN access.

### 2. Configure SSH keys

Generate an ED25519 key if needed (`ssh-keygen -t ed25519`), add [assets/ssh-config.txt](assets/ssh-config.txt) to `~/.ssh/config` with your username, install your key, and lock down your remote home directory:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub singularity
ssh singularity 'chmod 700 ~'
```

Verify the ED25519 host key fingerprint on first connection: `SHA256:FgSL45urHOPep4A6zjyEZWFjc70G35PZ6ezNf+KzROw`.

### 3. Install the CLI and Agent Skill

Install the CLI globally with [`uv`](https://docs.astral.sh/uv/) (auto-provisions Python 3.14):

```bash
uv tool install git+https://github.com/devansh-lodha/singularity-hpc
```

Install the Agent Skill and apply the permission rules in [references/permissions.md](references/permissions.md):

```bash
npx skills add devansh-lodha/singularity-hpc
```

### 4. Verify your setup

```bash
singularity-hpc doctor
singularity-hpc info
```

## The 10 basis commands

| Command | Mode | What it does |
|---|---|---|
| `doctor` | Read-only | Verify SSH config, VPN reachability, pinned host key, key auth, `chmod 700 ~`, `uv`, live QoS, and Lustre quota |
| `info` | Read-only | Live per-node L40S GPUs, CPUs, real free RAM, live QoS (`MinTRES`, `MaxTRESPU`, `DenyOnLimit`), when running jobs' time limits will free GPUs, and Lustre quota |
| `jobs [--finished] [--days N] [--all]` | Read-only | Active (`squeue`) and completed (`sacct`) jobs with `MaxRSS`, exit codes, log tails, and stuck/hang/OOM alerts |
| `watch [--stop-on-warning] [--interval S]` | Read-only | Rate-limited background monitor that exits on completion or the first new warning |
| `show [path] [--lines N]` | Read-only | List a project directory or tail a text file inside the project workspace |
| `push [source] [--mode auto\|git\|sync]` | Mutating | Stream an immutable `git archive` snapshot or filtered tar archive into `projects/<project>/code/` |
| `submit [flags] -- <command>` | Mutating | Validate QoS/policy locally and submit a non-interactive `sbatch` job (`--dry-run`, `--array`, `--after`, `--offline`, `--wait`) |
| `stop <job_id>...` | Mutating | Cancel your active Slurm job(s) after verifying ownership and project scope |
| `pull <remote_path> [local_dest] [--replace]` | Transfer | Pull files/folders over a dedicated connection with disk-space and SHA-256 verification |
| `clean <path>` | Mutating | Delete strictly inside `temp/`, `logs/`, or one `code/<ref>` snapshot (never `outputs/`) |

## Documentation

- [SKILL.md](SKILL.md): Agent operational playbook.
- [references/cluster.md](references/cluster.md): Verified hardware, Slurm QoS, air-gapped compute networking, CUDA 12.8, storage layout, and security hygiene.
- [references/workflows.md](references/workflows.md): Offline `uv`/Python staging, PyTorch `cu128`, DDP, job arrays, chaining, and verified pulls.
- [references/permissions.md](references/permissions.md): Recommended allow/ask/deny permission rules for AI coding agents.
- [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md).

## Development

```bash
uv sync
just check   # ruff format --check, ruff check, ty check, pytest
just fmt     # auto-format and apply safe lint fixes
```
