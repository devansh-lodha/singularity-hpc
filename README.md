# singularity-hpc

A guarded, zero-dependency Python 3.14 CLI and `agentskills.io`-compliant Agent Skill for IIT Gandhinagar's **Singularity** Slurm GPU cluster (2 nodes, 8 NVIDIA L40S 48 GB GPUs, 256 Slurm CPUs, 172 TB Lustre).

Designed so both humans and AI coding agents (Claude Code, Codex, Antigravity, Cursor) can run reproducible workloads on Singularity safely, without risking the cluster's 1-week ban for login-node compute or interactive jobs.

## Quick start

### 1. Configure SSH (campus network or IITGN VPN)

Copy [assets/ssh-config.txt](assets/ssh-config.txt) into `~/.ssh/config`, fill in your username, and install your SSH key once:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub singularity
```

Verify the ED25519 host key fingerprint when connecting for the first time:
`SHA256:FgSL45urHOPep4A6zjyEZWFjc70G35PZ6ezNf+KzROw`

### 2. Install the CLI

Install globally with [`uv`](https://docs.astral.sh/uv/) (manages Python 3.14 automatically, zero third-party runtime dependencies):

```bash
uv tool install git+https://github.com/devansh-lodha/singularity-hpc
```

Or run ephemerally without installing:

```bash
uvx --from git+https://github.com/devansh-lodha/singularity-hpc singularity-hpc doctor
```

### 3. Install the Agent Skill

This repository follows the open [Agent Skills](https://agentskills.io) single-skill layout (`SKILL.md`, `references/`, `assets/`):

```bash
npx skills add devansh-lodha/singularity-hpc
```

Add the allow/ask permission rules from [assets/claude-settings.json](assets/claude-settings.json) (see [references/permissions.md](references/permissions.md)) so read-only commands run smoothly while mutating actions prompt for approval.

### 4. Verify your setup

```bash
singularity-hpc doctor
singularity-hpc info
```

## The 10 basis commands

| Command | Mode | What it does |
|---|---|---|
| `doctor` | Read-only | Checks SSH config, VPN reachability, pinned host key, key auth, `chmod 700 ~`, `uv` status, live QoS, and Lustre quota |
| `info` | Read-only | Live per-node L40S GPUs, CPUs, real free RAM, user QoS limits, and instant Lustre usage (`lfs quota`) |
| `jobs [--finished] [--days N] [--all]` | Read-only | Active (`squeue`) and completed (`sacct`) jobs with `MaxRSS`, exit codes, log tails, and hang/OOM warnings |
| `watch [--stop-on-warning] [--interval S]` | Read-only | Rate-limited job monitor that exits on completion or the first new warning |
| `show [path] [--lines N]` | Read-only | List a project directory or tail a non-binary text file inside the project workspace |
| `push [source] [--mode auto\|git\|sync]` | Mutating | Stream an immutable `git archive` snapshot (or filtered `rsync`) into `projects/<project>/code/` |
| `submit [flags] -- <command>` | Mutating | Validate QoS/policy locally and submit a non-interactive `sbatch` job (`--dry-run`, `--array`, `--after`, `--offline`, `--wait`) |
| `stop <job_id>...` | Mutating | Cancel your active Slurm job(s) after verifying ownership and project scope |
| `pull <remote_path> [local_dest] [--replace]` | Transfer | Pull files/folders over a dedicated connection with local disk-space and SHA-256 verification |
| `clean <path>` | Mutating | Delete strictly inside `temp/`, `logs/`, or one `code/<ref>` snapshot (never `outputs/` or workspace roots) |

## Remote workspace layout

To make the most of Singularity's 500 GiB soft quota across multiple projects, `singularity-hpc` shares tool binaries and caches while isolating each project:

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

- Forbids interactive commands (`srun`, `salloc`, interactive shells) and never exposes `--nodelist` or `-N`.
- Queries live Slurm QoS limits (`sacctmgr`) under a local file lock (`fcntl.flock`) before every submission.
- Caps OpenMP, BLAS, MKL, PyTorch, Polars, and Rayon thread pools to requested `--cpus`.
- Enforces minimum polling intervals on repeated identical read-only queries and logs every invocation to `~/.local/state/singularity-hpc/actions.jsonl` without storing usernames or absolute remote paths.
- Uses dedicated `ControlPath=none` SSH connections for `push` and `pull` so large transfers never block status checks.
- Confines all path operations strictly inside the active project workspace.

## Documentation

- [SKILL.md](SKILL.md): Agent operational playbook.
- [references/cluster.md](references/cluster.md): Verified Singularity hardware, Slurm, CUDA/PyTorch, storage, and security facts.
- [references/workflows.md](references/workflows.md): CPU-job `uv` bootstrap, locked environments, DDP, job arrays, chaining, and offline runs.
- [references/permissions.md](references/permissions.md): Permission templates for Claude Code, Antigravity, Codex, and Cursor.

## Development

```bash
uv sync
just check   # ruff format --check, ruff check, ty check, pytest
just fmt     # auto-format and apply safe lint fixes
```
