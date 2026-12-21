# Contributing to singularity-hpc

Thank you for helping improve `singularity-hpc` for IIT Gandhinagar's Singularity users.

## Development setup

Requires [`uv`](https://docs.astral.sh/uv/) and [`just`](https://github.com/casey/just) (optional, or invoke `uv run ...` directly):

```bash
git clone git@github.com:devansh-lodha/singularity-hpc.git
cd singularity-hpc
uv sync
just check
```

## Code standards

- Python 3.14+ with zero third-party runtime dependencies (`dependencies = []` in `pyproject.toml`).
- Every pull request must pass `just check`:
  - `uv run ruff format --check`
  - `uv run ruff check` (`select = ["ALL"]`, Google docstring convention)
  - `uv run ty check` (`all = "error"`)
  - `uv run pytest -q -n auto`
- Every new remote shell snippet must have a `bash -n` syntax test covering spaces, quotes, and `$` characters.
- Keep the CLI command set minimal and orthogonal. Prefer improving an existing basis command or guard over adding overlapping subcommands.

## Testing safely on Singularity

- Never run compute, `python`, `uv`, or package installs on the Singularity login node (1-week account ban).
- Never invoke `srun` or `salloc` in tests or scripts (1-week account ban).
- Keep automated unit tests offline using mocked SSH/Slurm fixtures.
- When running manual smoke tests on Singularity, use a dedicated `--project` workspace, minimal resources, and clean up scratch files afterward.
- Never commit personal usernames, SSH keys, IP addresses, or private email addresses.
