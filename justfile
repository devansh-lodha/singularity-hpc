set positional-arguments

# Format check, lint, strict type-check, and full test suite.
check:
    uv run ruff format --check
    uv run ruff check
    uv run ty check
    uv run pytest -q -n auto

# Format code and apply safe lint fixes.
fmt:
    uv run ruff format
    uv run ruff check --fix

# Run the test suite only.
test *args:
    uv run pytest -q "$@"

# Invoke the CLI from the local development environment.
run *args:
    uv run singularity-hpc "$@"
