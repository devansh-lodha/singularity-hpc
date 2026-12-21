# Copyright 2026 Devansh Lodha. MIT License.
"""Module entrypoint for `python -m singularity_hpc`."""

import sys

from singularity_hpc.cli import main

if __name__ == "__main__":
    sys.exit(main())
