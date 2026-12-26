# Copyright 2026 Devansh Lodha. MIT License.
"""Command-line entrypoint for `singularity-hpc`."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from singularity_hpc import __version__
from singularity_hpc.actions.clean import run_clean
from singularity_hpc.actions.doctor import run_doctor
from singularity_hpc.actions.info import run_info
from singularity_hpc.actions.jobs import run_jobs
from singularity_hpc.actions.pull import run_pull
from singularity_hpc.actions.push import run_push
from singularity_hpc.actions.show import run_show
from singularity_hpc.actions.stop import run_stop
from singularity_hpc.actions.submit import run_submit, run_submit_dry_run
from singularity_hpc.actions.watch import run_watch
from singularity_hpc.config import load_config
from singularity_hpc.ssh import SSH_EXIT_ERROR, Session, open_session
from singularity_hpc.state import check_poll_limit, record_action, sanitize_audit_options

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"
EXIT_SIGINT = 130

SESSION_ACTIONS: dict[str, Callable[[Session, argparse.Namespace], None]] = {
    "info": run_info,
    "jobs": run_jobs,
    "watch": run_watch,
    "show": run_show,
    "push": run_push,
    "submit": run_submit,
    "stop": run_stop,
    "pull": run_pull,
    "clean": run_clean,
}

logger = logging.getLogger("singularity_hpc")


def _common_parent() -> argparse.ArgumentParser:
    """Global options accepted both before and after the subcommand for clean permission rules."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--project",
        default=argparse.SUPPRESS,
        help="Remote project workspace name.",
    )
    common.add_argument(
        "--ssh-alias",
        default=argparse.SUPPRESS,
        help="SSH config alias (default: singularity).",
    )
    common.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Explicit TOML config path.",
    )
    return common


def _add_submit_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    parent: argparse.ArgumentParser,
) -> None:
    p_submit = sub.add_parser(
        "submit", parents=[parent], help="Submit a guarded non-interactive Slurm batch job."
    )
    p_submit.add_argument(
        "--name", required=True, help="Job name (letters, digits, '.', '_', '-')."
    )
    p_submit.add_argument("--cpus", type=int, required=True, help="Slurm CPUs (hardware threads).")
    p_submit.add_argument("--gpus", type=int, default=0, help="L40S GPUs to request (default: 0).")
    p_submit.add_argument("--mem", required=True, help="Memory request, e.g. 16G or 64G.")
    p_submit.add_argument("--time", required=True, help="Walltime, e.g. 02:00:00 or 1-00:00:00.")
    p_submit.add_argument("--workdir", default=None, help="Working directory relative to project.")
    p_submit.add_argument("--array", default=None, help="Slurm job array spec, e.g. 0-15%%2.")
    p_submit.add_argument("--after", action="append", help="Job ID dependency (afterok).")
    p_submit.add_argument("--env", action="append", help="Extra environment variable KEY=VALUE.")
    p_submit.add_argument(
        "--offline",
        action="store_true",
        help="Set HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1, TRANSFORMERS_OFFLINE=1, UV_OFFLINE=1.",
    )
    p_submit.add_argument(
        "--keep-env",
        action="store_true",
        help="Preserve login profile variables instead of unsetting conda/LD_LIBRARY_PATH.",
    )
    p_submit.add_argument(
        "--wait",
        action="store_true",
        help="Wait at the polling interval if QoS limits are currently full.",
    )
    p_submit.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the generated sbatch script to stdout without submitting.",
    )
    p_submit.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute inside the batch job, strictly preceded by '--'.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for all 10 basis actions."""
    common = _common_parent()
    parser = argparse.ArgumentParser(
        prog="singularity-hpc",
        parents=[common],
        description="Guarded CLI for IIT Gandhinagar's Singularity Slurm GPU cluster.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser(
        "doctor",
        parents=[common],
        help="Verify VPN, SSH config, host key, home privacy, and live QoS.",
    )
    p_info = sub.add_parser(
        "info",
        parents=[common],
        help="Show free L40S GPUs, CPUs, RAM, GPU release times, live QoS, and Lustre quota.",
    )
    p_info.add_argument(
        "--queue",
        action="store_true",
        help="Include per-job running GPU holders and pending queue details.",
    )

    p_jobs = sub.add_parser(
        "jobs", parents=[common], help="List active (and optionally finished) Slurm jobs."
    )
    p_jobs.add_argument("--finished", action="store_true", help="Include recent sacct jobs.")
    p_jobs.add_argument("--days", type=int, default=7, help="Days of sacct history (default: 7).")
    p_jobs.add_argument("--all", action="store_true", help="Show jobs across all projects.")

    p_watch = sub.add_parser(
        "watch", parents=[common], help="Follow active jobs at a safe polling interval."
    )
    p_watch.add_argument(
        "--stop-on-warning",
        action="store_true",
        help="Exit non-zero on any warning (stuck pending, failure, hang, or 3 poll failures).",
    )
    p_watch.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Polling interval in seconds (minimum 60, default from config: 180).",
    )
    p_watch.add_argument("--all", action="store_true", help="Watch jobs across all projects.")

    p_show = sub.add_parser(
        "show", parents=[common], help="List a folder or tail a text file in the project."
    )
    p_show.add_argument("path", nargs="?", default=None, help="Relative path inside the project.")
    p_show.add_argument("--lines", type=int, default=40, help="Lines to tail (default: 40).")

    p_push = sub.add_parser(
        "push", parents=[common], help="Copy committed code or filtered folder to Singularity."
    )
    p_push.add_argument("source", nargs="?", default=".", help="Local directory or file.")
    p_push.add_argument(
        "--mode",
        choices=("auto", "git", "sync"),
        default="auto",
        help="Transfer mode: git archive snapshot or filtered tar sync (default: auto).",
    )
    p_push.add_argument("--ref", default="HEAD", help="Git ref for git mode (default: HEAD).")
    p_push.add_argument("--to", default=None, help="Destination subpath inside the project.")
    p_push.add_argument(
        "--allow-unpushed",
        action="store_true",
        help="Allow pushing a local git commit not yet on a remote branch.",
    )
    p_push.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Suppress the warning about uncommitted local files in git mode.",
    )

    _add_submit_parser(sub, common)

    p_stop = sub.add_parser(
        "stop", parents=[common], help="Cancel one or more of your active Slurm jobs."
    )
    p_stop.add_argument("job_ids", nargs="+", help="Slurm job ID(s) to cancel.")
    p_stop.add_argument("--all", action="store_true", help="Allow cancelling jobs in any project.")

    p_pull = sub.add_parser(
        "pull", parents=[common], help="Pull files or folders locally with SHA-256 checks."
    )
    p_pull.add_argument("remote_path", help="Relative path inside the project workspace.")
    p_pull.add_argument("local_dest", nargs="?", default=None, help="Local destination path.")
    p_pull.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite differing local files after backing them up to local state.",
    )

    p_clean = sub.add_parser(
        "clean", parents=[common], help="Delete inside temp/, logs/, or one code/<ref> folder."
    )
    p_clean.add_argument("path", help="Relative path inside temp/, logs/, or code/<ref>.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, enforce guards, dispatch the action, and record the audit log."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    args = build_parser().parse_args(argv)

    try:
        config = load_config(
            config_file=getattr(args, "config", None),
            project=getattr(args, "project", None),
            ssh_alias=getattr(args, "ssh_alias", None),
        )
        options = sanitize_audit_options(vars(args), resolved_project=config.project)
        check_poll_limit(args.action, options, config.poll_seconds)
    except (ValueError, RuntimeError, FileNotFoundError, TypeError, OSError) as err:
        logger.error("%s", err)  # noqa: TRY400
        return 1

    started = time.monotonic()
    outcome = "failed"
    try:
        if args.action == "doctor":
            run_doctor(config, args)
        elif args.action == "submit" and args.dry_run:
            run_submit_dry_run(config, args)
        else:
            session = open_session(config)
            SESSION_ACTIONS[args.action](session, args)
        outcome = "succeeded"
    except KeyboardInterrupt:
        outcome = "interrupted"
        logger.info("interrupted")
        return EXIT_SIGINT
    except subprocess.TimeoutExpired as err:
        outcome = "failed:TimeoutExpired"
        logger.error("remote command timed out after %ss", err.timeout)  # noqa: TRY400
        return 1
    except subprocess.CalledProcessError as err:
        outcome = f"failed:CalledProcessError({err.returncode})"
        if err.returncode == SSH_EXIT_ERROR:
            logger.error(  # noqa: TRY400
                "SSH could not reach %r (exit 255); check IIT Gandhinagar campus network/VPN "
                "and run 'singularity-hpc doctor'",
                config.ssh_alias,
            )
        else:
            logger.error(  # noqa: TRY400
                "remote command failed with exit status %d (details above)",
                err.returncode,
            )
        return err.returncode
    except (ValueError, RuntimeError, FileNotFoundError, TypeError, OSError) as err:
        outcome = f"failed:{type(err).__name__}"
        logger.error("%s", err)  # noqa: TRY400
        return 1
    else:
        return 0
    finally:
        record_action(args.action, options, outcome, time.monotonic() - started)


if __name__ == "__main__":
    sys.exit(main())
