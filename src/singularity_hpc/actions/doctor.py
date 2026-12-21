# Copyright 2026 Devansh Lodha. MIT License.
"""The `doctor` action: read-only local and cluster setup verification."""

from __future__ import annotations

import logging
import shlex
import subprocess
from typing import TYPE_CHECKING

from singularity_hpc.queries import fetch_lustre_quota, fetch_qos
from singularity_hpc.slurm import format_slurm_time
from singularity_hpc.ssh import SSH_BASE_OPTIONS, open_session, require_binary

if TYPE_CHECKING:
    import argparse

    from singularity_hpc.config import ClusterConfig

logger = logging.getLogger(__name__)


def _check_ssh_config(config: ClusterConfig) -> bool:
    ssh_bin = require_binary("ssh")
    result = subprocess.run(  # noqa: S603
        [ssh_bin, "-G", config.ssh_alias],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.error("[FAIL] ssh -G %s failed: %s", config.ssh_alias, result.stderr.strip())
        return False
    resolved: dict[str, str] = {}
    for line in result.stdout.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:  # noqa: PLR2004
            resolved[parts[0].lower()] = parts[1].strip()
    hostname = resolved.get("hostname", "")
    port = resolved.get("port", "")
    if hostname == config.host and port == str(config.port):
        logger.info("[OK]   ~/.ssh/config resolves %r -> %s:%s", config.ssh_alias, hostname, port)
        return True
    logger.warning(
        "[WARN] ssh alias %r resolves to %s:%s (expected %s:%s); check assets/ssh-config.txt",
        config.ssh_alias,
        hostname or "unset",
        port or "22",
        config.host,
        config.port,
    )
    return True


def _check_host_key(config: ClusterConfig) -> bool:
    keyscan = require_binary("ssh-keyscan")
    keygen = require_binary("ssh-keygen")
    scan = subprocess.run(  # noqa: S603
        [keyscan, "-T", "10", "-p", str(config.port), "-t", "ed25519", config.host],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if scan.returncode != 0 or not scan.stdout.strip():
        logger.error(
            "[FAIL] cannot reach %s:%d (connect to IITGN campus network or VPN)",
            config.host,
            config.port,
        )
        return False
    fp = subprocess.run(  # noqa: S603
        [keygen, "-lf", "-"],
        input=scan.stdout,
        check=False,
        capture_output=True,
        text=True,
    )
    if config.host_key_sha256 in fp.stdout:
        logger.info("[OK]   ED25519 host key matches %s", config.host_key_sha256)
        return True
    logger.warning(
        "[WARN] host key fingerprint differs from pinned value:\n  got: %s\n  expected: %s",
        fp.stdout.strip(),
        config.host_key_sha256,
    )
    return True


def run_doctor(config: ClusterConfig, _args: argparse.Namespace) -> None:
    """Verify SSH setup, VPN reachability, home privacy, live QoS, quota, and `uv` presence.

    Raises:
        RuntimeError: If a critical prerequisite (SSH config, VPN reachability, or key auth) fails.
    """
    ok = True
    ok &= _check_ssh_config(config)
    ok &= _check_host_key(config)
    if not ok:
        msg = "doctor found blocking connectivity or SSH configuration issues above"
        raise RuntimeError(msg)

    try:
        session = open_session(config)
    except subprocess.CalledProcessError as err:
        logger.exception(
            "[FAIL] non-interactive key login failed for alias %r (exit %d); "
            "run 'ssh-copy-id -i ~/.ssh/id_ed25519.pub %s'",
            config.ssh_alias,
            err.returncode,
            config.ssh_alias,
        )
        msg = "SSH key authentication failed"
        raise RuntimeError(msg) from err

    logger.info(
        "[OK]   key authentication succeeded; managed project root: %s",
        session.layout.project_dir,
    )

    ssh_bin = require_binary("ssh")
    probe = subprocess.run(  # noqa: S603
        [
            ssh_bin,
            *SSH_BASE_OPTIONS,
            config.ssh_alias,
            "bash -c "
            + shlex.quote(
                f'stat -c "%a" "$HOME"; '
                f"[ -x {shlex.quote(session.layout.bin_dir + '/uv')} ] && echo UV_OK || echo UV_NO"
            ),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    probe_lines = probe.stdout.strip().splitlines()
    home_mode = probe_lines[0].strip() if probe_lines else ""
    uv_status = probe_lines[1].strip() if len(probe_lines) > 1 else "UV_NO"

    if home_mode == "700":
        logger.info("[OK]   home directory permissions are private (700)")
    else:
        logger.warning(
            "[WARN] home directory permissions are %s (recommended: chmod 700 ~)",
            home_mode or "unknown",
        )

    if uv_status == "UV_OK":
        logger.info("[OK]   shared uv binary installed at %s/uv", session.layout.bin_dir)
    else:
        logger.info(
            "[INFO] shared uv binary not yet installed; see references/workflows.md "
            "(copy verified Linux uv binary from laptop)"
        )

    qos = fetch_qos(session)
    wall = (
        format_slurm_time(qos.max_wall_seconds) if qos.max_wall_seconds is not None else "unlimited"
    )
    min_gpu_note = f", min {qos.min_gpus} GPU/job" if qos.min_gpus > 0 else ""
    flags_note = " [DenyOnLimit]" if qos.deny_on_limit else ""
    logger.info(
        "[OK]   Slurm QoS %s (account %s): max %s CPUs, %s GPUs%s, walltime %s%s",
        qos.name,
        qos.account,
        qos.max_cpus if qos.max_cpus is not None else "unlimited",
        qos.max_gpus if qos.max_gpus is not None else "unlimited",
        min_gpu_note,
        wall,
        flags_note,
    )

    quota = fetch_lustre_quota(session)
    if quota is not None:
        pct = (quota.used_gib / config.quota_gib) * 100.0
        logger.info(
            "[OK]   Lustre usage: %.2f GiB / %.0f GiB soft limit (%.1f%%, %d files)",
            quota.used_gib,
            config.quota_gib,
            pct,
            quota.files,
        )
    else:
        logger.warning("[WARN] lfs quota unavailable on login node")
