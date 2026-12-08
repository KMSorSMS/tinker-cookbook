"""Deterministic seeding and run-fingerprinting utilities for reproducible SFT and RL runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

_INT64_MAX = (1 << 63) - 1


def derive_seed(*parts: object) -> int:
    """Derive a stable positive signed 64-bit integer seed in ``[1, 2**63 - 1]``."""
    canonical = "/".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(canonical).digest()
    value = int.from_bytes(digest[:8], "little") & _INT64_MAX
    return value or 1


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs from ``seed``."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _collect_git_info(repo_dir: Path) -> dict[str, Any]:
    """Collect git SHA, branch, dirty status, and dirty diff hash without raising."""
    info: dict[str, Any] = {
        "sha": None,
        "branch": None,
        "dirty": None,
        "dirty_diff_sha256": None,
    }
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha.returncode != 0:
            return info
        info["sha"] = sha.stdout.strip() or None

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if branch.returncode == 0:
            info["branch"] = branch.stdout.strip() or None

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status.returncode == 0:
            is_dirty = bool(status.stdout.strip())
            info["dirty"] = is_dirty
            if is_dirty:
                diff = subprocess.run(
                    ["git", "diff", "HEAD"],
                    cwd=repo_dir,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                if diff.returncode == 0:
                    info["dirty_diff_sha256"] = hashlib.sha256(diff.stdout).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def write_run_fingerprint(
    log_path: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a reproducibility fingerprint JSON to ``<log_path>/run_fingerprint.json``.

    Captures repository revision/dirty state, software versions, hardware metadata,
    and caller-supplied run hyperparameters without ever raising on missing git
    or optional packages.
    """
    out_dir = Path(log_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "run_fingerprint.json"

    repo_root = Path(__file__).resolve().parents[2]
    try:
        from tinker_cookbook import __version__ as cookbook_version
    except Exception:
        cookbook_version = _package_version("tinker_cookbook")

    cuda_available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if cuda_available else 0
    device_name = (
        torch.cuda.get_device_name(0) if cuda_available and device_count > 0 else None
    )

    fingerprint: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "versions": {
            "tinker_cookbook": cookbook_version,
            "tinker": _package_version("tinker"),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "git": _collect_git_info(repo_root),
        "cuda": {
            "available": cuda_available,
            "version": torch.version.cuda,
            "device_count": device_count,
            "device_name": device_name,
        },
        "metadata": dict(extra_metadata) if extra_metadata is not None else {},
    }

    out_path.write_text(
        json.dumps(fingerprint, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return out_path
