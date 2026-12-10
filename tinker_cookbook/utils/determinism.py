"""Deterministic seeding and run-fingerprinting utilities for reproducible SFT and RL runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import random
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

_INT64_MAX = (1 << 63) - 1
_URL_CRED_RE = re.compile(r"(https?://)([^/@\s]+@)")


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


def fetch_server_config(
    base_url: str | None,
    *,
    api_key: str | None = None,
    timeout_s: float = 3.0,
) -> dict[str, Any] | None:
    """Best-effort fetch of Miles/Tinker server configuration from ``GET /api/v1/server_config``.

    Returns ``None`` when ``base_url`` is unset; returns a structured
    ``{"available": False, ...}`` stub if the server is unreachable or does not
    expose the endpoint, so run startup never fails against older servers.
    """
    if not base_url:
        return None
    safe_base_url = _URL_CRED_RE.sub(r"\1***@", base_url)
    url = f"{base_url.rstrip('/')}/api/v1/server_config"
    headers = {"Accept": "application/json"}
    resolved_key = api_key if api_key is not None else os.environ.get("TINKER_API_KEY")
    if resolved_key:
        headers["X-API-Key"] = resolved_key
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        return {
            "available": False,
            "base_url": safe_base_url,
            "error": f"unexpected response type: {type(data).__name__}",
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        logger.debug("Could not fetch server_config from %s: %s", safe_base_url, exc)
        return {
            "available": False,
            "base_url": safe_base_url,
            "error": f"{type(exc).__name__}: {exc}",
        }


def write_run_fingerprint(
    log_path: str | Path,
    extra_metadata: dict[str, Any] | None = None,
    *,
    base_url: str | None = None,
    server_config: dict[str, Any] | None = None,
    server_timeout_s: float = 3.0,
) -> Path:
    """Write a reproducibility fingerprint JSON to ``<log_path>/run_fingerprint.json``.

    Captures repository revision/dirty state, software versions, hardware metadata,
    caller-supplied run hyperparameters, and (when ``base_url`` or ``server_config``
    is provided) the Miles/Tinker server configuration snapshot without ever raising
    on missing git, optional packages, or older servers.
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

    resolved_server = (
        dict(server_config)
        if server_config is not None
        else fetch_server_config(base_url, timeout_s=server_timeout_s)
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
    if resolved_server is not None:
        fingerprint["server"] = resolved_server

    out_path.write_text(
        json.dumps(fingerprint, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return out_path
