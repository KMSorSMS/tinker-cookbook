"""Deterministic seeding utilities for reproducible SFT and RL runs."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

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
