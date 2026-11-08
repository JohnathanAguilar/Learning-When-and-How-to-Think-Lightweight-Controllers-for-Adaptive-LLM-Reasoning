"""Deterministic seed helpers."""

from __future__ import annotations

import random
import zlib


def set_global_seed(seed: int) -> None:
    random.seed(seed)


def example_seed(base_seed: int, example_id: str) -> int:
    """Stable per-example seed so reruns of the same question use the same decoding seed."""
    return (base_seed * 1_000_003 + zlib.crc32(example_id.encode())) % (2**31 - 1)
