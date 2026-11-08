"""Immutable split manifests (sample IDs are published; plan §4.3)."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Hashable, Iterable

from egpc.utils.config import ROOT

SPLIT_DIR = ROOT / "data" / "splits"


def largest_remainder(counts: dict[Hashable, int], n: int) -> dict[Hashable, int]:
    """Allocate n slots proportionally to counts (Hamilton method; deterministic tie-break by key)."""
    total = sum(counts.values())
    raw = {k: n * c / total for k, c in counts.items()}
    alloc = {k: int(v) for k, v in raw.items()}
    rest = n - sum(alloc.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - alloc[k]), str(k)))[:rest]:
        alloc[k] += 1
    return alloc


def sample_ids(items: Iterable, n: int, seed: int, *, key: Callable = lambda p: p.id,
               stratum: Callable | None = None, quotas: dict | None = None,
               exclude: set[str] = frozenset()) -> list[str]:
    """Seeded sample of n ids; if `stratum`+`quotas` given, draw quotas[s] from each stratum s."""
    pool = sorted((p for p in items if key(p) not in exclude), key=key)
    rng = random.Random(seed)
    if stratum is None:
        return sorted(key(p) for p in rng.sample(pool, n))
    groups = defaultdict(list)
    for p in pool:
        groups[stratum(p)].append(p)
    ids = []
    for s in sorted(quotas, key=str):
        if quotas[s] > len(groups[s]):
            raise ValueError(f"stratum {s!r}: need {quotas[s]}, have {len(groups[s])}")
        ids += [key(p) for p in rng.sample(groups[s], quotas[s])]
    if len(ids) != n:
        raise ValueError(f"quotas sum to {len(ids)}, expected {n}")
    return sorted(ids)


def manifest_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.suffix == ".json" and (p.is_absolute() or p.parent != Path(".")):
        return p if p.is_absolute() else ROOT / p
    return SPLIT_DIR / (p.stem + ".json")


def write_manifest(name: str, *, dataset: str, split: str, seed: int, ids: list[str], note: str = "",
                   directory: Path | None = None) -> Path:
    path = (directory or SPLIT_DIR) / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; manifests are immutable — make a new name instead")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "dataset": dataset, "split": split, "seed": seed,
                                "n": len(ids), "note": note,
                                "created": time.strftime("%Y-%m-%d"), "ids": ids}, indent=1))
    return path


def load_manifest(name_or_path: str | Path) -> dict:
    return json.loads(manifest_path(name_or_path).read_text())
