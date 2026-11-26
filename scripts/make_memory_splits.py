"""Write the Week 2 memory-pool manifests (train-only; immutable; leakage-checked before writing).

  math_memory   600 MATH-train problems, stratified level x subject (MATH-500 proportions x level weight,
                levels 4-5 upweighted so the memory has failures to learn from); excludes math_dev/math_dev2.
  gpqa_memory   every (GPQA main minus Diamond) + (extended minus main) question not in gpqa_dev.
  game24_memory 24.csv rows 600-799 + 1000-1099: the 300 puzzles nearest in difficulty to test rows 900-999.

Usage: python scripts/make_memory_splits.py
"""

from __future__ import annotations

import sys
from collections import Counter

from egpc.data.benchmarks import load_game24, load_gpqa_memory_pool
from egpc.data.leakage import check_disjoint, load_protected
from egpc.data.math_dataset import load_math500, load_math_train
from egpc.data.splits import SPLIT_DIR, largest_remainder, load_manifest, sample_ids, write_manifest
from egpc.utils.config import load_env_file

SEED = 20261126
N_MATH = 600
LEVEL_WEIGHT = {1: 0.5, 2: 0.75, 3: 1.0, 4: 1.5, 5: 2.0}
GAME24_ROWS = [*range(600, 800), *range(1000, 1100)]
NOTE = "Week 2 experience-memory pool (train only; disjoint from every dev and test manifest; leakage-checked)."


def math_ids(exclude: set[str]) -> list[str]:
    weighted = {k: c * LEVEL_WEIGHT[k[0]]
                for k, c in Counter((p.meta["level"], p.meta["subject"]) for p in load_math500()).items()}
    quotas = largest_remainder(weighted, N_MATH)
    return sample_ids(load_math_train(), N_MATH, SEED, stratum=lambda p: (p.meta["level"], p.meta["subject"]),
                      quotas=quotas, exclude=exclude)


def main() -> int:
    load_env_file()
    protected = load_protected()
    dev = lambda name: set(load_manifest(name)["ids"])  # noqa: E731
    jobs = {
        "math_memory": ("DigitalLearningGmbH/MATH-lighteval", load_math_train,
                        lambda: math_ids(dev("math_dev") | dev("math_dev2"))),
        "gpqa_memory": ("Idavidrein/gpqa ((main minus diamond) + (extended minus main)) minus gpqa_dev",
                        load_gpqa_memory_pool,
                        lambda: sorted(p.id for p in load_gpqa_memory_pool() if p.id not in dev("gpqa_dev"))),
        "game24_memory": ("tree-of-thought-llm 24.csv", load_game24,
                          lambda: [f"game24_{i:04d}" for i in GAME24_ROWS]),
    }
    for name, (dataset, loader, ids_fn) in jobs.items():
        if (SPLIT_DIR / f"{name}.json").exists():
            print("exists:", name)
            continue
        ids = ids_fn()
        by_id = {p.id: p for p in loader()}
        counts = check_disjoint([by_id[i] for i in ids], protected)       # raises on any overlap
        path = write_manifest(name, dataset=dataset, split="train", seed=SEED, ids=ids, note=NOTE)
        print(f"wrote {path} n={len(ids)} (checked against {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
