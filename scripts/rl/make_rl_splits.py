"""Write the RL controller manifests (write-once; data/splits/). Run once; re-running skips existing files.

Training / calibration (split "train"):
- math_rl_train (800), math_rl_cal (100): MATH train minus math_dev / math_dev2, stratified to MATH-500's
  level x subject proportions. (The memory pool math_memory MAY appear: memory is no longer used.)
- game24_rl_train (300), game24_rl_cal (50): 24.csv rows 400-799, 1000-1099, 1200-1361. NOTE: 24.csv already
  contains every solvable 4-number puzzle over 1..13 (1,362 multisets), so "generated" Game24 puzzles in that
  range are 24.csv rows; training uses rows outside dev (800-899), test (900-999) and held-out (1100-1199).
Fresh held-out test (split "test"; never run before the final eval):
- math_heldout (500): MATH test minus MATH-500 (text-matched), stratified like MATH-500.
- game24_heldout (100): 24.csv rows 1100-1199. Harder than the seen test slice 900-999 (mean human solve
  rate 75.0% vs 85.9%); the comparison is printed and must be reported.
Every manifest is checked disjoint (id, normalized text, Game24 multiset) from the protected sets and each other.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter

from egpc.data.benchmarks import load_game24
from egpc.data.leakage import check_disjoint, load_protected
from egpc.data.math_dataset import load_math500, load_math_test_heldout, load_math_train
from egpc.data.splits import SPLIT_DIR, largest_remainder, load_manifest, sample_ids, write_manifest
from egpc.utils.config import ROOT, load_env_file

SEED = 20261127
GAME24_TRAIN_ROWS = [*range(400, 800), *range(1000, 1100), *range(1200, 1362)]
GAME24_HELDOUT_ROWS = range(1100, 1200)


def stratum(p):
    return (p.meta["level"], p.meta["subject"])


def quotas_like_math500(pool, n):
    target = Counter(stratum(p) for p in load_math500())
    q = largest_remainder(dict(target), n)
    have = Counter(stratum(p) for p in pool)
    short = {s: (q[s], have[s]) for s in q if q[s] > have[s]}
    if short:
        raise ValueError(f"strata too small: {short}")
    return q


def main() -> int:
    load_env_file()
    out = {}
    # ---- MATH train / cal
    dev = set(load_manifest("math_dev")["ids"]) | set(load_manifest("math_dev2")["ids"])
    train_pool = [p for p in load_math_train() if p.id not in dev]
    train_ids = sample_ids(train_pool, 800, SEED, stratum=stratum, quotas=quotas_like_math500(train_pool, 800))
    rest = [p for p in train_pool if p.id not in set(train_ids)]
    cal_ids = sample_ids(rest, 100, SEED + 1, stratum=stratum, quotas=quotas_like_math500(rest, 100))
    out["math_rl_train"] = ("DigitalLearningGmbH/MATH-lighteval (train)", "train", train_ids,
                            "RL controller training questions; MATH train minus math_dev/math_dev2, MATH-500 strata.")
    out["math_rl_cal"] = ("DigitalLearningGmbH/MATH-lighteval (train)", "train", cal_ids,
                          "RL calibration (lambda / checkpoint selection); disjoint from math_rl_train.")
    # ---- MATH held-out
    test_pool = load_math_test_heldout()
    held = sample_ids(test_pool, 500, SEED + 2, stratum=stratum, quotas=quotas_like_math500(test_pool, 500))
    out["math_heldout"] = ("DigitalLearningGmbH/MATH-lighteval (test) minus MATH-500", "test", held,
                           "Fresh held-out final test (never run before the final eval).")
    # ---- Game24
    g24 = load_game24()
    import random
    rows = list(GAME24_TRAIN_ROWS)
    random.Random(SEED).shuffle(rows)
    out["game24_rl_train"] = ("tree-of-thought-llm 24.csv", "train", sorted(g24[i].id for i in rows[:300]),
                              "RL training puzzles: rows 400-799, 1000-1099, 1200-1361.")
    out["game24_rl_cal"] = ("tree-of-thought-llm 24.csv", "train", sorted(g24[i].id for i in rows[300:350]),
                            "RL calibration puzzles (same pool, disjoint from game24_rl_train).")
    out["game24_heldout"] = ("tree-of-thought-llm 24.csv", "test", [g24[i].id for i in GAME24_HELDOUT_ROWS],
                             "Fresh held-out final test: rows 1100-1199 (harder than seen test 900-999).")
    with open(ROOT / "data/raw/game24/24.csv") as f:
        rates = [float(r["Solved rate"].rstrip("%")) for r in csv.DictReader(f)]
    print(f"Game24 mean human solve rate: held-out 1100-1199 {sum(rates[1100:1200]) / 100:.1f}% | "
          f"seen test 900-999 {sum(rates[900:1000]) / 100:.1f}% | dev 800-899 {sum(rates[800:900]) / 100:.1f}%")

    # ---- leakage: every new manifest vs protected sets and vs each other
    by_id = {p.id: p for p in [*train_pool, *test_pool, *g24]}
    protected = load_protected(keys_=("math", "math_dev2", "math500", "aime2024", "game24_dev", "game24"))
    sets = {name: [by_id[i] for i in ids] for name, (_, _, ids, _) in out.items()}
    for name, probs in sets.items():
        others = {k: v for k, v in sets.items() if k != name}
        print(name, check_disjoint(probs, {**protected, **others}))
    for name, (dataset, split, ids, note) in out.items():
        if (SPLIT_DIR / f"{name}.json").exists():
            print("exists:", name)
            continue
        print("wrote", write_manifest(name, dataset=dataset, split=split, seed=SEED, ids=ids, note=note), len(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
