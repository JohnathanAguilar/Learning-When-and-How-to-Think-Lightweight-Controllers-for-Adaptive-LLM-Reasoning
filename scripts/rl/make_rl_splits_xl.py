"""Larger RL training pools (write-once; data/splits/). Re-running skips existing manifests.

- math_rl_train_xl (2,400): math_rl_train (800) + math_memory (600, levels 4-5 upweighted; memory is archived) +
  a MATH-500-stratified fill from the rest of MATH train. Excludes math_dev, math_dev2 and math_rl_cal.
- game24_rl_train_xl: game24_rl_train (300) + every other row of the RL training range (400-799, 1000-1099,
  1200-1361; this includes game24_memory 600-799 + 1000-1099) except game24_rl_cal (which holds 19 memory puzzles). Rows 0-399 (easiest,
  excluded by the original split) stay out.
Calibration (math_rl_cal, game24_rl_cal) and held-out manifests are unchanged, and every new manifest is
checked disjoint (id, normalized text, Game24 multiset) from them and from every protected dev / test set.
"""

from __future__ import annotations

import sys

from egpc.data.benchmarks import load_game24
from egpc.data.leakage import check_disjoint, load_protected
from egpc.data.math_dataset import load_math_test_heldout, load_math_train
from egpc.data.splits import SPLIT_DIR, load_manifest, sample_ids, write_manifest
from egpc.utils.config import load_env_file

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from make_rl_splits import GAME24_TRAIN_ROWS, quotas_like_math500, stratum  # noqa: E402

SEED = 20261128
MATH_XL = 2400


def ids(name: str) -> set[str]:
    return set(load_manifest(name)["ids"])


def main() -> int:
    load_env_file()
    out = {}
    # ---- MATH
    excluded = ids("math_dev") | ids("math_dev2") | ids("math_rl_cal")
    math_train = load_math_train()
    by_id = {p.id: p for p in math_train}
    base = sorted((ids("math_rl_train") | ids("math_memory")) - excluded)
    rest = [p for p in math_train if p.id not in excluded and p.id not in set(base)]
    n_fill = MATH_XL - len(base)
    fill = sample_ids(rest, n_fill, SEED, stratum=stratum, quotas=quotas_like_math500(rest, n_fill))
    math_xl = sorted(set(base) | set(fill))
    assert len(math_xl) == MATH_XL, len(math_xl)
    out["math_rl_train_xl"] = ("DigitalLearningGmbH/MATH-lighteval (train)", "train", math_xl,
                               f"RL training, larger pool: math_rl_train + math_memory ({len(base)} unique) + "
                               f"{n_fill} MATH-500-stratified fill; excludes math_dev/math_dev2/math_rl_cal.")
    # ---- Game24
    g24 = load_game24()
    g_excluded = ids("game24_rl_cal") | ids("game24_dev") | ids("game24_test") | ids("game24_heldout")
    g_xl = sorted({g24[i].id for i in GAME24_TRAIN_ROWS} - g_excluded)
    # 19 game24_memory puzzles were drawn into game24_rl_cal by make_rl_splits.py; calibration wins, they stay out
    assert ids("game24_rl_train") <= set(g_xl) and (ids("game24_memory") - g_excluded) <= set(g_xl)
    out["game24_rl_train_xl"] = ("tree-of-thought-llm 24.csv", "train", g_xl,
                                 "RL training, larger pool: all rows 400-799, 1000-1099, 1200-1361 except "
                                 "game24_rl_cal (includes game24_rl_train and game24_memory minus the 19 memory puzzles in game24_rl_cal).")
    # ---- leakage vs protected + calibration + held-out
    lookup = {**by_id, **{p.id: p for p in g24}, **{p.id: p for p in load_math_test_heldout()}}
    protected = load_protected(keys_=("math", "math_dev2", "math500", "aime2024", "game24_dev", "game24"))
    extra = {n: [lookup[i] for i in load_manifest(n)["ids"]]
             for n in ("math_rl_cal", "game24_rl_cal", "math_heldout", "game24_heldout")}
    for name, (_, _, id_list, _) in out.items():
        res = check_disjoint([lookup[i] for i in id_list], {**protected, **extra})
        print(name, len(id_list), res)
    for name, (dataset, split, id_list, note) in out.items():
        if (SPLIT_DIR / f"{name}.json").exists():
            print("exists:", name)
            continue
        print("wrote", write_manifest(name, dataset=dataset, split=split, seed=SEED, ids=id_list, note=note),
              len(id_list))
    return 0


if __name__ == "__main__":
    sys.exit(main())
