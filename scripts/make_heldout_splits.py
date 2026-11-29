"""Write the expanded final held-out manifests (CS269 plan §2.2, decided 2026-11-29). Write-once.

  math_heldout_1000  the frozen math_heldout (500) + 500 more from MATH test minus MATH-500, MATH-500 strata
  game24_heldout     unchanged (24.csv rows 1100-1199; already written by scripts/rl/make_rl_splits.py)
  compmath_heldout   AIME 2025 + 2026, HMMT Feb 2025 + 2026, AMC 2023 (every eligible problem)
  olympiad_heldout   OlympiadBench OE_TO_maths_en_COMP, single-answer / no-unit, 500 sampled by answer type
  countdown_heldout  Countdown, 200 x 3 numbers + 200 x 4 numbers, solvable, target != 24, unique

Eligibility: the gold answer must grade as correct against itself with the split's grader (checker sanity).
Leakage: exact id / normalized-text / number-multiset disjointness from every train, memory, calibration, dev,
seen-test and held-out manifest and from each other (egpc.data.leakage), plus a word-trigram Jaccard
near-duplicate screen of the math-type splits against all of MATH train, MATH-500, AIME 2024 and each other.
Near-duplicates are removed before sampling. Nothing here runs a model. Writes data/splits/heldout_audit.json.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict

from egpc.data.benchmarks import (COMPMATH_SOURCES, COUNTDOWN_SOURCE, OLYMPIAD_SOURCE, countdown_solvable,
                                  load_aime2024, load_compmath, load_countdown, load_game24, load_olympiadbench)
from egpc.data.leakage import check_disjoint, load_protected
from egpc.data.math_dataset import load_math500, load_math_test_heldout, load_math_train
from egpc.data.splits import SPLIT_DIR, largest_remainder, load_manifest, sample_ids, write_manifest
from egpc.selection.math_grader import CountdownGrader, MathGrader
from egpc.utils.config import load_env_file

SEED = 20261129
JACCARD = 0.5
N_MATH_NEW, N_OLYMPIAD, N_COUNTDOWN_PER_SIZE = 500, 500, 200
COMPARE_KEYS = ("math", "math_dev2", "gpqa_dev", "game24_dev", "math_memory", "gpqa_memory", "game24_memory",
                "math_rl_train", "math_rl_cal", "game24_rl_train", "game24_rl_cal", "math_rl_train_xl",
                "game24_rl_train_xl", "math500", "aime2024", "game24", "gpqa", "math_heldout", "game24_heldout")


def trigrams(text: str) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


def family(pid: str) -> str:
    pre = pid.split("_")[0]
    return "compmath" if pre in COMPMATH_SOURCES else pre


class NearDup:
    """Inverted trigram index; flags a query whose Jaccard with any indexed text is >= JACCARD.
    Very common trigrams (in > MAX_DF texts) are used for the Jaccard but not for candidate generation."""
    MAX_DF = 300

    def __init__(self, items):
        self.grams, self.index = {}, defaultdict(set)
        for pid, text in items:
            g = trigrams(text)
            self.grams[pid] = g
            for x in g:
                self.index[x].add(pid)

    def match(self, text: str, skip: str | None = None, exclude_family: str | None = None):
        g = trigrams(text)
        if not g:
            return None
        cand = Counter(pid for x in g if len(self.index.get(x, ())) <= self.MAX_DF for pid in self.index.get(x, ())
                       if pid != skip and (exclude_family is None or family(pid) != exclude_family))
        best = None
        for pid, inter in cand.most_common(20):
            j = inter / len(g | self.grams[pid])
            if j >= JACCARD and (best is None or j > best[1]):
                best = (pid, round(j, 3))
        return best


def gold_ok(grader, p) -> bool:
    try:
        return bool(grader.grade(p.gold, p.gold)[0])
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    load_env_file()
    audit = {"created": time.strftime("%Y-%m-%d"), "seed": SEED, "jaccard_threshold": JACCARD,
             "sources": {"compmath": {k: f"{v[0]}@{v[1]}" for k, v in COMPMATH_SOURCES.items()},
                         "olympiad": f"{OLYMPIAD_SOURCE[0]}/{OLYMPIAD_SOURCE[2]}@{OLYMPIAD_SOURCE[1]}",
                         "countdown": f"{COUNTDOWN_SOURCE[0]}@{COUNTDOWN_SOURCE[1]}",
                         "math": "DigitalLearningGmbH/MATH-lighteval (test) minus MATH-500"},
             "splits": {}}
    mg = MathGrader()

    # Reference corpus for the near-duplicate screen (MATH train in full is wider than the used splits).
    ref = [*load_math_train(), *load_math500(), *load_aime2024()]
    comp, oly, test_pool = load_compmath(), load_olympiadbench(), load_math_test_heldout()
    nd_ref = NearDup((p.id, p.question) for p in ref)
    nd_cross = NearDup((p.id, p.question) for p in [*comp, *oly, *test_pool])

    def screen(probs, name):
        """Drop items near-duplicating the reference corpus or another held-out family (duplicates inside one
        family stay in the held-out side, so they cannot leak)."""
        kept, dropped = [], []
        for p in probs:
            hit = nd_ref.match(p.question) or nd_cross.match(p.question, skip=p.id, exclude_family=family(p.id))
            if hit:
                dropped.append({"id": p.id, "match": hit[0], "jaccard": hit[1]})
            else:
                kept.append(p)
        print(f"{name}: near-duplicates removed {len(dropped)}", dropped[:5])
        return kept, dropped

    out = {}
    # ---- MATH: frozen 500 + 500 new, MATH-500 strata
    old = load_manifest("math_heldout")["ids"]
    by_id = {p.id: p for p in test_pool}
    old_flags = [{"id": i, "match": h[0], "jaccard": h[1]} for i in old if (h := nd_ref.match(by_id[i].question))]
    pool = [p for p in test_pool if p.id not in set(old) and gold_ok(mg, p)]
    pool, math_drop = screen(pool, "math (new 500 pool)")
    target = Counter((p.meta["level"], p.meta["subject"]) for p in load_math500())
    q = largest_remainder(dict(target), N_MATH_NEW)
    new = sample_ids(pool, N_MATH_NEW, SEED, stratum=lambda p: (p.meta["level"], p.meta["subject"]), quotas=q)
    out["math_heldout_1000"] = ("DigitalLearningGmbH/MATH-lighteval (test) minus MATH-500", sorted(old + new),
                                "Final held-out MATH (1,000): the frozen math_heldout 500 + 500 new from the unused "
                                "MATH test pool (MATH-500 strata, near-duplicate screened). Never run before the "
                                "final eval.", [*test_pool])
    audit["splits"]["math_heldout_1000"] = {"n_old": len(old), "n_new": len(new), "pool_after_screen": len(pool),
                                            "near_dup_removed_from_pool": math_drop,
                                            "frozen_500_near_dup_flags_vs_math_train": old_flags}
    print(f"frozen math_heldout 500: {len(old_flags)} near-dup flags vs MATH train (kept: manifest is frozen)",
          old_flags[:5])

    # ---- competition math: everything eligible
    c_ok = [p for p in comp if gold_ok(mg, p)]
    c_keep, c_drop = screen(c_ok, "compmath")
    out["compmath_heldout"] = ("AIME 2025/2026, HMMT Feb 2025/2026 (MathArena), AMC 2023 (math-ai/amc23)",
                               sorted(p.id for p in c_keep),
                               "Final held-out competition math (all eligible problems). Transfer/OOD. "
                               "Never run before the final eval.", c_keep)
    audit["splits"]["compmath_heldout"] = {"n_source": len(comp), "gold_check_failed": sorted(
        p.id for p in comp if p not in c_ok), "near_dup_removed": c_drop,
        "by_contest": dict(Counter(p.meta["contest"] for p in c_keep))}

    # ---- OlympiadBench: 500 by answer type
    o_ok = [p for p in oly if gold_ok(mg, p)]
    o_keep, o_drop = screen(o_ok, "olympiad")
    n_o = min(N_OLYMPIAD, len(o_keep))
    oq = largest_remainder(dict(Counter(p.meta["answer_type"] for p in o_keep)), n_o)
    o_ids = sample_ids(o_keep, n_o, SEED + 1, stratum=lambda p: p.meta["answer_type"], quotas=oq)
    out["olympiad_heldout"] = (f"{OLYMPIAD_SOURCE[0]} {OLYMPIAD_SOURCE[2]}", o_ids,
                               "Final held-out OlympiadBench math (text-only, English, open-ended, single answer, no "
                               "unit; sampled by answer type). Transfer/OOD. Never run before the final eval.",
                               [p for p in o_keep if p.id in set(o_ids)])
    audit["splits"]["olympiad_heldout"] = {"n_eligible": len(oly), "gold_check_failed": sorted(
        p.id for p in oly if p not in o_ok), "near_dup_removed": o_drop, "answer_type_quotas": oq}

    # ---- Countdown: 200 x 3 numbers + 200 x 4 numbers
    cd = load_countdown()
    g24 = {" ".join(sorted(r.meta["numbers"].split(), key=int)) for r in load_game24()}
    rng = random.Random(SEED + 2)
    order = list(range(len(cd)))
    rng.shuffle(order)
    picked, seen, skipped = {3: [], 4: []}, set(), Counter()
    cg = CountdownGrader()
    for i in order:
        p = cd[i]
        k = p.meta["n_numbers"]
        if k not in picked or len(picked[k]) >= N_COUNTDOWN_PER_SIZE:
            if all(len(v) >= N_COUNTDOWN_PER_SIZE for v in picked.values()):
                break
            continue
        nums = [int(x) for x in p.meta["numbers"].split()]
        key = (tuple(sorted(nums)), p.meta["target"])
        if p.meta["target"] == 24:
            skipped["target_24"] += 1
        elif " ".join(map(str, sorted(nums))) in g24:
            skipped["game24_multiset"] += 1
        elif key in seen:
            skipped["duplicate"] += 1
        elif not countdown_solvable(nums, p.meta["target"]):
            skipped["unsolvable"] += 1
        else:
            seen.add(key)
            picked[k].append(p)
    assert cg.grade("1+1", "1 1 | 2")[0]
    cd_keep = picked[3] + picked[4]
    out["countdown_heldout"] = (f"{COUNTDOWN_SOURCE[0]}", sorted(p.id for p in cd_keep),
                                "Final held-out Countdown: 200 x 3 numbers + 200 x 4 numbers, solvable (exhaustive "
                                "check), target != 24, no Game24 multiset, unique. OOD sibling of Game24. Never run "
                                "before the final eval.", cd_keep)
    audit["splits"]["countdown_heldout"] = {"by_size": {k: len(v) for k, v in picked.items()},
                                            "skipped": dict(skipped)}

    # ---- exact leakage vs every protected / train / memory / cal manifest and each other
    protected = load_protected(keys_=COMPARE_KEYS)
    protected.pop("math_heldout")                     # superset relation with math_heldout_1000 is intended
    sets = {name: (v[3] if name != "math_heldout_1000" else [by_id[i] for i in v[1]]) for name, v in out.items()}
    for name, probs in sets.items():
        others = {k: v for k, v in sets.items() if k != name}
        print(name, "disjoint:", check_disjoint(probs, {**protected, **others}))
    audit["exact_disjoint_checked_against"] = sorted([*protected, *sets])

    for name, (dataset, ids, note, _) in out.items():
        if (SPLIT_DIR / f"{name}.json").exists():
            print("exists:", name)
            continue
        print("wrote", write_manifest(name, dataset=dataset, split="test", seed=SEED, ids=ids, note=note), len(ids))
    (SPLIT_DIR / "heldout_audit.json").write_text(json.dumps(audit, indent=1))
    print("wrote", SPLIT_DIR / "heldout_audit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
