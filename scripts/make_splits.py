"""Create the immutable dev / seen-test split manifests in data/splits/ (run once).

  gsm8k_dev.json        150 GSM8K train ids (dev; excluded from the memory pool)
  math_dev.json         150 MATH train ids, stratified by level x subject to match MATH-500
  gsm8k_test_seen.json  GSM8K test ids already seen by the 2026-11-03 B0a smoke run
"""

from __future__ import annotations

import sys
from collections import Counter

from egpc.data.gsm8k import load_gsm8k
from egpc.data.math_dataset import load_math500, load_math_train
from egpc.data.splits import SPLIT_DIR, largest_remainder, sample_ids, write_manifest

SEED = 20261108
N_DEV = 150


def main() -> int:
    made = []
    if not (SPLIT_DIR / "gsm8k_dev.json").exists():
        ids = sample_ids(load_gsm8k("train"), N_DEV, SEED)
        made.append(write_manifest("gsm8k_dev", dataset="openai/gsm8k", split="train", seed=SEED, ids=ids,
                                   note="Dev/tuning set; never used as memory."))
    if not (SPLIT_DIR / "math_dev.json").exists():
        target = Counter((p.meta["level"], p.meta["subject"]) for p in load_math500())
        quotas = largest_remainder(target, N_DEV)
        ids = sample_ids(load_math_train(), N_DEV, SEED,
                         stratum=lambda p: (p.meta["level"], p.meta["subject"]), quotas=quotas)
        made.append(write_manifest("math_dev", dataset="DigitalLearningGmbH/MATH-lighteval", split="train",
                                   seed=SEED, ids=ids,
                                   note="Dev set from MATH train, stratified (level x subject) to MATH-500 "
                                        "proportions. MATH-500 itself only read for its label counts."))
    if not (SPLIT_DIR / "gsm8k_test_seen.json").exists():
        made.append(write_manifest("gsm8k_test_seen", dataset="openai/gsm8k", split="test", seed=0,
                                   ids=[f"test_{i:04d}" for i in range(50)],
                                   note="Seen by B0a smoke run 2026-11-03 (first 50 test items). "
                                        "Exclude from or disclose in final evaluation."))
    for m in made:
        print("wrote", m)
    if not made:
        print("all manifests already exist (immutable); nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
