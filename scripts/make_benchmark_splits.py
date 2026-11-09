"""Write 'seen' manifests for test benchmarks run before the freeze (MATH-500, AIME 2024, Game24, GPQA).

Immutable like all manifests. GPQA is skipped (with a message) if the gated dataset isn't accessible.
"""

from __future__ import annotations

import sys

from egpc.data.benchmarks import (GAME24_DEV, GAME24_TEST, load_aime2024, load_game24, load_gpqa_diamond,
                                  load_gpqa_main_dev)
from egpc.data.splits import sample_ids
from egpc.data.math_dataset import load_math500
from egpc.data.splits import SPLIT_DIR, write_manifest
from egpc.utils.config import load_env_file

NOTE = "Exploratory pre-freeze benchmark run (2026-11-08); logged as SEEN; no tuning on these results."


def main() -> int:
    load_env_file()
    jobs = {
        "math500_seen": ("HuggingFaceH4/MATH-500", lambda: [p.id for p in load_math500()]),
        "aime2024_seen": ("HuggingFaceH4/aime_2024", lambda: [p.id for p in load_aime2024()]),
        "game24_test": ("tree-of-thought-llm 24.csv", lambda: [p.id for p in load_game24()][GAME24_TEST.start:GAME24_TEST.stop]),
        "gpqa_diamond_seen": ("Idavidrein/gpqa (gpqa_diamond)", lambda: [p.id for p in load_gpqa_diamond()]),
    }
    dev_jobs = {
        "gpqa_dev": ("Idavidrein/gpqa (gpqa_main minus diamond)",
                     lambda: sample_ids(load_gpqa_main_dev(), 100, seed=20261108)),
        "game24_dev": ("tree-of-thought-llm 24.csv", lambda: [p.id for p in load_game24()][GAME24_DEV.start:GAME24_DEV.stop]),
    }
    for name, (dataset, ids_fn) in dev_jobs.items():
        if (SPLIT_DIR / f"{name}.json").exists():
            print("exists:", name)
            continue
        ids = ids_fn()
        print("wrote", write_manifest(name, dataset=dataset, split="train", seed=20261108, ids=ids,
                                      note="Dev set for pre-freeze choices; disjoint from the test manifest."), len(ids))
    for name, (dataset, ids_fn) in jobs.items():
        if (SPLIT_DIR / f"{name}.json").exists():
            print("exists:", name)
            continue
        try:
            ids = ids_fn()
        except Exception as exc:  # noqa: BLE001 - gated dataset without access
            print(f"skipped {name}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        print("wrote", write_manifest(name, dataset=dataset, split="test", seed=0, ids=ids, note=NOTE), len(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
