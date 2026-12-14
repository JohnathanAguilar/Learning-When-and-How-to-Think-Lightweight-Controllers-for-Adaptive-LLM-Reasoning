"""MATH loaders. MATH train (lighteval mirror) for dev/memory; MATH-500 (subset of MATH test) for final eval only."""

from __future__ import annotations

from egpc.data.gsm8k import Problem
from egpc.selection.answer_extraction import _last_boxed
from egpc.utils.config import ROOT

MATH_TRAIN = "DigitalLearningGmbH/MATH-lighteval"
MATH_500 = "HuggingFaceH4/MATH-500"


def load_math_train(name: str = MATH_TRAIN, cache_dir: str = "data/raw") -> list[Problem]:
    from datasets import load_dataset

    ds = load_dataset(name, split="train", cache_dir=str(ROOT / cache_dir))
    out = []
    for i, row in enumerate(ds):
        gold = _last_boxed(row["solution"])
        level = row["level"].replace("Level ", "")
        if gold is None or not level.isdigit():
            continue  # a handful of items lack a boxed answer or have 'Level ?'
        out.append(Problem(id=f"mathtrain_{i:04d}", question=row["problem"], gold=gold.strip(),
                           gold_solution=row["solution"],
                           meta={"level": int(level), "subject": row["type"]}))
    return out


def load_math500(name: str = MATH_500, cache_dir: str = "data/raw") -> list[Problem]:
    from datasets import load_dataset

    ds = load_dataset(name, split="test", cache_dir=str(ROOT / cache_dir))
    return [Problem(id="math500:" + row["unique_id"].removesuffix(".json"), question=row["problem"],
                    gold=row["answer"].strip(), gold_solution=row["solution"],
                    meta={"level": int(row["level"]), "subject": row["subject"]})
            for row in ds]


def load_math_test_heldout(name: str = MATH_TRAIN, cache_dir: str = "data/raw") -> list[Problem]:
    """MATH test (lighteval mirror, 5,000) minus every MATH-500 problem (matched on normalized problem text).
    Source of the fresh held-out test set for the RL controller (MATH-500 itself was run pre-freeze: SEEN)."""
    from datasets import load_dataset

    from egpc.data.leakage import text_key

    m500 = {text_key(p.question) for p in load_math500(cache_dir=cache_dir)}
    ds = load_dataset(name, split="test", cache_dir=str(ROOT / cache_dir))
    out = []
    for i, row in enumerate(ds):
        gold = _last_boxed(row["solution"])
        level = row["level"].replace("Level ", "")
        if gold is None or not level.isdigit() or text_key(row["problem"]) in m500:
            continue
        out.append(Problem(id=f"mathtest_{i:04d}", question=row["problem"], gold=gold.strip(),
                           gold_solution=row["solution"], meta={"level": int(level), "subject": row["type"]}))
    return out
