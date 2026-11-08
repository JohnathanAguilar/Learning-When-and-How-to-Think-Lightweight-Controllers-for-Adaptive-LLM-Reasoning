"""GSM8K loading and gold-answer parsing."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from egpc.utils.config import ROOT


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    gold: str
    gold_solution: str
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


def parse_gold(answer_field: str) -> str:
    """GSM8K answers end with '#### <number>'."""
    from egpc.selection.answer_extraction import normalize_number

    return normalize_number(answer_field.split("####")[-1])


def load_gsm8k(split: str = "test", name: str = "openai/gsm8k", config: str = "main",
               cache_dir: str = "data/raw") -> list[Problem]:
    from datasets import load_dataset

    ds = load_dataset(name, config, split=split, cache_dir=str(ROOT / cache_dir))
    return [
        Problem(id=f"{split}_{i:04d}", question=row["question"], gold=parse_gold(row["answer"]),
                gold_solution=row["answer"])
        for i, row in enumerate(ds)
    ]


def select(problems: list[Problem], limit: int | None, sample: str = "first", seed: int = 0,
           ids: list[str] | None = None) -> list[Problem]:
    """Optionally restrict to manifest `ids` (all must exist), then take `limit` first/random."""
    if ids is not None:
        by_id = {p.id: p for p in problems}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise KeyError(f"{len(missing)} manifest ids not in dataset, e.g. {missing[:3]}")
        problems = [by_id[i] for i in ids]
    if limit is None or limit >= len(problems):
        return list(problems)
    if sample == "random":
        return sorted(random.Random(seed).sample(problems, limit), key=lambda p: p.id)
    return problems[:limit]
