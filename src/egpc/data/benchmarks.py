"""Extra evaluation benchmarks: AIME 2024, Game of 24, GPQA Diamond.

Task-specific instructions live in the problem text so every method can share one prompt template
(prompts/baselines/standard_cot.txt, which asks for the final answer in \\boxed{}).
"""

from __future__ import annotations

import csv
import random

from egpc.data.gsm8k import Problem
from egpc.utils.config import ROOT

GAME24_CSV = "data/raw/game24/24.csv"     # princeton-nlp/tree-of-thought-llm src/tot/data/24/24.csv
GAME24_TEST = range(900, 1000)             # standard ToT test slice (rows 900-999)


def load_aime2024(cache_dir: str = "data/raw") -> list[Problem]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/aime_2024", split="train", cache_dir=str(ROOT / cache_dir))
    return [Problem(id=f"aime2024_{row['id']}", question=row["problem"], gold=str(row["answer"]).strip(),
                    gold_solution=row["solution"], meta={"source_url": row["url"]})
            for row in ds]


def game24_question(numbers: str) -> str:
    return (f"Use the four numbers {numbers} and the operations +, -, *, / (with parentheses as needed) "
            "to make exactly 24. Each number must be used exactly once. "
            "Give the final arithmetic expression (without '= 24') as your answer.")


def load_game24(path: str = GAME24_CSV) -> list[Problem]:
    with open(ROOT / path) as f:
        rows = list(csv.DictReader(f))
    return [Problem(id=f"game24_{i:04d}", question=game24_question(r["Puzzles"]), gold=r["Puzzles"],
                    gold_solution="", meta={"numbers": r["Puzzles"], "human_solved_rate": r["Solved rate"]})
            for i, r in enumerate(rows)]


GAME24_DEV = range(800, 900)              # dev slice: closest difficulty to the test slice, disjoint


def _gpqa_problems(rows, id_prefix: str, seed: int) -> list[Problem]:
    out = []
    for i, row in rows:
        options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"],
                   row["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(seed * 100003 + i).shuffle(order)
        letters = "ABCD"
        gold = letters[order.index(0)]
        choices = "\n".join(f"({letters[j]}) {str(options[k]).strip()}" for j, k in enumerate(order))
        q = (f"{str(row['Question']).strip()}\n\n{choices}\n\n"
             "The final answer should be the letter (A, B, C, or D) of the correct choice.")
        out.append(Problem(id=f"{id_prefix}_{i:03d}", question=q, gold=gold, gold_solution="",
                           meta={"subject": row.get("High-level domain", "")}))
    return out


def load_gpqa_diamond(cache_dir: str = "data/raw", seed: int = 0) -> list[Problem]:
    """Gated dataset (needs HF_TOKEN with accepted terms). Choices shuffled with a per-question seed."""
    from datasets import load_dataset

    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", cache_dir=str(ROOT / cache_dir))
    return _gpqa_problems(enumerate(ds), "gpqa_diamond", seed)


def load_gpqa_main_dev(cache_dir: str = "data/raw", seed: int = 0) -> list[Problem]:
    """Dev pool: GPQA main questions NOT in Diamond (matched on question text). Ids index into gpqa_main."""
    from datasets import load_dataset

    main = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train", cache_dir=str(ROOT / cache_dir))
    diamond = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", cache_dir=str(ROOT / cache_dir))
    dq = {str(q).strip() for q in diamond["Question"]}
    rows = [(i, r) for i, r in enumerate(main) if str(r["Question"]).strip() not in dq]
    return _gpqa_problems(rows, "gpqa_main", seed)


def load_gpqa_extended_extra(cache_dir: str = "data/raw", seed: int = 0) -> list[Problem]:
    """GPQA extended questions NOT in gpqa_main (hence not in Diamond either; matched on question text)."""
    from datasets import load_dataset

    ext = load_dataset("Idavidrein/gpqa", "gpqa_extended", split="train", cache_dir=str(ROOT / cache_dir))
    main = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train", cache_dir=str(ROOT / cache_dir))
    diamond = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", cache_dir=str(ROOT / cache_dir))
    seen = {str(q).strip() for q in main["Question"]} | {str(q).strip() for q in diamond["Question"]}
    rows = [(i, r) for i, r in enumerate(ext) if str(r["Question"]).strip() not in seen]
    return _gpqa_problems(rows, "gpqa_ext", seed)


def load_gpqa_memory_pool(cache_dir: str = "data/raw", seed: int = 0) -> list[Problem]:
    """Memory pool candidates: (gpqa_main minus Diamond) + (gpqa_extended minus gpqa_main).
    The memory manifest further removes gpqa_dev."""
    return load_gpqa_main_dev(cache_dir, seed) + load_gpqa_extended_extra(cache_dir, seed)
