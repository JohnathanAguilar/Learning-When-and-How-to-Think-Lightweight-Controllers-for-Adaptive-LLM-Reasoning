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


# ---- Expanded final held-out sources (2026-11-29; CS269 plan §2.2). Revisions are pinned so the split ids
# always resolve to the same rows. Loaders return every eligible item; the manifests select the final ids.
COMPMATH_SOURCES = {               # prefix: (repo, revision, split, question field)
    "aime2025": ("MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302", "train", "problem"),
    "aime2026": ("MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", "train", "problem"),
    "hmmt2025feb": ("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1", "train", "problem"),
    "hmmt2026feb": ("MathArena/hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664", "train", "problem"),
    "amc2023": ("math-ai/amc23", "80815d37005feb82cd7f8fbc6901d5d3eff43057", "test", "question"),
}
OLYMPIAD_SOURCE = ("Hothan/OlympiadBench", "91184b52131e7fc9455fef848035173aea8cc01a", "OE_TO_maths_en_COMP")
COUNTDOWN_SOURCE = ("Jiayi-Pan/Countdown-Tasks-3to4", "408f70d177020686d34a56bba5952feb45aaaee4")


def load_compmath(cache_dir: str = "data/raw") -> list[Problem]:
    """AIME 2025/2026, HMMT Feb 2025/2026 (MathArena) and AMC 2023 (math-ai/amc23). Gold = official answer."""
    from datasets import load_dataset

    out = []
    for prefix, (repo, rev, split, qf) in COMPMATH_SOURCES.items():
        ds = load_dataset(repo, revision=rev, split=split, cache_dir=str(ROOT / cache_dir))
        for i, row in enumerate(ds):
            num = int(row["problem_idx"]) if "problem_idx" in row else i + 1
            out.append(Problem(id=f"{prefix}_{num:02d}", question=str(row[qf]).strip(),
                               gold=str(row["answer"]).strip(), gold_solution="",
                               meta={"contest": prefix, "problem_type": str(row.get("problem_type", "")),
                                     "source": f"{repo}@{rev[:10]}"}))
    return out


def _olympiad_answer(final_answer) -> str:
    import ast as _ast

    ans = final_answer
    if isinstance(ans, str) and ans.startswith("["):
        ans = _ast.literal_eval(ans)
    if isinstance(ans, (list, tuple)):
        ans = ans[0]
    return str(ans).strip().strip("$").strip()


def load_olympiadbench(cache_dir: str = "data/raw") -> list[Problem]:
    """OlympiadBench OE_TO_maths_en_COMP (text-only, English, open-ended), restricted to single-answer items
    without a unit (multi-answer and unit answers need a different checker). Proof problems are not in this
    subset (they are the TP_* subsets)."""
    from datasets import load_dataset

    repo, rev, cfg = OLYMPIAD_SOURCE
    ds = load_dataset(repo, cfg, revision=rev, split="train", cache_dir=str(ROOT / cache_dir))
    out = []
    for row in ds:
        if str(row["is_multiple_answer"]) != "False" or str(row["unit"]) not in ("None", ""):
            continue
        ctx = str(row["context"])
        q = str(row["question"]).strip()
        if ctx not in ("None", ""):
            q = f"{ctx.strip()}\n\n{q}"
        out.append(Problem(id=f"olympiad_{row['id']}", question=q, gold=_olympiad_answer(row["final_answer"]),
                           gold_solution="", meta={"answer_type": row["answer_type"], "subfield": row["subfield"],
                                                   "source": f"{repo}/{cfg}@{rev[:10]}"}))
    return out


def countdown_question(numbers: list[int], target: int) -> str:
    return (f"Use the numbers {' '.join(map(str, numbers))} and the operations +, -, *, / (with parentheses as "
            f"needed) to make exactly {target}. Each number must be used exactly once. "
            f"Give the final arithmetic expression (without '= {target}') as your answer.")


def countdown_solvable(numbers: list[int], target: int) -> bool:
    """Exhaustive search over + - * / with exact fractions (every number used exactly once)."""
    from fractions import Fraction

    def rec(vals: tuple) -> bool:
        if len(vals) == 1:
            return vals[0] == target
        for i in range(len(vals)):
            for j in range(len(vals)):
                if i == j:
                    continue
                a, b = vals[i], vals[j]
                rest = tuple(v for k, v in enumerate(vals) if k not in (i, j))
                cands = [a + b, a - b, a * b] + ([a / b] if b != 0 else [])
                if any(rec(rest + (c,)) for c in cands):
                    return True
        return False

    return rec(tuple(Fraction(n) for n in numbers))


def load_countdown(cache_dir: str = "data/raw") -> list[Problem]:
    """Countdown (3-4 numbers in 1..99, target 10..100). Ids are row indices; solvability is checked when the
    manifest is built (scripts/make_heldout_splits.py), not here (490k rows)."""
    from datasets import load_dataset

    from egpc.selection.math_grader import countdown_gold

    repo, rev = COUNTDOWN_SOURCE
    ds = load_dataset(repo, revision=rev, split="train", cache_dir=str(ROOT / cache_dir))
    return [Problem(id=f"countdown_{i:06d}", question=countdown_question(r["nums"], r["target"]),
                    gold=countdown_gold(r["nums"], r["target"]), gold_solution="",
                    meta={"numbers": " ".join(map(str, r["nums"])), "target": r["target"], "n_numbers": len(r["nums"])})
            for i, r in enumerate(ds)]
