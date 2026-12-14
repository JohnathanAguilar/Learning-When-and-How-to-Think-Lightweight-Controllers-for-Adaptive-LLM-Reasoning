"""Leakage guard for the experience memory (plan §3.4, risk table: "retrieved states contain test problems").

A memory pool must share no problem id and no normalized question text with any protected set: every
dev manifest (tuning data) and every test / *_seen manifest. GPQA questions are compared on the stem only
(the choice order is shuffled per loader seed); Game of 24 also on the sorted number multiset.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from egpc.data.gsm8k import Problem

# base.yaml dataset keys whose manifests are protected (dev = tuning data, the rest = test data).
PROTECTED_KEYS = ("math", "math_dev2", "gpqa_dev", "game24_dev", "math500", "aime2024", "game24", "gpqa",
                  "math_heldout", "game24_heldout",   # + the fresh RL held-out tests (2026-11-27)
                  "math_heldout_1000", "compmath_heldout", "olympiad_heldout", "countdown_heldout")  # 2026-11-29


def normalize_question(q: str) -> str:
    stem = q.split("\n\n(A) ")[0]                     # GPQA: drop the shuffled choices
    return re.sub(r"\s+", " ", stem).strip().lower()


def text_key(q: str) -> str:
    return hashlib.sha1(normalize_question(q).encode()).hexdigest()


def game24_key(p: Problem) -> str | None:
    nums = p.meta.get("numbers")
    return " ".join(sorted(str(nums).split(), key=lambda x: (len(x), x))) if nums else None


def keys(problems: Iterable[Problem]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {"id": set(), "text": set(), "game24": set()}
    for p in problems:
        out["id"].add(p.id)
        out["text"].add(text_key(p.question))
        g = game24_key(p)
        if g:
            out["game24"].add(g)
    return out


def load_protected(base: dict | None = None, keys_: Iterable[str] = PROTECTED_KEYS) -> dict[str, list[Problem]]:
    """Problems of every protected manifest, by base.yaml dataset key (skips gated sets it cannot load)."""
    from egpc.data import load_problems, select
    from egpc.data.splits import load_manifest
    from egpc.utils.config import CONFIG_DIR, _load

    base = base or _load(CONFIG_DIR / "base.yaml")
    out = {}
    for k in keys_:
        d = base["datasets"][k]
        ids = load_manifest(d["ids"])["ids"]
        out[k] = select(load_problems(d, base["cache_dir"]), None, "first", 0, ids=ids)
    return out


class LeakageError(ValueError):
    pass


def check_disjoint(memory: Iterable[Problem], protected: dict[str, list[Problem]] | None = None) -> dict[str, int]:
    """Raise LeakageError if any memory problem overlaps a protected set; return per-set counts checked."""
    memory = list(memory)
    mem = keys(memory)
    protected = load_protected() if protected is None else protected
    problems = []
    for name, probs in protected.items():
        pk = keys(probs)
        for kind in ("id", "text", "game24"):
            hit = mem[kind] & pk[kind]
            if hit:
                problems.append(f"{name}: {len(hit)} shared {kind} key(s), e.g. {sorted(hit)[:3]}")
    if problems:
        raise LeakageError("memory pool overlaps protected data:\n  " + "\n  ".join(problems))
    return {name: len(p) for name, p in protected.items()} | {"memory": len(memory)}
