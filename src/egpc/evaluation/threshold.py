"""Threshold selection for probability-based checkers, with deterministic 2-fold cross-validation."""

from __future__ import annotations

import hashlib
from typing import Iterable

# Each item: {"id": str, "cond": "clean" | "planted", "p": float (prob. step is correct), ...}


def fold_of(problem_id: str) -> int:
    return int(hashlib.sha1(problem_id.encode()).hexdigest(), 16) % 2


def flag_rate(items: Iterable[dict], t: float, flag_fn=None) -> float:
    items = list(items)
    if not items:
        return 0.0
    f = flag_fn or (lambda it, thr: it["p"] < thr)
    return sum(bool(f(it, t)) for it in items) / len(items)


def metrics(math_items: list[dict], gpqa_items: list[dict], t: float, flag_fn=None) -> dict:
    det = flag_rate([i for i in math_items if i["cond"] == "planted"], t, flag_fn)
    fa = flag_rate([i for i in math_items if i["cond"] == "clean"], t, flag_fn)
    fa_g = flag_rate(gpqa_items, t, flag_fn)
    return {"t": t, "detection": det, "fa_math": fa, "fa_gpqa": fa_g, "j": det - fa}


def candidate_thresholds(items: Iterable[dict]) -> list[float]:
    ps = sorted({round(i["p"], 6) for i in items})
    return [0.0] + [p + 1e-9 for p in ps]          # flag p < t; 0.0 flags nothing


def best_threshold(math_items: list[dict], gpqa_items: list[dict], *, fa_math_max: float = 0.10,
                   fa_gpqa_max: float = 0.15, flag_fn=None) -> dict:
    """Max MATH J subject to FA limits; ties -> lower threshold (fewer flags). t=0 flags nothing."""
    best = metrics(math_items, gpqa_items, 0.0, flag_fn)
    for t in candidate_thresholds(math_items + gpqa_items):
        m = metrics(math_items, gpqa_items, t, flag_fn)
        if m["fa_math"] <= fa_math_max and m["fa_gpqa"] <= fa_gpqa_max and m["j"] > best["j"] + 1e-12:
            best = m
    return best


def cross_validate(math_items: list[dict], gpqa_items: list[dict], **kw) -> dict:
    """Pick t on one fold, score on the other, swap; average the held-out metrics."""
    held = []
    for k in (0, 1):
        tr_m = [i for i in math_items if fold_of(i["id"]) == k]
        tr_g = [i for i in gpqa_items if fold_of(i["id"]) == k]
        te_m = [i for i in math_items if fold_of(i["id"]) != k]
        te_g = [i for i in gpqa_items if fold_of(i["id"]) != k]
        chosen = best_threshold(tr_m, tr_g, **kw)
        held.append({"train_fold": k, "t": chosen["t"], "train": chosen,
                     "heldout": metrics(te_m, te_g, chosen["t"], kw.get("flag_fn"))})
    avg = {key: sum(h["heldout"][key] for h in held) / 2 for key in ("detection", "fa_math", "fa_gpqa", "j")}
    return {"folds": held, "heldout_mean": avg}


def auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """P(score_pos > score_neg) + 0.5 P(tie). Here 'pos' = planted with score = 1 - p_correct."""
    if not pos_scores or not neg_scores:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos_scores for b in neg_scores)
    return wins / (len(pos_scores) * len(neg_scores))
