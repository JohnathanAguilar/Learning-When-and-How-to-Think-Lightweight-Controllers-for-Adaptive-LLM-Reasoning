"""Aggregate accuracy / token / latency metrics over per-question records."""

from __future__ import annotations

from statistics import mean, median
from typing import Any


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    ok = [r for r in records if not r.get("error")]
    comp = [r["completion_tokens"] for r in ok]
    lat = [r["latency_s"] for r in ok]
    return {
        "n": n,
        "n_correct": sum(r["correct"] for r in records),
        "accuracy": sum(r["correct"] for r in records) / n,
        "n_errors": n - len(ok),
        "n_truncated": sum(bool(r.get("truncated")) for r in records),
        "n_no_answer": sum(r["pred"] is None for r in records),
        "n_reasoning_fallback": sum(r.get("answer_source") == "reasoning_fallback" for r in records),
        "prompt_tokens_total": sum(r["prompt_tokens"] for r in ok),
        "completion_tokens_total": sum(comp),
        "completion_tokens_mean": mean(comp) if comp else 0,
        "completion_tokens_median": median(comp) if comp else 0,
        "completion_tokens_max": max(comp) if comp else 0,
        "latency_s_mean": mean(lat) if lat else 0,
        "latency_s_median": median(lat) if lat else 0,
    }
