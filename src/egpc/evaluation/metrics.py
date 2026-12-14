"""Aggregate accuracy / token / latency metrics over per-question records."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any

from egpc.evaluation.stats import wilson_interval


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    ok = [r for r in records if not r.get("error")]
    comp = [r["completion_tokens"] for r in ok]
    lat = [r["latency_s"] for r in ok]
    k = sum(r["correct"] for r in records)
    lo, hi = wilson_interval(k, n)
    out = {
        "n": n,
        "n_correct": k,
        "accuracy": k / n,
        "accuracy_wilson95": [round(lo, 4), round(hi, 4)],
        "truncation_rate": sum(bool(r.get("truncated")) for r in records) / n,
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
        "grade_methods": dict(Counter(r.get("grade_method", "unknown") for r in records)),
    }
    if any("n_steps" in r for r in records):
        steps = [r["n_steps"] for r in ok]
        out.update({
            "n_calls_total": sum(r["n_calls"] for r in ok),
            "n_calls_mean": mean(r["n_calls"] for r in ok) if ok else 0,
            "n_steps_median": median(steps) if steps else 0,
            "n_steps_max": max(steps) if steps else 0,
            "cached_prompt_tokens_total": sum(r["cached_prompt_tokens"] for r in ok),
            "uncached_prompt_tokens_total": sum(r["uncached_prompt_tokens"] for r in ok),
            "step_end_counts": dict(Counter(e for r in ok for e in r.get("step_ends", []))),
        })
    if any("selector" in r for r in records):
        out["selector_cases"] = dict(Counter(r["selector"]["case"] for r in records if r.get("selector")))
        out["n_paths_counts"] = dict(Counter(r.get("n_paths", 1) for r in records))
        acts = Counter()
        for r in records:
            acts.update(r.get("policy_actions", {}))
        out["policy_action_counts"] = dict(acts)
        ver = [v for r in records for v in r.get("verify", [])]
        if ver:
            out["verify_n"] = len(ver)
            out["verify_parse_rate"] = sum(v["parse_ok"] for v in ver) / len(ver)
            out["verify_verdicts"] = dict(Counter(v["verdict"] for v in ver))
        ans = [a for r in records for a in r.get("answer_actions", [])]
        if ans:
            out["answer_actions_n"] = len(ans)
            out["answer_forced_n"] = sum(a["forced"] for a in ans)
            out["answer_closed_rate"] = sum(a["closed"] for a in ans) / len(ans)
    if any(r.get("jev_calls") for r in records):
        calls = sum(r.get("jev_calls", 0) for r in records)
        choices = Counter()
        for r in records:
            choices.update(r.get("controller_choices", {}))
        out.update({
            "jev_calls_total": calls,
            "jev_calls_mean": calls / n,
            "jev_cost_usd_total": round(sum(r.get("jev_cost_usd", 0.0) for r in records), 6),
            "jev_input_tokens_total": sum(r.get("jev_input_tokens", 0) for r in records),
            "jev_latency_share": round(sum(r.get("jev_latency_s", 0.0) for r in ok)
                                       / max(1e-9, sum(r["latency_s"] for r in ok)), 4),
            "jev_fallbacks_total": sum(r.get("jev_fallbacks", 0) for r in records),
            "jev_fallback_rate": sum(r.get("jev_fallbacks", 0) for r in records) / calls if calls else 0.0,
            "controller_choice_counts": dict(choices),
            "branch_rate": sum(1 for r in records if r.get("n_paths", 1) > 1) / n,
        })
    if any(r.get("controller_calls") for r in records):        # learned / bandit controllers (local)
        calls = sum(r.get("controller_calls", 0) for r in records)
        choices = Counter()
        for r in records:
            choices.update(r.get("controller_choices", {}))
        out.update({
            "controller_calls_total": calls,
            "controller_calls_mean": calls / n,
            "controller_input_tokens_total": sum(r.get("controller_input_tokens", 0) for r in records),
            "controller_input_tokens_per_call": sum(r.get("controller_input_tokens", 0) for r in records)
            / max(1, calls),
            "controller_latency_s_per_call": sum(r.get("controller_latency_s", 0.0) for r in records) / max(1, calls),
            "controller_latency_share": round(sum(r.get("controller_latency_s", 0.0) for r in ok)
                                              / max(1e-9, sum(r["latency_s"] for r in ok)), 4),
            "controller_choice_counts": dict(choices),
            "branch_rate": sum(1 for r in records if r.get("n_paths", 1) > 1) / n,
            "backtrack_rate": sum(1 for r in records if r.get("backtracks")) / n,
            "oracle_any_path_correct": sum(any(p.get("correct") for p in r.get("paths", [])) for r in records) / n,
        })
    if any("level" in r for r in records):
        by = defaultdict(list)
        for r in records:
            by[r.get("level")].append(r["correct"])
        out["accuracy_by_level"] = {str(lv): {"n": len(v), "acc": round(sum(v) / len(v), 3)}
                                    for lv, v in sorted(by.items(), key=lambda kv: str(kv[0]))}
    return out
