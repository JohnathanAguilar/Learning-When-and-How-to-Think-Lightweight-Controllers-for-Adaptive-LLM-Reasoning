"""Jev feasibility check (research plan §2.5 / §10, Week 1 go/no-go).

Builds partial reasoning states from GSM8K *train* only, calls the hosted Jev System One API, and
writes results/runs/<stamp>_jev_feasibility/{calls.jsonl,report.json}.

Usage:
  python scripts/check_jev_access.py                     # states from train reference solutions
  python scripts/check_jev_access.py --states qwen       # states from Qwen continuations (needs vLLM)
  python scripts/check_jev_access.py --n 10 --skip-long  # fewer problems, skip the >64k-token check

Probabilities are recorded as returned; they are NOT treated as calibrated (plan §6.6).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import re
import statistics
import sys
import time
from collections import Counter
from typing import Any

from egpc.actions import ALL_ACTIONS, Action, criteria_for
from egpc.controller.jev_client import JevClient, JevDecision
from egpc.data.gsm8k import load_gsm8k, select
from egpc.utils.config import load_env_file, load_yaml
from egpc.utils.logging import append_jsonl, make_run_dir, write_json

LATENCY_P95_TARGET_S = 3.0
MASKS = {
    "no_backtrack": [Action.CONTINUE, Action.VERIFY, Action.BRANCH, Action.ANSWER],
    "continue_answer": [Action.CONTINUE, Action.ANSWER],
    "answer_only": [Action.ANSWER],
}


# ---------------------------------------------------------------- states (train only)

def solution_steps(gold_solution: str) -> list[str]:
    body = gold_solution.split("####")[0]
    body = re.sub(r"<<[^>]*>>", "", body)  # drop GSM8K calculator annotations
    return [s.strip() for s in body.splitlines() if s.strip()]


def perturb_last_number(step: str, rng: random.Random) -> str:
    nums = list(re.finditer(r"\d+(?:\.\d+)?", step))
    if not nums:
        return step
    m = nums[-1]
    wrong = str(int(float(m.group())) + rng.choice([-3, -2, 2, 3, 10]))
    return step[:m.start()] + wrong + step[m.end():]


def make_state(problem: str, steps: list[str], budget: int, memories: list[str] | None = None,
               previous_actions: list[str] | None = None) -> dict[str, Any]:
    return {
        "problem": problem,
        "recent_trace": "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps)),
        "current_checkpoint_ids": list(range(len(steps))),
        "previous_actions": previous_actions or ["CONTINUE"] * len(steps),
        "remaining_budget_tokens": budget,
        "retrieved_experiences": memories or [],
    }


def states_from_gold(problems, rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for p in problems:
        steps = solution_steps(p.gold_solution)
        if len(steps) < 2:
            continue
        cuts = sorted({1, max(1, len(steps) // 2), len(steps)})
        for stage, k in zip(("early", "mid", "late"), cuts):
            prefix = list(steps[:k])
            perturbed = rng.random() < 0.5
            if perturbed:
                prefix[-1] = perturb_last_number(prefix[-1], rng)
            out.append({"problem_id": p.id, "stage": stage, "perturbed": perturbed,
                        "state": make_state(p.question, prefix, budget=max(100, 1500 - 250 * k))})
    return out


async def states_from_qwen(problems, rng: random.Random) -> list[dict[str, Any]]:
    from egpc.executor.llm_client import ExecutorClient

    ex = ExecutorClient(load_yaml("executor.yaml"))
    out = []
    for p in problems:
        gen = await ex.chat([{"role": "user", "content": f"{p.question}\nSolve step by step, one step "
                              "per paragraph. Do not state the final answer yet."}],
                            seed=0, enable_thinking=False, max_tokens=512)
        if gen.error:
            raise SystemExit(f"executor error (is vLLM running?): {gen.error}")
        steps = [s.strip() for s in gen.content.split("\n\n") if s.strip()]
        cuts = sorted({1, max(1, len(steps) // 2), len(steps)})
        for stage, k in zip(("early", "mid", "late"), cuts):
            out.append({"problem_id": p.id, "stage": stage, "perturbed": False,
                        "state": make_state(p.question, steps[:k], budget=max(100, 1500 - 250 * k))})
    return out


def dummy_memories(pool, rng: random.Random, k: int = 3) -> list[str]:
    """~300-token experience records from other train problems (cost probe only, not real memory)."""
    mems = []
    for p in rng.sample(pool, k):
        steps = solution_steps(p.gold_solution)
        mems.append(f"Past problem: {p.question}\nPrefix: {' '.join(steps[:2])}\n"
                    f"Action taken: VERIFY on step 1. Outcome: final answer correct; 410 tokens used.")
    return mems


# ---------------------------------------------------------------- helpers

def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))], 3)


class Recorder:
    def __init__(self, path):
        self.path = path
        self.n = 0

    def log(self, check: str, dec: JevDecision, **meta: Any) -> JevDecision:
        self.n += 1
        append_jsonl(self.path, {"check": check, **meta, **dec.to_dict()})
        return dec


async def gather_limited(coros, limit: int):
    sem = asyncio.Semaphore(limit)

    async def one(c):
        async with sem:
            return await c

    return await asyncio.gather(*(one(c) for c in coros))


# ---------------------------------------------------------------- main

async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", choices=["gold", "qwen"], default="gold")
    ap.add_argument("--n", type=int, default=10, help="train problems (≈3 states each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-long", action="store_true", help="skip the >64k-token context check")
    args = ap.parse_args()

    load_env_file()
    cfg = load_yaml("jev.yaml")
    rng = random.Random(args.seed)
    train = load_gsm8k("train")
    problems = select(train, args.n, "random", args.seed)
    states = states_from_gold(problems, rng) if args.states == "gold" else \
        await states_from_qwen(problems, rng)
    pool = [p for p in train if p.id not in {q.id for q in problems}]

    run_dir = make_run_dir("results/runs", "jev_feasibility")
    rec = Recorder(run_dir / "calls.jsonl")
    full = criteria_for(ALL_ACTIONS)
    report: dict[str, Any] = {"model_pinned": cfg["model"], "states_source": args.states,
                              "n_states": len(states), "train_problem_ids": [p.id for p in problems],
                              "seed": args.seed, "checks": {}}
    print(f"{len(states)} train states -> {run_dir}")

    async with JevClient(cfg) as jev:
        C = report["checks"]

        # 1. auth, models, pinned vs alias
        try:
            models = await jev.list_models()
            C["1_auth_models"] = {"listed": models}
        except Exception as exc:  # noqa: BLE001
            C["1_auth_models"] = {"error": repr(exc)}
        served = {}
        for m in (cfg["model"], "jev-latest"):
            d = rec.log("1_model", await jev.choose(states[0]["state"], full, model=m), requested=m)
            served[m] = {"served": d.model, "ok": d.ok, "error": d.error}
        C["1_auth_models"]["calls"] = served
        C["1_auth_models"]["pass"] = all(v["ok"] for v in served.values())
        print("1 auth/models:", served)
        if not C["1_auth_models"]["pass"]:
            report["go"] = False
            write_json(run_dir / "report.json", report)
            print("Auth/model call failed; stopping. See report.json", file=sys.stderr)
            return 1

        # 2 + 4a. five-way over all states, sequential (latency at concurrency 1)
        seq = []
        for s in states:
            d = await jev.choose(s["state"], full)
            seq.append(rec.log("2_five_way", d, problem_id=s["problem_id"], stage=s["stage"],
                               perturbed=s["perturbed"]))
        ok = [d for d in seq if d.ok]
        C["2_five_way"] = {"n": len(seq), "valid": len(ok), "errors": [d.error for d in seq if d.error],
                           "pass": len(ok) == len(seq)}
        print(f"2 five-way: {len(ok)}/{len(seq)} valid")

        # 3. masked subsets
        mres = {}
        for name, mask in MASKS.items():
            crit = criteria_for(mask)
            ds = [rec.log("3_mask", await jev.choose(s["state"], crit), mask=name) for s in states[:5]]
            mres[name] = {"n": len(ds), "in_set": sum(d.ok for d in ds),
                          "choices": dict(Counter(d.choice for d in ds))}
        C["3_masks"] = {**mres, "pass": all(v["in_set"] == v["n"] for v in mres.values())}
        print("3 masks:", {k: f"{v['in_set']}/{v['n']}" for k, v in mres.items()})

        # 4b. latency at concurrency 4 (same states)
        t0 = time.perf_counter()
        par = await gather_limited([jev.choose(s["state"], full) for s in states], 4)
        wall = time.perf_counter() - t0
        for d in par:
            rec.log("4_concurrency4", d)
        lat1 = [d.latency_s for d in ok]
        lat4 = [d.latency_s for d in par if d.ok]
        C["4_latency"] = {
            "c1_p50_s": pct(lat1, 0.5), "c1_p95_s": pct(lat1, 0.95), "c1_max_s": pct(lat1, 1.0),
            "c4_p50_s": pct(lat4, 0.5), "c4_p95_s": pct(lat4, 0.95), "c4_wall_s": round(wall, 2),
            "c4_errors": sum(not d.ok for d in par),
            "retries_total": sum(d.retries for d in seq + par),
            "status_429_or_529_final": sum(d.status in (429, 529) for d in seq + par),
            "target_p95_s": LATENCY_P95_TARGET_S,
        }
        C["4_latency"]["pass"] = (C["4_latency"]["c1_p95_s"] or 1e9) < LATENCY_P95_TARGET_S
        print("4 latency:", C["4_latency"])

        # 5. cost: no memory vs 3 dummy memories
        memd = []
        for s in states[:5]:
            st = {**s["state"], "retrieved_experiences": dummy_memories(pool, rng)}
            memd.append(rec.log("5_memory_cost", await jev.choose(st, full)))
        tok0 = [d.input_tokens for d in ok]
        tok3 = [d.input_tokens for d in memd if d.ok]
        price = cfg["price_per_mtok_input"]
        C["5_cost"] = {
            "input_tokens_mean_no_memory": round(statistics.mean(tok0), 1) if tok0 else None,
            "input_tokens_mean_3_memories": round(statistics.mean(tok3), 1) if tok3 else None,
            "usd_per_1k_decisions_no_memory": round(statistics.mean(tok0) * 1000 / 1e6 * price, 5) if tok0 else None,
            "usd_per_1k_decisions_3_memories": round(statistics.mean(tok3) * 1000 / 1e6 * price, 5) if tok3 else None,
        }
        print("5 cost:", C["5_cost"])

        # 6. determinism: same request 5x
        det = {}
        for s in states[:2]:
            ds = [rec.log("6_repeat", await jev.choose(s["state"], full)) for _ in range(5)]
            probs = [tuple(sorted(d.probabilities.items())) for d in ds if d.ok]
            det[s["problem_id"] + "_" + s["stage"]] = {
                "choices": [d.choice for d in ds], "identical_probabilities": len(set(probs)) == 1,
                "max_prob_spread": max((max(d.probabilities[a] for d in ds if d.ok)
                                        - min(d.probabilities[a] for d in ds if d.ok)) for a in full)
                if probs else None}
        C["6_determinism"] = det
        print("6 determinism:", det)

        # 7. option-order sensitivity
        order = {"n": 0, "top_choice_changed": 0}
        for s in states[:5]:
            base = await jev.choose(s["state"], full)
            rec.log("7_order_base", base)
            for perm_name, keys in (("reversed", list(reversed(full))),
                                    ("shuffled", rng.sample(list(full), len(full)))):
                d = rec.log("7_order", await jev.choose(s["state"], {k: full[k] for k in keys}),
                            order=perm_name)
                order["n"] += 1
                order["top_choice_changed"] += int(d.ok and base.ok and d.choice != base.choice)
        C["7_order_sensitivity"] = order
        print("7 order:", order)

        # 8. budget sensitivity
        sweep = []
        for s in states[:5]:
            row = {}
            for b in (2000, 500, 100, 20):
                d = rec.log("8_budget", await jev.choose({**s["state"], "remaining_budget_tokens": b}, full),
                            budget=b)
                row[b] = round(d.probabilities.get("ANSWER", float("nan")), 3) if d.ok else None
            sweep.append(row)
        C["8_budget_sensitivity"] = {
            "p_answer_by_budget": sweep,
            "p_answer_rises_as_budget_falls": sum(
                1 for r in sweep if r[2000] is not None and r[20] is not None and r[20] > r[2000]),
            "n": len(sweep)}
        print("8 budget:", C["8_budget_sensitivity"])

        # 9. action distribution (from check 2)
        dist = Counter(d.choice for d in ok)
        by_pert = {flag: dict(Counter(d.choice for d, s in zip(seq, states) if d.ok and s["perturbed"] == flag))
                   for flag in (True, False)}
        by_stage = {st: dict(Counter(d.choice for d, s in zip(seq, states) if d.ok and s["stage"] == st))
                    for st in ("early", "mid", "late")}
        top_share = max(dist.values()) / len(ok) if ok else None
        C["9_action_distribution"] = {"overall": dict(dist), "by_perturbed": by_pert, "by_stage": by_stage,
                                      "top_action_share": round(top_share, 3) if top_share else None,
                                      "degenerate_flag": bool(top_share and top_share > 0.95)}
        print("9 distribution:", C["9_action_distribution"])

        # 10. over-long context
        if not args.skip_long:
            filler = ("Step: we recompute the subtotal carefully and confirm each value. " * 7000)
            d = rec.log("10_long_context",
                        await jev.choose({**states[0]["state"], "recent_trace": filler}, full))
            C["10_long_context"] = {"status": d.status, "error": d.error, "retries": d.retries,
                                    "input_tokens": d.input_tokens,
                                    "handled_cleanly": d.status == 400 and d.retries == 0,
                                    "note": "accepted (no error) means limit > state size" if d.ok else ""}
            print("10 long context:", C["10_long_context"])

    total_tokens = sum(r.get("input_tokens", 0) for r in _read(run_dir / "calls.jsonl"))
    report["total_calls"] = rec.n
    report["total_input_tokens"] = total_tokens
    report["total_cost_usd"] = round(total_tokens / 1e6 * cfg["price_per_mtok_input"], 5)
    report["go"] = all(report["checks"][k]["pass"] for k in ("1_auth_models", "2_five_way", "3_masks", "4_latency"))
    write_json(run_dir / "report.json", report)
    print(f"\nGO/NO-GO: {'GO' if report['go'] else 'NO-GO'} | calls {rec.n} | "
          f"cost ${report['total_cost_usd']} | report: {run_dir / 'report.json'}")
    return 0 if report["go"] else 2


def _read(path):
    from egpc.utils.logging import read_jsonl
    return list(read_jsonl(path))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
