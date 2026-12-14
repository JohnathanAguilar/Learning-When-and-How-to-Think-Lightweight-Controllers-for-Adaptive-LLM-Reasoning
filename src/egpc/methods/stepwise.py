"""Stepwise methods: Qwen generates bounded steps from saved prefixes; a policy acts between steps.

`policy: continue_only` is the fidelity baseline (single path) and B1 (`initial_paths: 2`).
`policy: schedule` scripts actions for auditing. Jev and other controllers plug in as policies.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from egpc.budget import Budget
from egpc.data.gsm8k import Problem
from egpc.executor.llm_client import render_header
from egpc.executor.step_executor import ExecutorError, StepExecutor, make_policy
from egpc.methods.standard_cot import build_user_content
from egpc.selection.math_grader import GSM8KGrader
from egpc.selection.verifier import select_answer
from egpc.state import ReasoningState


async def run_stepwise(problem: Problem, client: Any, method_cfg: dict[str, Any], seed: int,
                       grader=None, *, state: ReasoningState | None = None, budget: Budget | None = None,
                       policy=None) -> dict[str, Any]:
    """Run one problem. `state`/`budget`/`policy` resume from a rebuilt prefix (paired trials,
    src/egpc/memory/branch_trials.py); by default a fresh state, the method's budget and policy."""
    grader = grader or GSM8KGrader()
    if state is None:
        state = ReasoningState(problem_id=problem.id, question=problem.question,
                               header=render_header(build_user_content(problem.question, method_cfg)))
    budget = budget if budget is not None else Budget.from_cfg(method_cfg.get("budget"))
    for a in method_cfg.get("ablate_actions") or ():       # evaluation-time action masking (A1/A2)
        budget.enabled_actions = [x for x in budget.enabled_actions if x != a]
    actions_cfg = {**(method_cfg.get("actions") or {}), "answer_stem": getattr(grader, "answer_stem", None)}
    executor = StepExecutor(client, {**(method_cfg.get("stepwise") or {}), **actions_cfg})
    policy = policy or make_policy(method_cfg)
    error, selection = None, {"case": "error", "path": 0, "pred": None}
    t0 = time.perf_counter()
    try:
        await executor.run_problem(state, budget, policy, seed, initial_paths=int(method_cfg.get("initial_paths", 1)))
        preds = {p.path_id: grader.extract(p.prefix()) for p in state.paths}
        selection = await select_answer(client, state, preds, grader, seed, method_cfg.get("actions"))
    except ExecutorError as exc:
        error = str(exc)
    latency = time.perf_counter() - t0
    chosen = state.path(selection["path"])
    pred = selection["pred"]
    correct, grade_method = grader.grade(pred, problem.gold)
    totals = state.totals()
    policy_actions = Counter(a["action"] for a in state.action_log if a.get("source") == "policy"
                             and not a.get("ineligible"))
    own = [s for p in state.paths for s in p.steps[(p.parent[1] if p.parent else 0):]]  # skip forked copies
    verifies = [s.meta for s in own if s.origin == "VERIFY"]
    answers = [s.meta for s in own if s.origin == "ANSWER"]
    return {
        "id": problem.id,
        "question": problem.question,
        "gold": problem.gold,
        "pred": pred,
        "correct": correct,
        "grade_method": grade_method,
        "answer_source": "content" if pred is not None else None,
        **dict(problem.meta),
        "seed": seed,
        "content": chosen.prefix(),
        "reasoning": "",
        "finish_reason": chosen.finish_reason,
        "truncated": bool(chosen.finish_reason and chosen.finish_reason.endswith("_forced")),
        "prompt_tokens": totals["prompt_tokens"],
        "completion_tokens": totals["completion_tokens"],
        "cached_prompt_tokens": totals["cached_prompt_tokens"],
        "uncached_prompt_tokens": totals["uncached_prompt_tokens"],
        "n_calls": totals["n_calls"],
        "n_steps": len(chosen.steps),
        "step_ends": [s.end for s in chosen.steps],
        "n_paths": len(state.paths),
        "paths": [{"path": p.path_id, "parent": p.parent, "finish_reason": p.finish_reason,
                   "n_steps": len(p.steps), "pred": grader.extract(p.prefix()),
                   "correct": grader.grade(grader.extract(p.prefix()), problem.gold)[0]} for p in state.paths],
        "selector": {k: v for k, v in selection.items() if k != "judge_output"},
        "selector_output": selection.get("judge_output"),
        "policy_actions": dict(policy_actions),
        "ineligible_choices": sum(1 for a in state.action_log if a.get("ineligible")),
        "verify": [{k: m.get(k) for k in ("target", "verdict", "parse_ok", "reason", "mode", "p_correct")}
                   for m in verifies],
        "jev_verify_calls": totals["jev_verify_calls"],
        "backtracks": [{k: d.get(k) for k in ("path", "mode", "source", "target_k", "rollback_k", "clamped",
                                              "regen", "from_steps", "attempt", "fallback_reason", "discarded_tokens")}
                       | {"n_discarded_steps": len(d["steps"])}
                       for d in state.discarded if str(d.get("reason", "")).startswith("BACKTRACK")],
        "backtrack_jev_calls": totals["backtrack_jev_calls"],
        "backtrack_jev_cost_usd": totals["backtrack_jev_cost_usd"],
        "discarded_completion_tokens": totals["discarded_completion_tokens"],
        "jev_verify_cost_usd": totals["jev_verify_cost_usd"],
        "answer_actions": [{k: m.get(k) for k in ("forced", "closed", "reserve", "reason", "soft")} for m in answers
                           if "forced" in m],
        "soft_answers": [{k: m.get(k) for k in ("boxed", "tokens")} for m in answers if m.get("soft") is True
                         and "forced" not in m],
        "controller_calls": totals["controller_calls"],
        "controller_input_tokens": totals["controller_input_tokens"],
        "controller_latency_s": totals["controller_latency_s"],
        "jev_calls": totals["jev_calls"],
        "jev_input_tokens": totals["jev_input_tokens"],
        "jev_cost_usd": totals["jev_cost_usd"],
        "jev_latency_s": totals["jev_latency_s"],
        "retrieval_calls": totals["retrieval_calls"],
        "retrieval_latency_s": totals["retrieval_latency_s"],
        "jev_fallbacks": sum(1 for c in state.controller_log if c.get("fallback")),
        "controller_choices": dict(Counter(c["choice"] for c in state.controller_log if c.get("called")
                                           and not c.get("fallback"))),
        "controller_decisions": [{k: c.get(k) for k in ("path", "step", "choice", "confidence", "eligible")}
                                 | {"p_answer": (c.get("probabilities") or {}).get("ANSWER")}
                                 for c in state.controller_log if c.get("called")],
        "latency_s": round(latency, 3),
        "error": error,
        "budget": budget.to_dict(),
        "state": state.to_dict(),
    }
