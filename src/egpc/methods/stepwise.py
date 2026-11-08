"""Stepwise methods: Qwen generates bounded steps from saved prefixes; a policy acts between steps.

`policy: continue_only` is the fidelity baseline (must reproduce B0b). Jev and other controllers plug
in as policies once the intervention actions exist.
"""

from __future__ import annotations

import time
from typing import Any

from egpc.budget import Budget
from egpc.data.gsm8k import Problem
from egpc.executor.llm_client import render_header
from egpc.executor.step_executor import POLICIES, ExecutorError, StepExecutor
from egpc.methods.standard_cot import build_user_content
from egpc.selection.math_grader import GSM8KGrader
from egpc.state import ReasoningState


async def run_stepwise(problem: Problem, client: Any, method_cfg: dict[str, Any], seed: int,
                       grader=None) -> dict[str, Any]:
    grader = grader or GSM8KGrader()
    state = ReasoningState(problem_id=problem.id, question=problem.question,
                           header=render_header(build_user_content(problem.question, method_cfg)))
    budget = Budget.from_cfg(method_cfg.get("budget"))
    executor = StepExecutor(client, method_cfg.get("stepwise"))
    policy = POLICIES[method_cfg["policy"]]
    error = None
    t0 = time.perf_counter()
    try:
        await executor.run_until_done(state, 0, budget, policy, seed)
    except ExecutorError as exc:
        error = str(exc)
    latency = time.perf_counter() - t0
    path = state.path(0)
    text = path.prefix()
    pred = grader.extract(text)
    correct, grade_method = grader.grade(pred, problem.gold)
    totals = state.totals()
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
        "content": text,
        "reasoning": "",
        "finish_reason": path.finish_reason,
        "truncated": path.finish_reason in ("budget", "max_steps"),
        "prompt_tokens": totals["prompt_tokens"],
        "completion_tokens": totals["completion_tokens"],
        "cached_prompt_tokens": totals["cached_prompt_tokens"],
        "uncached_prompt_tokens": totals["uncached_prompt_tokens"],
        "n_calls": totals["n_calls"],
        "n_steps": len(path.steps),
        "step_ends": [s.end for s in path.steps],
        "latency_s": round(latency, 3),
        "error": error,
        "budget": budget.to_dict(),
        "state": state.to_dict(),
    }
