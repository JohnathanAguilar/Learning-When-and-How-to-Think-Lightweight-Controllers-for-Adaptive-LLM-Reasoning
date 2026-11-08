"""Shared final-answer selection for two-path methods (plan §2.4).

Rule, identical for every method: agree -> that answer; one missing -> the other; differ -> one judge
call (candidate order randomized by a per-problem seed) answering CHOICE: A|B; unparseable judge ->
the naturally finished path, else path 0. Never looks at the gold answer.
"""

from __future__ import annotations

import random
from typing import Any

from egpc.actions_exec import fill, load_prompt, parse_choice
from egpc.executor.calls import log_call
from egpc.state import ReasoningState
from egpc.utils.seeding import example_seed


async def select_answer(client: Any, state: ReasoningState, preds: dict[int, str | None], grader, seed: int,
                        cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    pids = sorted(preds)
    if len(pids) == 1:
        return {"case": "single", "path": pids[0], "pred": preds[pids[0]]}
    a, b = pids[:2]
    pa, pb = preds[a], preds[b]
    if pa is None and pb is None:
        return {"case": "none", "path": a, "pred": None}
    if pa is None or pb is None:
        pid = b if pa is None else a
        return {"case": "one_missing", "path": pid, "pred": preds[pid]}
    if grader.equivalent(pa, pb):
        return {"case": "agree", "path": a, "pred": pa}

    call_seed = example_seed(seed, f"{state.problem_id}/select")
    order = [a, b]
    random.Random(call_seed).shuffle(order)                      # position-bias control
    max_chars = int(cfg.get("selector_max_solution_chars", 6000))
    sol = {pid: state.path(pid).prefix()[-max_chars:] for pid in order}
    prompt = fill(load_prompt("verifier/answer_selector.txt"), problem=state.question,
                  answer_a=preds[order[0]], solution_a=sol[order[0]].strip(),
                  answer_b=preds[order[1]], solution_b=sol[order[1]].strip())
    gen = await client.chat([{"role": "user", "content": prompt}], seed=call_seed, enable_thinking=False,
                            max_tokens=int(cfg.get("selector_max_tokens", 512)),
                            temperature=float(cfg.get("aux_temperature", 0.0)))
    log_call(state, path_id=-1, step=-1, call=0, kind="SELECT", seed=call_seed, prompt=prompt, gen=gen,
             order=order)
    choice = parse_choice(gen.content)
    if choice is not None:
        pid = order[0] if choice == "A" else order[1]
        return {"case": "judged", "path": pid, "pred": preds[pid], "order": order, "judge_output": gen.content[-300:]}
    natural = [pid for pid in (a, b) if state.path(pid).finish_reason == "eos"]
    pid = natural[0] if natural else a
    return {"case": "fallback", "path": pid, "pred": preds[pid], "order": order, "judge_output": gen.content[-300:]}
