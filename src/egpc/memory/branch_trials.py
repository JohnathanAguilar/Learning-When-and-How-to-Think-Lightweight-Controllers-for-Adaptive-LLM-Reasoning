"""Paired action trials (plan §3.3): from one saved prefix, force each candidate action, then let the frozen
controller run to the end. Comparing the outcomes at the same prefix is stronger evidence than the single
on-policy rollout, but it is still noisy and is not an oracle-optimal action label.

- Prefixes come only from path 0, before any BRANCH or BACKTRACK, so the rebuilt state is one path with
  exactly the steps, budget charge, decision count and action history the controller saw.
- Rollouts use their own seed key (`<pid>/trial/<k>/<action>/<r>`), independent of the original run.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from egpc.actions import Action
from egpc.budget import Budget
from egpc.data.splits import largest_remainder
from egpc.executor.calls import prompt_sha1
from egpc.memory.schema import MemoryRecord
from egpc.memory.trajectory_builder import steps_at_decision
from egpc.state import ReasoningPath, ReasoningState, Step
from egpc.utils.seeding import example_seed

TRIAL_ACTIONS = ("CONTINUE", "BRANCH", "BACKTRACK")


class TrialError(RuntimeError):
    pass


def is_candidate(r: MemoryRecord) -> bool:
    return (r.path == 0 and not r.on_branch and not r.after_backtrack and r.n_steps >= 1
            and "BRANCH" not in r.previous_actions and "BACKTRACK" not in r.previous_actions
            and "CONTINUE" in r.eligible and any(a in r.eligible for a in ("BRANCH", "BACKTRACK")))


def stage(r: MemoryRecord, n_candidates: int) -> str:
    if n_candidates <= 1:
        return "early"
    f = r.decision_index / max(1, n_candidates - 1)
    return "early" if f < 1 / 3 else "mid" if f < 2 / 3 else "late"


def select_prefixes(records: list[MemoryRecord], n: int, seed: int,
                    exclude_problem_ids=()) -> list[MemoryRecord]:
    """One prefix per problem, n problems balanced over (problem solved?) x (early/mid/late).
    `exclude_problem_ids`: problems already used by an earlier prefix selection."""
    rng = random.Random(seed)
    excl = set(exclude_problem_ids)
    by_problem: dict[str, list[MemoryRecord]] = defaultdict(list)
    for r in records:
        if is_candidate(r) and r.problem_id not in excl:
            by_problem[r.problem_id].append(r)
    cells: dict[tuple, list[MemoryRecord]] = defaultdict(list)
    for pid in sorted(by_problem):
        cands = sorted(by_problem[pid], key=lambda r: r.decision_index)
        pick = rng.choice(cands)
        cells[(pick.downstream_final_answer_correct, stage(pick, len(cands)))].append(pick)
    total = sum(len(v) for v in cells.values())
    n = min(n, total)
    groups = {ok: {st: cells[(ok, st)] for st in ("early", "mid", "late")} for ok in (False, True)}
    halves = largest_remainder({ok: 1 for ok in groups}, n)            # solved vs failed first ...
    chosen: list[MemoryRecord] = []
    for ok, by_stage in groups.items():
        quotas = largest_remainder({st: 1 for st in by_stage}, halves[ok])   # ... then early/mid/late
        picked = []
        for st, pool in by_stage.items():
            picked += rng.sample(pool, min(quotas[st], len(pool)))
        rest = [r for pool in by_stage.values() for r in pool if r not in picked]
        picked += rng.sample(rest, min(len(rest), halves[ok] - len(picked)))   # refill within the half
        chosen += picked
    rest = [r for v in cells.values() for r in v if r not in chosen]
    chosen += rng.sample(rest, n - len(chosen))                          # last resort: the other half
    return sorted(chosen, key=lambda r: r.state_id)


def rebuild(pred_rec: dict[str, Any], mem: MemoryRecord, method_cfg: dict[str, Any]) -> tuple[ReasoningState, Budget, dict]:
    """Fresh single-path state + budget at the memory record's decision point, with a fidelity check."""
    if not is_candidate(mem):
        raise TrialError(f"{mem.state_id} is not a trial candidate (path 0, pre-branch/backtrack)")
    st = pred_rec["state"]
    path0 = next(p for p in st["paths"] if p["path_id"] == 0)
    steps = [Step(**s) for s in steps_at_decision(path0, st["discarded"], mem.n_steps, False)]
    state = ReasoningState(problem_id=pred_rec["id"], question=pred_rec["question"], header=st["header"],
                           paths=[ReasoningPath(0, steps=steps)])
    policy_idx = [i for i, a in enumerate(st["action_log"]) if a["path"] == 0 and a.get("source") == "policy"]
    cut = policy_idx[mem.decision_index]
    state.action_log = [dict(a) for a in st["action_log"][:cut] if a["path"] == 0]
    if [a["action"] for a in state.action_log] != mem.previous_actions:
        raise TrialError(f"{mem.state_id}: action history does not match the memory record")
    budget = Budget.from_cfg(method_cfg.get("budget"))
    budget.charge(sum(s.completion_tokens for s in steps), 0)
    budget.decisions[0] = mem.decision_index
    # Only after CONTINUE/BRANCH does the next path-0 call start from exactly this prefix (after BACKTRACK or
    # ANSWER the next step-k call, if any, has a different prefix); the budget check below covers all cases.
    want = [] if mem.action_taken not in ("CONTINUE", "BRANCH") else [
        c["prompt_sha1"] for c in st["call_log"]
        if c["path"] == 0 and c["step"] == mem.n_steps and c["call"] == 0 and c["kind"] == "CONTINUE"]
    got = prompt_sha1(state.prompt_for(0))
    if want and got not in want:
        raise TrialError(f"{mem.state_id}: rebuilt prefix hash differs from the original executor prompt")
    if mem.remaining_budget_tokens is not None and budget.remaining_for(0) != mem.remaining_budget_tokens:
        raise TrialError(f"{mem.state_id}: remaining budget {budget.remaining_for(0)} != {mem.remaining_budget_tokens}")
    return state, budget, {"fidelity": "prompt_hash" if want else "unchecked"}


def forced_first(action: str, then):
    """Policy: the first path-0 decision takes `action`; every later decision goes to `then` (frozen Jev)."""
    forced = Action(action)
    done = False

    async def policy(state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action]) -> Action:
        nonlocal done
        if not done and path_id == 0:
            done = True
            if forced not in eligible:
                raise TrialError(f"{action} not eligible here ({[a.value for a in eligible]})")
            state.controller_log.append({"path": path_id, "step": len(state.path(path_id).steps), "called": False,
                                         "choice": forced.value, "forced_trial": True,
                                         "eligible": [a.value for a in eligible]})
            return forced
        return await then(state, path_id, budget, eligible)

    return policy


def trial_actions(mem: MemoryRecord, wanted=TRIAL_ACTIONS) -> list[str]:
    return [a for a in wanted if a in mem.eligible]


def trial_seed(base_seed: int, mem: MemoryRecord, action: str, rollout: int) -> int:
    return example_seed(base_seed, f"{mem.problem_id}/trial/{mem.n_steps}/{action}/{rollout}")
