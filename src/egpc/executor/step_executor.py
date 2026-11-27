"""Stepwise executor: generate bounded steps from saved prefixes and dispatch controller actions.

One executor call = one paragraph (stop at "\\n\\n", kept in the text). A step = consecutive
paragraphs until it reaches `step_tokens`, the model emits EOS, or the budget runs out. Each call
re-sends header + exact prefix to /v1/completions, so any checkpoint can be resumed, rolled back to,
or forked from. All paths of a problem are driven concurrently and share one Budget.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Union

from egpc.actions import Action
from egpc.actions_exec import answer_path, backtrack_path, branch_path, verify_step
from egpc.budget import Budget, eligible_actions
from egpc.executor.calls import ExecutorError, log_call, prompt_sha1  # noqa: F401 (re-exported)
from egpc.state import ReasoningState, Step
from egpc.utils.seeding import example_seed



@dataclass(frozen=True)
class Decision:
    """A policy choice with an optional checkpoint (checkpoint-aware BACKTRACK / BRANCH). A policy may return
    a bare Action (checkpoint=None: the frozen v2 locations) or a Decision."""
    action: Action
    checkpoint: int | None = None


Policy = Callable[[ReasoningState, int, Budget, list[Action]], Awaitable[Union[Action, Decision]]]


def unpack(choice: Action | Decision) -> tuple[Action, int | None]:
    if isinstance(choice, Decision):
        return choice.action, choice.checkpoint
    return Action(choice), None


# ------------------------------------------------------------------ policies

async def continue_only(state: ReasoningState, path_id: int, budget: Budget,
                        eligible: list[Action]) -> Action:
    """Fixed policy: never intervene (fidelity baseline and B1)."""
    return Action.CONTINUE


def schedule_policy(schedule: dict[int, str], paths: tuple[int, ...] = (0,)) -> Policy:
    """Scripted policy for auditing actions: the n-th decision on a listed path takes schedule[n]."""
    sched = {int(k): Action(v) for k, v in schedule.items()}

    async def policy(state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action]) -> Action:
        if path_id not in paths:
            return Action.CONTINUE
        return sched.get(budget.decisions[path_id] + 1, Action.CONTINUE)

    return policy


def make_policy(method_cfg: dict[str, Any]) -> Policy:
    name = method_cfg["policy"]
    if name == "continue_only":
        return continue_only
    if name == "schedule":
        return schedule_policy(method_cfg["schedule"], tuple(method_cfg.get("schedule_paths", [0])))
    if name == "jev":
        from egpc.controller.jev_controller import make_jev_policy   # lazy: offline runs need no key
        return make_jev_policy(method_cfg.get("controller"))
    if name == "learned":
        from egpc.rl.policy import make_learned_policy               # lazy: needs torch/transformers
        return make_learned_policy(method_cfg.get("controller"), method_cfg)
    if name == "linucb":
        from egpc.rl.bandit import make_linucb_policy
        return make_linucb_policy(method_cfg.get("controller"), method_cfg)
    raise ValueError(f"unknown policy {name!r}")


POLICIES: dict[str, Policy] = {"continue_only": continue_only}


# ------------------------------------------------------------------ executor

class StepExecutor:
    def __init__(self, client: Any, cfg: dict[str, Any] | None = None):
        cfg = cfg or {}
        self.client = client
        self.cfg = cfg
        self.step_tokens = int(cfg.get("step_tokens", 120))
        self.paragraph_max_tokens = int(cfg.get("paragraph_max_tokens", 512))
        self.stop = list(cfg.get("stop", ["\n\n"]))

    async def generate_step(self, state: ReasoningState, path_id: int, budget: Budget, seed: int,
                            origin: str = Action.CONTINUE.value) -> Step:
        """Append one step to `path_id` by sampling paragraphs from its current prefix."""
        path = state.path(path_id)
        idx = len(path.steps)
        parts: list[str] = []
        tok = prompt_tok = cached = calls = 0
        end = "boundary"
        forced = False
        n_bt = budget.backtracks[path_id]       # salt after a rollback, else the same idx would replay the same text
        salt = f"/bt{n_bt}" if n_bt else ""      # n_bt == 0 keeps the frozen seed keys unchanged
        while True:
            if budget.path_exhausted(path_id):
                end = "budget"
                break
            max_tokens = min(self.paragraph_max_tokens, budget.remaining_for(path_id))
            prompt = state.prompt_for(path_id) + "".join(parts)
            call_seed = example_seed(seed, f"{state.problem_id}/{path_id}/{idx}/{calls}{salt}")
            gen = await self.client.complete(prompt, max_tokens=max_tokens, stop=self.stop, seed=call_seed)
            calls += 1
            log_call(state, path_id=path_id, step=idx, call=calls - 1, kind=origin, seed=call_seed,
                     prompt=prompt, gen=gen)
            budget.charge(gen.completion_tokens, path_id)
            parts.append(gen.content)
            tok += gen.completion_tokens
            prompt_tok += gen.prompt_tokens
            cached += gen.cached_tokens
            if gen.hit_eos:
                end = "eos"
                break
            if gen.finish_reason == "length":
                if budget.path_exhausted(path_id):
                    end = "budget"
                    break
                forced = True       # paragraph hit paragraph_max_tokens: cut, keep going
            if tok >= self.step_tokens:
                end = "forced" if forced else "boundary"
                break
        step = Step(idx=idx, text="".join(parts), origin=origin, end=end, n_paragraphs=len(parts),
                    n_calls=calls, completion_tokens=tok, prompt_tokens=prompt_tok, cached_tokens=cached)
        path.steps.append(step)
        if end == "eos":
            path.finished, path.finish_reason = True, "eos"
        return step

    async def _drive(self, state: ReasoningState, path_id: int, budget: Budget, policy: Policy, seed: int,
                     spawn: Callable[[int], None], force_continue: bool | str = False) -> None:
        while True:
            path = state.path(path_id)
            if path.finished:
                return
            if budget.path_exhausted(path_id) or len(path.steps) >= budget.max_steps_per_path:
                reason = "budget" if budget.path_exhausted(path_id) else "max_steps"
                state.log_action(path_id, Action.ANSWER.value, source="forced", forced=True, reason=reason)
                await answer_path(self.client, state, path_id, budget, seed, self.cfg, forced=True, reason=reason)
                return
            eligible = eligible_actions(state, path_id, budget)
            checkpoint = None
            if not path.steps or force_continue:
                action = Action.CONTINUE
                source = "first_step" if not path.steps else (force_continue if isinstance(force_continue, str)
                                                              else "post_branch")
                force_continue = False
            elif budget.decisions_left(path_id) == 0:
                action, source = Action.CONTINUE, "decision_cap"
            else:
                action, checkpoint = unpack(await policy(state, path_id, budget, eligible))
                source = "policy"
                budget.decisions[path_id] += 1
                if action not in eligible:                           # predeclared fallback (plan §2.4)
                    state.log_action(path_id, action.value, source="policy", ineligible=True,
                                     eligible=[a.value for a in eligible], fallback="CONTINUE")
                    action, source = Action.CONTINUE, "ineligible_fallback"
            if action is Action.BACKTRACK:
                meta = await backtrack_path(self.client, state, path_id, budget, seed, self.cfg,
                                            checkpoint=checkpoint)
                state.log_action(path_id, action.value, source=source, at_step=meta["from_steps"],
                                 rollback_to=meta["rollback_k"], locator=meta["source"])
                force_continue = "post_backtrack"                     # the backtrack decision covers this point
                continue
            if action is Action.BRANCH and checkpoint is not None:
                state.log_action(path_id, action.value, source=source, fork_at=checkpoint)
            else:
                state.log_action(path_id, action.value, source=source)
            if action is Action.CONTINUE:
                await self.generate_step(state, path_id, budget, seed)
            elif action is Action.VERIFY:
                await verify_step(self.client, state, path_id, budget, seed, self.cfg)
            elif action is Action.BRANCH:
                spawn(branch_path(state, path_id, budget, self.cfg, checkpoint=checkpoint))
                force_continue = True                                # the branch decision covers this point
            elif action is Action.ANSWER:
                await answer_path(self.client, state, path_id, budget, seed, self.cfg, forced=False)
                return
            else:
                raise NotImplementedError(action.value)

    async def run_problem(self, state: ReasoningState, budget: Budget, policy: Policy, seed: int, *,
                          initial_paths: int = 1) -> None:
        """Drive every path of the problem to completion; BRANCH spawns a concurrently driven path."""
        if initial_paths == 2 and len(state.paths) == 1:            # B1: two paths from checkpoint 0
            state.fork(0, 0)
            budget.forks_used += 1
            state.log_action(0, Action.BRANCH.value, source="initial")
        elif initial_paths not in (1, 2):
            raise ValueError("initial_paths must be 1 or 2")
        tasks: list[asyncio.Task] = []

        def spawn(pid: int, force: bool = True) -> None:
            tasks.append(asyncio.create_task(self._drive(state, pid, budget, policy, seed, spawn, force)))

        for p in list(state.paths):
            spawn(p.path_id, False)
        try:
            i = 0
            while i < len(tasks):
                await tasks[i]
                i += 1
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    async def run_until_done(self, state: ReasoningState, path_id: int, budget: Budget, policy: Policy,
                             seed: int) -> None:
        """Single-path entry point (kept for the fidelity tests and smoke test)."""
        await self._drive(state, path_id, budget, policy, seed, spawn=lambda pid: None)
