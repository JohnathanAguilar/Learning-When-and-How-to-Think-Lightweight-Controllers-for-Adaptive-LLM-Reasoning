"""Stepwise executor: generate one bounded step at a time from a saved prefix.

One executor call = one paragraph (stop at "\\n\\n", kept in the text). A step = consecutive
paragraphs until it reaches `step_tokens`, the model emits EOS, or the budget runs out. Each call
re-sends header + exact prefix to /v1/completions, so any checkpoint can be resumed, rolled back to,
or forked from. Every call is logged on the state with a hash of the exact prompt.
"""

from __future__ import annotations

import hashlib
from typing import Any, Awaitable, Callable

from egpc.actions import Action
from egpc.budget import Budget, eligible_actions
from egpc.state import ReasoningState, Step
from egpc.utils.seeding import example_seed

Policy = Callable[[ReasoningState, int, Budget, list[Action]], Awaitable[Action]]


class ExecutorError(RuntimeError):
    pass


def prompt_sha1(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()


async def continue_only(state: ReasoningState, path_id: int, budget: Budget,
                        eligible: list[Action]) -> Action:
    """Fixed policy: never intervene (fidelity baseline for the stepwise executor)."""
    return Action.CONTINUE


POLICIES: dict[str, Policy] = {"continue_only": continue_only}


class StepExecutor:
    def __init__(self, client: Any, cfg: dict[str, Any] | None = None):
        cfg = cfg or {}
        self.client = client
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
        while True:
            if budget.exhausted:
                end = "budget"
                break
            max_tokens = min(self.paragraph_max_tokens, budget.remaining)
            prompt = state.prompt_for(path_id) + "".join(parts)
            call_seed = example_seed(seed, f"{state.problem_id}/{path_id}/{idx}/{calls}")
            gen = await self.client.complete(prompt, max_tokens=max_tokens, stop=self.stop, seed=call_seed)
            calls += 1
            state.call_log.append({
                "path": path_id, "step": idx, "call": calls - 1, "kind": origin, "seed": call_seed,
                "prompt_sha1": prompt_sha1(prompt), "prompt_chars": len(prompt),
                "prompt_tokens": gen.prompt_tokens, "cached_tokens": gen.cached_tokens,
                "completion_tokens": gen.completion_tokens, "finish_reason": gen.finish_reason,
                "stop_reason": gen.stop_reason, "latency_s": round(gen.latency_s, 4), "error": gen.error,
            })
            if gen.error:
                raise ExecutorError(gen.error)
            budget.charge(gen.completion_tokens)
            parts.append(gen.content)
            tok += gen.completion_tokens
            prompt_tok += gen.prompt_tokens
            cached += gen.cached_tokens
            if gen.hit_eos:
                end = "eos"
                break
            if gen.finish_reason == "length":
                if budget.exhausted:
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

    async def run_until_done(self, state: ReasoningState, path_id: int, budget: Budget, policy: Policy,
                             seed: int) -> None:
        """Drive one path with `policy` until EOS, budget or step cap. Only CONTINUE is executable yet."""
        while True:
            path = state.path(path_id)
            if path.finished:
                return
            if budget.exhausted or len(path.steps) >= budget.max_steps_per_path:
                reason = "budget" if budget.exhausted else "max_steps"
                path.finished, path.finish_reason = True, reason
                state.log_action(path_id, Action.ANSWER.value, forced=True, reason=reason)
                return
            eligible = eligible_actions(state, path_id, budget)
            if not path.steps:
                action, source = Action.CONTINUE, "first_step"      # no decision before any reasoning
            elif budget.decisions_left(path_id) == 0:
                action, source = Action.CONTINUE, "decision_cap"
            else:
                action, source = await policy(state, path_id, budget, eligible), "policy"
                budget.decisions[path_id] += 1
                if action not in eligible:                           # predeclared fallback (plan §2.4)
                    state.log_action(path_id, action.value, ineligible=True, fallback="CONTINUE")
                    action, source = Action.CONTINUE, "ineligible_fallback"
            state.log_action(path_id, action.value, source=source)
            if action is Action.CONTINUE:
                await self.generate_step(state, path_id, budget, seed)
            else:
                raise NotImplementedError(f"{action.value} is not implemented yet")
