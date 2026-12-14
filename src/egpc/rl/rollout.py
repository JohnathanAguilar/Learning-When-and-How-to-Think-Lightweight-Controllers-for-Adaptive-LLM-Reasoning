"""Environment-aware rollout collection: G controller/executor episodes per question from the same start.

An episode is one run_stepwise call (frozen executor, frozen v2 actions, shared answer selector) with a
LearnedPolicy (or any policy) that records a DecisionSample for every scored decision. Episodes of a group
differ in executor sampling seeds (example_seed(seed, "<pid>/g<g>")) and in the sampled controller actions.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from egpc.data.gsm8k import Problem
from egpc.methods.stepwise import run_stepwise
from egpc.rl.grpo import DecisionSample
from egpc.rl.reward import episode_cost, reward_for
from egpc.utils.seeding import example_seed

DROP_FIELDS = ("state", "question", "content", "selector_output")


@dataclass
class Episode:
    problem_id: str
    g: int
    seed: int
    reward: float
    cost: int
    correct: bool
    decisions: list[DecisionSample] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {"id": self.problem_id, "g": self.g, "seed": self.seed, "reward": round(self.reward, 5),
                "cost": self.cost, "correct": self.correct, "n_scored": len(self.decisions),
                "scored_actions": [d.meta.get("action") for d in self.decisions],
                "checkpoints": [d.meta.get("checkpoint") for d in self.decisions if "checkpoint" in d.meta],
                **{k: v for k, v in self.record.items() if k not in DROP_FIELDS}}


def episode_seed(base_seed: int, problem_id: str, g: int) -> int:
    return example_seed(base_seed, f"{problem_id}/g{g}")


async def run_episode(problem: Problem, grader: Any, client: Any, method_cfg: dict[str, Any], seed: int,
                      policy: Any, recorder: list, reward_cfg: dict[str, Any], *, g: int = 0,
                      state=None, budget=None) -> Episode:
    rec = await run_stepwise(problem, client, method_cfg, seed, grader, state=state, budget=budget, policy=policy)
    return Episode(problem.id, g, seed, reward_for(rec, reward_cfg), episode_cost(rec), bool(rec["correct"]),
                   list(recorder), rec)


async def collect_groups(items: list[tuple[Problem, Any]], G: int, make_policy: Callable[[int, list], Any],
                         client: Any, method_cfg: dict[str, Any], reward_cfg: dict[str, Any], base_seed: int,
                         *, concurrency: int = 32, on_episode: Callable[[Episode], None] | None = None
                         ) -> list[list[Episode]]:
    """items = [(problem, grader)]; make_policy(seed, recorder) -> policy. Returns groups in item order."""
    sem = asyncio.Semaphore(concurrency)

    async def one(p: Problem, grader: Any, g: int) -> Episode:
        async with sem:
            seed = episode_seed(base_seed, p.id, g)
            recorder: list = []
            ep = await run_episode(p, grader, client, copy.deepcopy(method_cfg), seed, make_policy(seed, recorder),
                                   recorder, reward_cfg, g=g)
            if on_episode:
                on_episode(ep)
            return ep

    flat = await asyncio.gather(*(one(p, gr, g) for p, gr in items for g in range(G)))
    return [list(flat[i * G:(i + 1) * G]) for i in range(len(items))]
