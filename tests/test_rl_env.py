"""Checkpoint-aware actions, rollout collection and LinUCB (offline)."""

import asyncio

import numpy as np
import pytest

from egpc.actions import Action
from egpc.budget import Budget
from egpc.data.gsm8k import Problem
from egpc.executor.llm_client import Generation, render_header
from egpc.executor.step_executor import Decision, StepExecutor
from egpc.memory.embeddings import FakeEncoder
from egpc.rl.bandit import BanditPolicy, FeatureMap, LinUCB
from egpc.rl.policy import AsyncBatchScorer, LearnedPolicy
from egpc.rl.reward import reward_for
from egpc.rl.rollout import collect_groups
from egpc.selection.math_grader import grader_for
from egpc.state import ReasoningState, Step
from tests.fakes import FakeClient
from tests.rl_fakes import TinyController

ALL5 = ["CONTINUE", "VERIFY", "BACKTRACK", "BRANCH", "ANSWER"]


def run(c):
    return asyncio.run(c)


def scripted(decisions):
    """Policy returning the given Actions / Decisions in order, then CONTINUE."""
    it = iter(decisions)

    async def policy(state, path_id, budget, eligible):
        return next(it, Action.CONTINUE) if path_id == 0 else Action.CONTINUE

    return policy


def steps_client(n):
    return FakeClient([(f"s{i}\n\n", 130, "stop") for i in range(n)] + [("done", 5, "eos")] * 4)


# ------------------------------------------------------------------ checkpoint-aware BACKTRACK / BRANCH

@pytest.mark.parametrize("mode,want", [("one_checkpoint", 3), ("policy", 1)])
def test_backtrack_checkpoint_only_used_in_policy_mode(mode, want):
    st = ReasoningState(problem_id="p", question="Q", header=render_header("Q"))
    pol = scripted([Action.CONTINUE, Action.CONTINUE, Action.CONTINUE, Decision(Action.BACKTRACK, 0)])
    run(StepExecutor(steps_client(8), {"step_tokens": 120, "backtrack_mode": mode})
        .run_until_done(st, 0, Budget(enabled_actions=ALL5), pol, 1))
    bt = st.discarded[0]
    assert bt["rollback_k"] == want                       # policy: 0 clamped up to min_checkpoint = 1
    assert bt["clamped"] == (mode == "policy")


def test_branch_forks_from_policy_checkpoint():
    st = ReasoningState(problem_id="p", question="Q", header=render_header("Q"))
    b = Budget(enabled_actions=ALL5)
    pol = scripted([Action.CONTINUE, Action.CONTINUE, Decision(Action.BRANCH, 1)])
    run(StepExecutor(steps_client(10), {"step_tokens": 120, "branch_point": "policy"})
        .run_problem(st, b, pol, 1))
    assert st.path(1).parent == (0, 1)
    assert any(a.get("fork_at") == 1 for a in st.action_log)


def test_branch_checkpoint_ignored_by_default():
    st = ReasoningState(problem_id="p", question="Q", header=render_header("Q"))
    pol = scripted([Action.CONTINUE, Action.CONTINUE, Decision(Action.BRANCH, 1)])
    run(StepExecutor(steps_client(10), {"step_tokens": 120}).run_problem(st, Budget(enabled_actions=ALL5), pol, 1))
    assert st.path(1).parent == (0, 3)


# ------------------------------------------------------------------ rollout collector

class EpisodeClient:
    """Stateless executor: the first step is a reasoning line, every later call ends with the answer 5."""

    async def complete(self, prompt, *, max_tokens, stop=None, seed=None, include_stop=True, **kw):
        if prompt.endswith("</think>\n\n"):
            return Generation("We add 2 and 3.\n\n", "", "stop", 10, 130, 0.0, stop_reason="\n\n")
        if prompt.rstrip().endswith("\\boxed{"):
            return Generation("5", "", "stop", 10, 2, 0.0, stop_reason="$")
        return Generation("So the answer is $\\boxed{5}$.", "", "stop", 10, 20, 0.0)

    async def chat(self, messages, **kw):
        return Generation("CHOICE: A", "", "stop", 10, 5, 0.0)


METHOD = {"name": "t", "policy": "learned", "prompt_suffix": "", "stepwise": {"step_tokens": 100},
          "actions": {"answer_mode": "forced", "backtrack_mode": "one_checkpoint"},
          "budget": {"max_completion_tokens": 2000, "max_path_tokens": 1000,
                     "enabled_actions": ["CONTINUE", "BRANCH", "ANSWER"]}}
RCFG = {"lam": 0.2, "ref_budget": 2000}


def test_collect_groups_g_episodes_rewards_and_scored_decisions():
    c = TinyController()
    probs = [Problem(id=f"mathtrain_{i}", question="What is 2+3?", gold="5", gold_solution="", meta={})
             for i in range(3)]
    grader = grader_for("math_train")

    async def go():
        sc = AsyncBatchScorer(c, window_s=0.001)
        return await collect_groups([(p, grader) for p in probs], 4,
                                    lambda seed, rec: LearnedPolicy(sc, mode="sample", seed=seed, recorder=rec),
                                    EpisodeClient(), METHOD, RCFG, 0, concurrency=6)

    groups = run(go())
    assert [len(g) for g in groups] == [4, 4, 4]
    assert len({e.seed for g in groups for e in g}) == 12
    for g in groups:
        for e in g:
            assert e.reward == pytest.approx(reward_for(e.record, RCFG))
            assert e.correct and e.record["error"] is None
            called = [d for d in e.record["controller_decisions"]]
            n_multi = sum(1 for d in called if len(d["eligible"]) > 1)
            assert len(e.decisions) == n_multi                     # only >= 2-eligible decisions are scored
            assert e.record["controller_calls"] == n_multi


# ------------------------------------------------------------------ LinUCB

def test_linucb_learns_best_action_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    d = 6
    theta = {Action.CONTINUE: np.array([1, 0, 0, 0, 0, 0.]), Action.ANSWER: np.array([0, 1, 0, 0, 0, 0.])}
    m = LinUCB(d, alpha=0.5)
    elig = [Action.CONTINUE, Action.ANSWER]
    for _ in range(400):
        x = rng.normal(size=d)
        a, _ = m.select(x, elig)
        m.update(x, a, float(theta[a] @ x + 0.1 * rng.normal()))
    hits = 0
    for _ in range(200):
        x = rng.normal(size=d)
        best = max(elig, key=lambda a: theta[a] @ x)
        hits += m.select(x, elig, alpha=0.0)[0] is best
    assert hits / 200 > 0.9
    m.save(tmp_path / "b.npz")
    m2 = LinUCB.load(tmp_path / "b.npz")
    x = rng.normal(size=d)
    assert np.allclose(m.scores(x), m2.scores(x))


def test_bandit_policy_masks_and_records():
    fm = FeatureMap(FakeEncoder(16), proj_dim=4)
    m = LinUCB(fm.dim)
    m.b[4] += 5.0          # ANSWER would win if eligible
    rec = []
    pol = BanditPolicy(m, fm, "math", recorder=rec)
    st = ReasoningState(problem_id="p", question="Q", header="h")
    st.path(0).steps.append(Step(idx=0, text="x\n\n", completion_tokens=50))
    a = run(pol(st, 0, Budget(), [Action.CONTINUE, Action.BRANCH]))
    assert a in (Action.CONTINUE, Action.BRANCH) and len(rec) == 1 and rec[0][0].shape == (fm.dim,)
    assert st.controller_log[-1]["controller"] == "linucb"
