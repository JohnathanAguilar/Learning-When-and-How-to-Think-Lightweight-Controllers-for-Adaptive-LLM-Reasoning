"""BACKTRACK (Stage B): eligibility, rollback targets, Jev locator, fallback, seeds and cost accounting."""

import asyncio
import re

import pytest

from egpc.actions import Action
from egpc.actions_exec import backtrack_path, locate_error, min_checkpoint, one_checkpoint_target
from egpc.budget import Budget, eligible_actions
from egpc.executor.llm_client import render_header
from egpc.executor.step_executor import StepExecutor, continue_only, schedule_policy
from egpc.state import ReasoningState, Step
from tests.fakes import FakeClient

ALL5 = ["CONTINUE", "VERIFY", "BACKTRACK", "BRANCH", "ANSWER"]


def run(coro):
    return asyncio.run(coro)


def new_state(n_steps=0):
    st = ReasoningState(problem_id="p1", question="What is 2+3?", header=render_header("Q"))
    for i in range(n_steps):
        st.path(0).steps.append(Step(idx=i, text=f"line {i}\n\n", completion_tokens=50))
    return st


class FakeJev:
    """noul(): p_correct per checked reasoning label ("[Step i]"); default 0.9. Records labels checked."""

    def __init__(self, p_by_label=None, error=None):
        self.p, self.error, self.checked = p_by_label or {}, error, []

    async def noul(self, state, instructions, *, criteria=None, question_name="q"):
        from egpc.controller.jev_client import JevNoul
        i = int(re.match(r"\[Step (\d+)\]", state["step_to_check"]).group(1))
        self.checked.append(i)
        if self.error:
            return JevNoul(p_true=None, error=self.error)
        return JevNoul(p_true=self.p.get(i, 0.9), model="jev-1.14.0", input_tokens=700, cost_usd=1e-5,
                       latency_s=0.1)


# ---------------------------------------------------------------- eligibility

def test_backtrack_eligibility_needs_two_steps_and_respects_cap():
    b = Budget(enabled_actions=ALL5)
    assert Action.BACKTRACK not in eligible_actions(new_state(1), 0, b)
    assert Action.BACKTRACK in eligible_actions(new_state(2), 0, b)
    b.backtracks[0] = 1
    assert Action.BACKTRACK not in eligible_actions(new_state(2), 0, b)          # cap = 1 per path
    assert Action.BACKTRACK not in eligible_actions(new_state(3), 0, Budget())   # masked by default


def test_branch_cannot_backtrack_into_shared_prefix():
    st = new_state(3)
    st.fork(0, 3)
    b = Budget(enabled_actions=ALL5)
    assert Action.BACKTRACK not in eligible_actions(st, 1, b)                    # 0 own reasoning steps
    st.path(1).steps.append(Step(idx=3, text="alt\n\n"))
    st.path(1).steps.append(Step(idx=4, text="alt2\n\n"))
    assert Action.BACKTRACK in eligible_actions(st, 1, b)
    assert min_checkpoint(st.path(1)) == 4


# ---------------------------------------------------------------- one_checkpoint

def test_one_checkpoint_removes_last_reasoning_step_and_trailing_notes():
    st = new_state(3)
    st.path(0).steps.append(Step(idx=3, text="(Check of step 2: looks correct.)\n\n", origin="VERIFY",
                                 meta={"target": 2, "verdict": "CORRECT"}))
    assert one_checkpoint_target(st.path(0)) == 2
    b = Budget(enabled_actions=ALL5)
    meta = run(backtrack_path(FakeClient(), st, 0, b, 0, {"backtrack_mode": "one_checkpoint"}))
    assert meta["rollback_k"] == 2 and meta["n_discarded_steps"] == 2 and meta["discarded_tokens"] == 50
    assert st.path(0).prefix() == "line 0\n\nline 1\n\n" and b.backtracks[0] == 1
    d = st.discarded[0]
    assert d["reason"] == "BACKTRACK/one_checkpoint" and d["discarded_tokens"] == 50
    assert st.totals()["discarded_completion_tokens"] == 50 and not st.backtrack_log


# ---------------------------------------------------------------- targeted

def test_targeted_rolls_back_to_earliest_flagged_step():
    st = new_state(4)
    jev = FakeJev({2: 0.05, 3: 0.01})
    meta = run(backtrack_path(FakeClient(), st, 0, Budget(enabled_actions=ALL5), 0,
                              {"backtrack_mode": "targeted", "_jev_client": jev}))
    assert meta["source"] == "jev" and meta["rollback_k"] == 2 and not meta["clamped"]
    assert sorted(jev.checked) == [0, 1, 2, 3] and len(st.backtrack_log) == 4
    assert st.path(0).prefix() == "line 0\n\nline 1\n\n"
    t = st.totals()
    assert t["backtrack_jev_calls"] == 4 and t["jev_calls"] == 4 and t["n_calls"] == 0   # no Qwen tokens


def test_targeted_reuses_incorrect_verify_without_jev():
    st = new_state(3)
    st.path(0).steps.append(Step(idx=3, text="(flag)\n\n", origin="VERIFY", meta={"target": 1, "verdict": "INCORRECT"}))
    jev = FakeJev()
    loc = run(locate_error(st, 0, {"_jev_client": jev}))
    assert loc["source"] == "verify" and loc["target_k"] == 1 and not jev.checked


@pytest.mark.parametrize("jev,reason", [(FakeJev(), "none_flagged"), (FakeJev(error="HTTP 529"), "jev_error")])
def test_targeted_falls_back_to_one_checkpoint(jev, reason):
    st = new_state(3)
    meta = run(backtrack_path(FakeClient(), st, 0, Budget(enabled_actions=ALL5), 0,
                              {"backtrack_mode": "targeted", "_jev_client": jev}))
    assert meta["source"] == "fallback" and meta["fallback_reason"] == reason and meta["rollback_k"] == 2
    assert st.discarded[0]["reason"] == "BACKTRACK/fallback"


def test_step0_flag_is_clamped_no_restart():
    st = new_state(3)
    meta = run(backtrack_path(FakeClient(), st, 0, Budget(enabled_actions=ALL5), 0,
                              {"backtrack_mode": "targeted", "_jev_client": FakeJev({0: 0.0})}))
    assert meta["target_k"] == 0 and meta["rollback_k"] == 1 and meta["clamped"]
    assert len(st.path(0).steps) == 1


def test_steer_appends_note():
    st = new_state(2)
    run(backtrack_path(FakeClient(), st, 0, Budget(enabled_actions=ALL5), 0,
                       {"backtrack_mode": "one_checkpoint", "backtrack_regen": "steer"}))
    p = st.path(0)
    assert p.steps[-1].origin == "BACKTRACK" and p.steps[-1].end == "note"
    assert "redo this step" in p.steps[-1].text and p.prefix().startswith("line 0\n\n")


# ---------------------------------------------------------------- executor

def test_scheduled_backtrack_end_to_end_with_new_seed():
    # a (first step), b (decision 1: CONTINUE), decision 2: BACKTRACK removes b -> regenerated step 1 = c, then c2, eos
    fc = FakeClient([("a\n\n", 130, "stop"), ("b\n\n", 130, "stop"), ("c\n\n", 130, "stop"),
                     ("c2\n\n", 130, "stop"), ("done", 5, "eos")])
    st = new_state()
    b = Budget(enabled_actions=ALL5)
    pol = schedule_policy({1: "CONTINUE", 2: "BACKTRACK"})
    run(StepExecutor(fc, {"step_tokens": 120, "backtrack_mode": "one_checkpoint"}).run_until_done(st, 0, b, pol, 3))
    p = st.path(0)
    assert [s.text for s in p.steps] == ["a\n\n", "c\n\n", "c2\n\n", "done"]
    assert [s["text"] for s in st.discarded[0]["steps"]] == ["b\n\n"]
    discarded_seed, regen_seed = fc.seeds[1], fc.seeds[2]
    assert discarded_seed != regen_seed                                  # same idx, salted seed
    assert fc.prompts[2] == fc.prompts[1]                                # resumed from the identical prefix
    bt = [a for a in st.action_log if a["action"] == "BACKTRACK"][0]
    assert bt["rollback_to"] == 1 and bt["at_step"] == 2
    assert any(a.get("source") == "post_backtrack" for a in st.action_log)
    assert st.totals()["completion_tokens"] == 525                       # discarded work still costed


def test_seeds_unchanged_without_backtrack():
    from egpc.utils.seeding import example_seed
    fc = FakeClient([("a\n\n", 130, "stop"), ("b", 5, "eos")])
    run(StepExecutor(fc, {"step_tokens": 120}).run_until_done(new_state(), 0, Budget(), continue_only, 7))
    assert fc.seeds == [example_seed(7, "p1/0/0/0"), example_seed(7, "p1/0/1/0")]
