import asyncio

import pytest

from egpc.actions import Action
from egpc.budget import Budget
from egpc.controller import jev_controller
from egpc.controller.jev_client import JevDecision
from egpc.controller.jev_controller import make_jev_policy
from egpc.executor.llm_client import render_header
from egpc.executor.step_executor import StepExecutor, make_policy
from egpc.state import ReasoningState, Step
from tests.fakes import FakeClient


class FakeJev:
    """Scripted Jev: returns choices in order (None -> error). Records what it was sent."""

    def __init__(self, choices):
        self.choices = list(choices)
        self.sent = []

    async def choose(self, state, criteria, **kw):
        self.sent.append((state, dict(criteria)))
        choice = self.choices.pop(0) if self.choices else "CONTINUE"
        if choice is None:
            return JevDecision(choice=None, confidence=None, model_requested="jev-1.14.0", error="HTTP 529")
        probs = {k: (0.9 if k == choice else 0.1 / max(1, len(criteria) - 1)) for k in criteria}
        return JevDecision(choice=choice, confidence=0.9, probabilities=probs, model_requested="jev-1.14.0",
                           model="jev-1.14.0", input_tokens=600, cost_usd=600 * 0.042 / 1e6, latency_s=0.1,
                           error=None if choice in criteria else f"choice {choice!r} not among eligible")


def run(coro):
    return asyncio.run(coro)


def state_with_steps(n):
    st = ReasoningState(problem_id="p", question="What is 2+3?", header=render_header("Q"))
    for i in range(n):
        st.path(0).steps.append(Step(idx=i, text=f"line {i}\n\n"))
    return st


def test_sends_view_and_only_eligible_actions_in_order():
    jev = FakeJev(["VERIFY"])
    st = state_with_steps(2)
    eligible = [Action.CONTINUE, Action.VERIFY, Action.ANSWER]
    action = run(make_jev_policy({}, jev=jev)(st, 0, Budget(), eligible))
    view, criteria = jev.sent[0]
    assert action is Action.VERIFY
    assert list(criteria) == ["CONTINUE", "VERIFY", "ANSWER"]
    assert view["problem"] == "What is 2+3?" and view["remaining_budget_tokens"] == 4096
    assert "[Step 1] line 1" in view["recent_trace"] and view["retrieved_experiences"] == []
    log = st.controller_log[0]
    assert log["called"] and log["choice"] == "VERIFY" and log["model"] == "jev-1.14.0" and log["input_tokens"] == 600


def test_single_eligible_action_skips_jev():
    jev = FakeJev([])
    st = state_with_steps(1)
    assert run(make_jev_policy({}, jev=jev)(st, 0, Budget(), [Action.ANSWER])) is Action.ANSWER
    assert jev.sent == [] and st.controller_log[0]["called"] is False


@pytest.mark.parametrize("bad", [None, "BACKTRACK"])
def test_jev_failure_falls_back_to_continue(bad):
    st = state_with_steps(1)
    action = run(make_jev_policy({}, jev=FakeJev([bad]))(st, 0, Budget(), [Action.CONTINUE, Action.ANSWER]))
    assert action is Action.CONTINUE and st.controller_log[0]["fallback"] == "CONTINUE"
    assert st.controller_log[0]["error"]


def test_end_to_end_jev_drives_verify_branch_answer():
    script = [("a\n\n", 130, "stop"),                       # path0 step0 (first step, no decision)
              ("b0\n\n", 130, "stop"),                      # path0 after BRANCH (post_branch)
              ("ANS0}", 3, "stop"),                         # path0 ANSWER finalization
              ("b1 \\boxed{5}", 10, "eos")]                 # path1 continues to EOS
    fc = FakeClient(script, chat_script=[("REASON: ok\nVERDICT: CORRECT", 8)])
    jev = FakeJev(["VERIFY", "BRANCH", "ANSWER"])
    st, b = state_with_steps(0), Budget(max_completion_tokens=6144, max_path_tokens=4096)
    run(StepExecutor(fc, {"step_tokens": 120}).run_problem(st, b, make_jev_policy({}, jev=jev), seed=0))
    p0 = st.path(0)
    assert [s.origin for s in p0.steps] == ["CONTINUE", "VERIFY", "CONTINUE", "ANSWER"]
    assert len(st.paths) == 2 and st.path(1).finished
    called = [c for c in st.controller_log if c["called"]]
    assert [c["choice"] for c in called] == ["VERIFY", "BRANCH", "ANSWER"]
    t = st.totals()
    assert t["jev_calls"] == 3 and t["jev_input_tokens"] == 1800
    assert t["jev_cost_usd"] == pytest.approx(1800 * 0.042 / 1e6)


def test_make_policy_jev_uses_shared_client(monkeypatch):
    jev = FakeJev(["ANSWER"])
    monkeypatch.setattr(jev_controller, "get_jev_client", lambda cfg: jev)
    policy = make_policy({"policy": "jev", "controller": {"jev_config": "configs/jev.yaml"}})
    st = state_with_steps(1)
    assert run(policy(st, 0, Budget(), [Action.CONTINUE, Action.ANSWER])) is Action.ANSWER
    assert len(jev.sent) == 1
