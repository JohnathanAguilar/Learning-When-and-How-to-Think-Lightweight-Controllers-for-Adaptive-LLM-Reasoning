"""Branch gate (method G): experience used only for the BRANCH decision (offline, FakeJev / FakeEncoder)."""

import asyncio

import pytest

from egpc.actions import BRANCH_GATE_CRITERIA, Action
from egpc.budget import Budget
from egpc.controller.jev_controller import make_jev_policy
from egpc.memory.embeddings import FakeEncoder
from egpc.memory.retrieval import MemoryIndex, Retriever, has_branch_trials, render_branch_evidence
from egpc.state import ReasoningState
from egpc.utils.config import load_config
from tests.test_jev_controller import FakeJev, state_with_steps
from tests.test_retrieval import CFG, mem

ALL3 = [Action.CONTINUE, Action.BRANCH, Action.ANSWER]


def run(c):
    return asyncio.run(c)


def gate_policy(choices, mode="none", retriever=None):
    jev = FakeJev(choices)
    cfg = {"branch_gate": {"mode": mode}, "domain": "math"}
    return jev, make_jev_policy(cfg, jev=jev, retriever=retriever)


def test_gate_branch_returns_branch_without_main_question():
    jev, policy = gate_policy(["BRANCH"])
    st = state_with_steps(2)
    assert run(policy(st, 0, Budget(), ALL3)) == Action.BRANCH
    assert len(jev.sent) == 1 and jev.sent[0][1] == BRANCH_GATE_CRITERIA
    assert st.controller_log[-1] == {"path": 0, "step": 2, "eligible": ["CONTINUE", "BRANCH", "ANSWER"],
                                     "called": False, "choice": "BRANCH", "branch_gate": "BRANCH"}
    t = st.totals()
    assert t["branch_gate_calls"] == 1 and t["branch_gate_branches"] == 1 and t["jev_calls"] == 1
    assert t["jev_cost_usd"] == pytest.approx(600 * 0.042 / 1e6)


def test_gate_no_branch_then_main_question_without_branch_or_memory():
    jev, policy = gate_policy(["NO_BRANCH", "ANSWER"])
    st = state_with_steps(2)
    assert run(policy(st, 0, Budget(), ALL3)) == Action.ANSWER
    (gate_view, _), (main_view, main_crit) = jev.sent
    assert set(main_crit) == {"CONTINUE", "ANSWER"} and main_view["retrieved_experiences"] == []
    e = st.controller_log[-1]
    assert e["called"] and e["branch_gate"] == "NO_BRANCH" and e["eligible_main"] == ["CONTINUE", "ANSWER"]
    assert st.totals()["jev_calls"] == 2


def test_gate_error_falls_back_to_no_branch_and_single_left_needs_no_call():
    jev, policy = gate_policy([None])
    st = state_with_steps(2)
    assert run(policy(st, 0, Budget(), [Action.CONTINUE, Action.BRANCH])) == Action.CONTINUE
    assert len(jev.sent) == 1 and st.branch_gate_log[0]["fallback"] == "NO_BRANCH"
    assert st.controller_log[-1]["called"] is False


def test_no_gate_when_branch_ineligible():
    jev, policy = gate_policy(["CONTINUE"])
    st = state_with_steps(2)
    run(policy(st, 0, Budget(), [Action.CONTINUE, Action.ANSWER]))
    assert len(jev.sent) == 1 and not st.branch_gate_log and "branch_gate" not in st.controller_log[-1]


def test_gate_log_round_trips():
    _, policy = gate_policy(["NO_BRANCH", "CONTINUE"])
    st = state_with_steps(2)
    run(policy(st, 0, Budget(), ALL3))
    back = ReasoningState.from_json(st.to_json())
    assert back.branch_gate_log == st.branch_gate_log and len(back.branch_gate_log) == 1


@pytest.fixture()
def paired_index(tmp_path):
    recs = []
    for t, topic in enumerate(["triangle area geometry", "prime factor divisor", "probability dice coin"]):
        q = f"Solve this {topic} problem"
        a = mem(f"m{t}", "math", q, 0, "CONTINUE", f"[Step 1] start {topic}")
        b = mem(f"m{t}", "math", q, 1, "CONTINUE", f"[Step 2] more {topic}")
        if t < 2:          # m0, m1 have paired CONTINUE-vs-BRANCH trials on their d1 state
            b.counterfactual_trials = [
                {"action": "CONTINUE", "rollout": 0, "correct": False, "tokens_from_state": 800},
                {"action": "CONTINUE", "rollout": 1, "correct": True, "tokens_from_state": 1000},
                {"action": "BRANCH", "rollout": 0, "correct": True, "tokens_from_state": 1600},
                {"action": "BRANCH", "rollout": 1, "correct": True, "tokens_from_state": 1800}]
        recs += [a, b]
    p = tmp_path / "m.jsonl"
    p.write_text("".join(r.to_json() + "\n" for r in recs))
    return MemoryIndex.build(p, FakeEncoder())


def test_branch_mode_only_paired_states_and_renders_counts(paired_index):
    r = Retriever(paired_index, FakeEncoder(), "branch", {**CFG, "k": 3})
    hits = r.retrieve({"question": "Solve this triangle area geometry problem", "state": "more triangle"}, "math")
    assert [h.id for h in hits] == ["m0/p0/d1/s2", "m1/p0/d1/s2"]
    assert all(has_branch_trials(paired_index.records[h.id]) for h in hits)
    assert hits[0].text.endswith("From this state: CONTINUE solved 1/2 (avg 900 tok) | "
                                 "BRANCH solved 2/2 (avg 1,700 tok)")
    assert "SECRET_ANSWER" not in hits[0].text and len(hits[0].text) <= CFG["max_chars_per_memory"]
    assert r.branch_aggregate(hits) == "Across these 2 similar states: CONTINUE solved 2/4, BRANCH solved 4/4"
    rr = Retriever(paired_index, FakeEncoder(), "branch_random", CFG)
    assert {h.id for h in rr.retrieve({"question": "x", "state": "y"}, "math")} <= {h.id for h in hits}
    rec = paired_index.records["m0/p0/d1/s2"]
    rec.recent_trace = "w " * 1000
    assert len(render_branch_evidence(rec, 200)) <= 200


def test_gate_with_memory_shows_evidence_only_to_gate(paired_index):
    retr = Retriever(paired_index, FakeEncoder(), "branch", CFG)
    jev, policy = gate_policy(["NO_BRANCH", "CONTINUE"], mode="memory", retriever=retr)
    st = state_with_steps(2)
    run(policy(st, 0, Budget(), ALL3))
    gate_view, main_view = jev.sent[0][0], jev.sent[1][0]
    assert len(gate_view["retrieved_experiences"]) == 3                 # 2 states + aggregate line
    assert gate_view["retrieved_experiences"][-1].startswith("Across these 2 similar states")
    assert main_view["retrieved_experiences"] == []
    assert st.branch_gate_log[0]["memory"]["mode"] == "branch" and st.totals()["retrieval_calls"] == 1


def test_gate_config_validation():
    with pytest.raises(ValueError, match="branch_gate.mode"):
        make_jev_policy({"branch_gate": {"mode": "bogus"}}, jev=FakeJev([]))
    with pytest.raises(ValueError, match="domain"):
        make_jev_policy({"branch_gate": {"mode": "memory"}}, jev=FakeJev([]))
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_jev_policy({"branch_gate": {"mode": "none"}, "memory": "state", "domain": "math"}, jev=FakeJev([]))
    make_jev_policy({"branch_gate": {"mode": "none"}}, jev=FakeJev([]))   # no retrieval -> no domain needed


def test_g_configs_equal_b2_except_branch_gate():
    def strip(path):
        m = load_config(path)["method"]
        for k in ("name", "description"):
            m.pop(k)
        return m["controller"].pop("branch_gate", None), m
    assert strip("configs/methods/b2_jev_adaptive.yaml")[0] is None
    b2 = strip("configs/methods/b2_jev_adaptive.yaml")[1]
    for name, mode in [("g_jev_branch_memory", "memory"), ("g_jev_branch_nomem", "none"),
                       ("g_jev_branch_random", "random")]:
        g, m = strip(f"configs/methods/{name}.yaml")
        assert g["mode"] == mode and m == b2, name
