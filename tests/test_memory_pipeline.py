"""Memory pipeline: leakage guard, transition builder, paired-trial rebuild (all offline)."""

import asyncio

import pytest

from egpc.controller.jev_controller import make_jev_policy
from egpc.data.gsm8k import Problem
from egpc.data.leakage import LeakageError, check_disjoint
from egpc.executor.calls import prompt_sha1
from egpc.memory.branch_trials import TrialError, forced_first, rebuild, select_prefixes, trial_seed
from egpc.memory.schema import MemoryRecord
from egpc.memory.trajectory_builder import transitions_from_prediction
from egpc.methods.stepwise import run_stepwise
from egpc.selection.math_grader import grader_for
from egpc.utils.config import load_config
from tests.fakes import FakeClient
from tests.test_jev_controller import FakeJev

METHOD = {"name": "t", "policy": "jev", "prompt_suffix": "", "stepwise": {"step_tokens": 100},
          "actions": {"answer_mode": "forced", "backtrack_mode": "one_checkpoint"},
          "budget": {"max_completion_tokens": 2000, "max_path_tokens": 1000,
                     "enabled_actions": ["CONTINUE", "BRANCH", "BACKTRACK", "ANSWER"]}}
PROBLEM = Problem(id="mathtrain_0001", question="What is 2+3?", gold="5", gold_solution="", meta={"level": 1})


def run(coro):
    return asyncio.run(coro)


def on_policy_record():
    """first step, d0 CONTINUE, d1 BACKTRACK (to checkpoint 1), regen step 1, d2 CONTINUE -> eos with answer."""
    client = FakeClient([("Step A.\n\n", 110, "stop"), ("Step B wrong.\n\n", 110, "stop"),
                         ("Step B fixed.\n\n", 110, "stop"), ("So $\\boxed{5}$.", 20, "eos")])
    policy = make_jev_policy({}, jev=FakeJev(["CONTINUE", "BACKTRACK", "CONTINUE"]))
    rec = run(run_stepwise(PROBLEM, client, METHOD, 7, grader_for("math_train"), policy=policy))
    return rec, client


def test_builder_one_record_per_jev_decision_with_time_correct_prefixes():
    rec, _ = on_policy_record()
    assert rec["correct"] and rec["error"] is None
    mems = transitions_from_prediction(rec, "math", {"executor_model": "m", "actions_frozen_version": "v"})
    assert [m.action_taken for m in mems] == ["CONTINUE", "BACKTRACK", "CONTINUE"]
    d0, d1, d2 = mems
    assert d0.prefix_steps == ["Step A.\n\n"] and d0.previous_actions == ["CONTINUE"]
    assert d1.prefix_steps == ["Step A.\n\n", "Step B wrong.\n\n"] and not d1.after_backtrack   # original steps
    assert d1.action_target_step == 1 and d1.action_detail["n_discarded_steps"] == 1
    assert d2.prefix_steps == ["Step A.\n\n", "Step B fixed.\n\n"] and d2.after_backtrack
    assert d2.previous_actions == ["CONTINUE", "CONTINUE", "BACKTRACK", "CONTINUE"]
    assert len({m.state_id for m in mems}) == 3                     # d1 and d2 both sit at s2
    assert d0.tokens_from_state == 110 + 110 + 20 and d2.tokens_from_state == 20
    assert all(m.downstream_final_answer_correct and m.problem_meta == {"level": 1} for m in mems)
    assert MemoryRecord.from_json(d1.to_json()) == d1


def test_rebuild_reproduces_prefix_budget_and_history():
    rec, client = on_policy_record()
    d0, d1, _ = transitions_from_prediction(rec, "math", {})
    st, budget, fid = rebuild(rec, d0, METHOD)
    assert fid["fidelity"] == "prompt_hash" and prompt_sha1(st.prompt_for(0)) == prompt_sha1(client.prompts[1])
    assert budget.remaining_for(0) == d0.remaining_budget_tokens and budget.decisions[0] == 0
    st1, b1, fid1 = rebuild(rec, d1, METHOD)          # pre-backtrack state: the original (later discarded) step
    assert st1.path(0).prefix() == "Step A.\n\nStep B wrong.\n\n" and fid1["fidelity"] == "unchecked"
    assert b1.remaining_for(0) == d1.remaining_budget_tokens and b1.decisions[0] == 1
    assert [a["action"] for a in st1.action_log] == d1.previous_actions


def test_forced_trial_resumes_from_prefix_with_new_seeds():
    rec, orig = on_policy_record()
    d1 = transitions_from_prediction(rec, "math", {})[1]
    st, budget, _ = rebuild(rec, d1, METHOD)
    client = FakeClient([("So $\\boxed{5}$.", 20, "eos")])
    seed = trial_seed(0, d1, "CONTINUE", 0)
    out = run(run_stepwise(PROBLEM, client, METHOD, seed, grader_for("math_train"), state=st, budget=budget,
                           policy=forced_first("CONTINUE", make_jev_policy({}, jev=FakeJev([])))))
    assert out["correct"] and out["completion_tokens"] == 20            # only tokens generated after the state
    assert client.prompts[0] == rec["state"]["header"] + "Step A.\n\nStep B wrong.\n\n"   # the d1 state
    assert client.seeds[0] not in orig.seeds
    with pytest.raises(TrialError):
        d0 = transitions_from_prediction(rec, "math", {})[0]
        st0, b0, _ = rebuild(rec, d0, METHOD)
        run(run_stepwise(PROBLEM, FakeClient([]), METHOD, 1, grader_for("math_train"), state=st0, budget=b0,
                         policy=forced_first("BACKTRACK", make_jev_policy({}, jev=FakeJev([])))))  # needs 2 steps


def test_select_prefixes_balanced_and_one_per_problem():
    recs = []
    for i in range(20):
        for j in range(3):
            recs.append(MemoryRecord(record_id=f"p{i}/p0/d{j}/s{j + 1}", state_id=f"p{i}/p0/d{j}/s{j + 1}",
                                     problem_id=f"p{i}", domain="math", decision_index=j, n_steps=j + 1,
                                     previous_actions=["CONTINUE"] * (j + 1), action_taken="CONTINUE",
                                     eligible=["CONTINUE", "BRANCH", "ANSWER"],
                                     downstream_final_answer_correct=i % 2 == 0))
    chosen = select_prefixes(recs, 10, 0)
    assert len(chosen) == 10 and len({r.problem_id for r in chosen}) == 10
    assert sum(r.downstream_final_answer_correct for r in chosen) == 5
    assert select_prefixes(recs, 10, 0) == chosen                         # seeded


def P(i, q, **meta):
    return Problem(id=i, question=q, gold="", gold_solution="", meta=meta)


def test_leakage_guard_catches_ids_text_and_game24_multisets():
    protected = {"test": [P("t1", "Compute 2+2."), P("game24_0900", "x", numbers="1 2 3 4")]}
    assert check_disjoint([P("m1", "Compute 3+3.")], protected)["memory"] == 1
    with pytest.raises(LeakageError, match="id"):
        check_disjoint([P("t1", "other")], protected)
    with pytest.raises(LeakageError, match="text"):
        check_disjoint([P("m2", "  compute   2+2. ")], protected)
    with pytest.raises(LeakageError, match="game24"):
        check_disjoint([P("game24_0100", "y", numbers="1 2 3 4")], protected)
    gpqa = "Which is right?\n\n(A) x\n(B) y"
    with pytest.raises(LeakageError, match="text"):                   # GPQA: compared on the stem only
        check_disjoint([P("m3", "Which is right?\n\n(A) y\n(B) x")], {"gpqa": [P("g", gpqa)]})


def test_frozen_v2_enables_one_checkpoint_backtrack():
    m = load_config("configs/methods/b2_jev_adaptive.yaml")["method"]
    assert m["frozen_actions"]["version"] == "2026-11-26-v2"
    assert m["budget"]["enabled_actions"] == ["CONTINUE", "BRANCH", "BACKTRACK", "ANSWER"]
    assert m["actions"]["backtrack_mode"] == "one_checkpoint" and m["budget"]["max_backtracks_per_path"] == 1


def test_select_prefixes_excludes_earlier_problems():
    recs = [MemoryRecord(record_id=f"p{i}/p0/d0/s1", state_id=f"p{i}/p0/d0/s1", problem_id=f"p{i}", domain="math",
                         n_steps=1, previous_actions=["CONTINUE"], action_taken="CONTINUE",
                         eligible=["CONTINUE", "BRANCH", "ANSWER"], downstream_final_answer_correct=i % 2 == 0)
            for i in range(10)]
    chosen = select_prefixes(recs, 10, 0, exclude_problem_ids={"p0", "p1", "p2"})
    assert len(chosen) == 7 and not {"p0", "p1", "p2"} & {r.problem_id for r in chosen}
