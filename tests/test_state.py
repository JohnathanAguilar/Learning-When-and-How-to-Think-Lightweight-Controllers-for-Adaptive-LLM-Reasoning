import pytest

from egpc.actions import Action
from egpc.budget import Budget, eligible_actions
from egpc.state import ReasoningPath, ReasoningState, Step


def mk_state(n_steps=3):
    st = ReasoningState(problem_id="p", question="Q?", header="<H>")
    for i in range(n_steps):
        st.path(0).steps.append(Step(idx=i, text=f"s{i}\n\n", completion_tokens=10))
    return st


def test_prefix_checkpoints_and_prompt():
    st = mk_state(3)
    p = st.path(0)
    assert p.prefix() == "s0\n\ns1\n\ns2\n\n" and p.prefix(1) == "s0\n\n"
    assert p.checkpoint_ids() == [0, 1, 2, 3]
    assert st.prompt_for(0) == "<H>" + p.prefix() and st.prompt_for(0, 2) == "<H>s0\n\ns1\n\n"


def test_rollback_records_discarded():
    st = mk_state(3)
    st.path(0).finished = True
    st.rollback(0, 1, reason="verify failed")
    p = st.path(0)
    assert p.prefix() == "s0\n\n" and not p.finished
    assert [s["text"] for s in st.discarded[0]["steps"]] == ["s1\n\n", "s2\n\n"]
    with pytest.raises(ValueError):
        p.truncate_to(5)


def test_fork_shares_prefix_and_is_independent():
    st = mk_state(3)
    new = st.fork(0, 2)
    assert new.path_id == 1 and new.parent == (0, 2) and new.prefix() == st.path(0).prefix(2)
    new.steps.append(Step(idx=2, text="alt\n\n"))
    assert st.path(0).steps[2].text == "s2\n\n"          # deep copy: original untouched


def test_serialization_round_trip():
    st = mk_state(2)
    st.fork(0, 1)
    st.log_action(0, "CONTINUE", source="policy")
    st.call_log.append({"prompt_tokens": 5, "cached_tokens": 3, "completion_tokens": 7})
    back = ReasoningState.from_json(st.to_json())
    assert back.to_dict() == st.to_dict()
    assert back.path(1).parent == (0, 1) and isinstance(back.path(0).steps[0], Step)
    assert back.totals() == {"n_calls": 1, "completion_tokens": 7, "prompt_tokens": 5,
                             "cached_prompt_tokens": 3, "uncached_prompt_tokens": 2,
                             "controller_calls": 0, "controller_input_tokens": 0, "controller_latency_s": 0,
                             "jev_calls": 0, "jev_input_tokens": 0, "jev_cost_usd": 0, "jev_latency_s": 0,
                             "jev_verify_calls": 0, "jev_verify_cost_usd": 0,
                             "backtrack_jev_calls": 0, "backtrack_jev_cost_usd": 0,
                             "discarded_completion_tokens": 0, "retrieval_calls": 0, "retrieval_latency_s": 0}


def test_controller_view_shape():
    st = mk_state(2)
    v = st.controller_view(0, 900, memories=["m"])
    assert set(v) == {"problem", "recent_trace", "current_checkpoint_ids", "previous_actions",
                      "remaining_budget_tokens", "retrieved_experiences"}
    assert v["current_checkpoint_ids"] == [0, 1, 2] and v["remaining_budget_tokens"] == 900


ALL5 = ["CONTINUE", "VERIFY", "BACKTRACK", "BRANCH", "ANSWER"]


@pytest.mark.parametrize("n,enabled,expected", [
    (0, None, ["CONTINUE", "ANSWER"]),
    (1, None, ["CONTINUE", "VERIFY", "BRANCH", "ANSWER"]),
    (2, None, ["CONTINUE", "VERIFY", "BRANCH", "ANSWER"]),            # BACKTRACK masked by default
    (2, ALL5, ["CONTINUE", "VERIFY", "BACKTRACK", "BRANCH", "ANSWER"]),
    (2, ["CONTINUE", "VERIFY", "ANSWER"], ["CONTINUE", "VERIFY", "ANSWER"]),  # A1: BRANCH masked
])
def test_eligibility_by_progress_and_mask(n, enabled, expected):
    b = Budget(enabled_actions=enabled) if enabled else Budget()
    assert [a.value for a in eligible_actions(mk_state(n), 0, b)] == expected


def test_verify_needs_new_reasoning_and_per_path_cap():
    st = mk_state(2)
    st.path(0).steps.append(Step(idx=2, text="(Check)\n\n", origin="VERIFY"))
    assert Action.VERIFY not in eligible_actions(st, 0, Budget())
    b = Budget(max_path_tokens=50)
    b.charge(50, path_id=0)
    assert eligible_actions(st, 0, b) == [Action.ANSWER] and b.remaining_for(1) == 50


def test_eligibility_limits():
    st = mk_state(2)
    b = Budget()
    st.fork(0, 1)
    assert Action.BRANCH not in eligible_actions(st, 0, b)          # 2 paths already
    b2 = Budget(max_completion_tokens=10, used_completion_tokens=10)
    assert eligible_actions(mk_state(2), 0, b2) == [Action.ANSWER]  # budget exhausted
    done = mk_state(2)
    done.path(0).finished = True
    assert eligible_actions(done, 0, Budget()) == [Action.ANSWER]
    b3 = Budget(forks_used=1)
    assert Action.BRANCH not in eligible_actions(mk_state(2), 0, b3)
