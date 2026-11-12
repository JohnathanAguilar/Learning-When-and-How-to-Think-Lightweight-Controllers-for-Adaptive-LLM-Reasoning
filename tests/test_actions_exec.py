import asyncio

import pytest

from egpc.actions import Action
from egpc.actions_exec import answer_path, branch_path, close_boxed, parse_choice, parse_verdict, verify_step
from egpc.budget import Budget
from egpc.executor.llm_client import render_header
from egpc.executor.step_executor import StepExecutor, continue_only, schedule_policy
from egpc.selection.math_grader import MathGrader
from egpc.selection.verifier import select_answer
from egpc.state import ReasoningState, Step
from tests.fakes import FakeClient


def run(coro):
    return asyncio.run(coro)


def new_state(n_steps=0):
    st = ReasoningState(problem_id="p1", question="What is 2+3?", header=render_header("Q"))
    for i in range(n_steps):
        st.path(0).steps.append(Step(idx=i, text=f"line {i}\n\n", completion_tokens=50))
    return st


# ---------------------------------------------------------------- parsers

@pytest.mark.parametrize("text,expected", [
    ("REASON: 2+3 is 5.\nVERDICT: CORRECT", ("CORRECT", "2+3 is 5.", True)),
    ("REASON: wrong sum\nVERDICT: **incorrect**", ("INCORRECT", "wrong sum", True)),
    ("VERDICT: CORRECT\n...\nVERDICT: UNCERTAIN", ("UNCERTAIN", "", True)),
    ("I think it is fine.", ("UNCERTAIN", "", False)),
    ("", ("UNCERTAIN", "", False)),
])
def test_parse_verdict(text, expected):
    assert parse_verdict(text) == expected


def test_parse_choice_and_close_boxed():
    assert parse_choice("analysis...\nCHOICE: B") == "B"
    assert parse_choice("CHOICE: (A)") == "A"
    assert parse_choice("I pick the first one") is None
    assert close_boxed("\\frac{1}{2}} \\text{ cm}") == ("\\frac{1}{2}", True)
    assert close_boxed("42}") == ("42", True)
    assert close_boxed("\\sqrt{2") == ("\\sqrt{2", False)


# ---------------------------------------------------------------- VERIFY

def test_verify_appends_note_without_rewriting():
    st = new_state(2)
    before = st.path(0).prefix()
    fc = FakeClient(chat_script=[("REASON: 3*4 is 12, not 14.\nVERDICT: INCORRECT", 20)])
    b = Budget()
    meta = run(verify_step(fc, st, 0, b, seed=0, cfg={}))
    p = st.path(0)
    assert meta["target"] == 1 and meta["verdict"] == "INCORRECT" and meta["parse_ok"]
    assert p.prefix().startswith(before)                                  # earlier text untouched
    assert p.steps[-1].origin == "VERIFY" and "Check of step 1: this step contains an error" in p.steps[-1].text
    assert "[Step 1] line 1" in fc.chat_prompts[0] and "Check ONLY [Step 1]" in fc.chat_prompts[0]
    assert b.used_completion_tokens == 20 and st.call_log[-1]["kind"] == "VERIFY"


def test_verify_unparseable_is_uncertain():
    st = new_state(1)
    fc = FakeClient(chat_script=[("looks fine to me", 5)])
    meta = run(verify_step(fc, st, 0, Budget(), seed=0, cfg={}))
    assert meta["verdict"] == "UNCERTAIN" and not meta["parse_ok"]
    assert "uncertain" in st.path(0).steps[-1].text


# ---------------------------------------------------------------- ANSWER

def test_answer_finalizes_with_balanced_box():
    st = new_state(2)
    fc = FakeClient([("\\frac{5}{2}} \\text{ units}", 9, "stop")])
    meta = run(answer_path(fc, st, 0, Budget(), seed=0, cfg={}, forced=False))
    p = st.path(0)
    assert meta["closed"] and p.finished and p.finish_reason == "answer"
    assert p.prefix().endswith("line 1\n\nTherefore, the final answer is $\\boxed{\\frac{5}{2}}$")
    assert MathGrader().extract(p.prefix()) == "\\frac{5}{2}"
    assert fc.prompts[0].endswith("Therefore, the final answer is $\\boxed{")


def test_answer_prefers_later_complete_box():
    st = new_state(1)
    fc = FakeClient([("2(a + b + c)} = 2 \\times 1 = \\boxed{2}", 15, "stop")])
    run(answer_path(fc, st, 0, Budget(), seed=0, cfg={}, forced=False))
    assert MathGrader().extract(st.path(0).prefix()) == "2"


def test_answer_skipped_when_already_boxed():
    st = new_state(1)
    st.path(0).steps.append(Step(idx=1, text="So \\boxed{5}", end="eos"))
    st.path(0).finished, st.path(0).finish_reason = True, "eos"
    fc = FakeClient()
    assert run(answer_path(fc, st, 0, Budget(), seed=0, cfg={}, forced=True)) == {"skipped": True}
    assert fc.prompts == []


# ---------------------------------------------------------------- BRANCH + run_problem

def test_branch_forks_same_prefix_and_both_paths_finish():
    # path 0: step0 -> decision1 BRANCH -> both paths continue to EOS
    script = [("a\n\n", 130, "stop"),            # path0 step0
              ("b0\n\n", 130, "stop"),           # path0 step1 (post_branch)
              ("c0 \\boxed{5}", 10, "eos"),      # path0 step2
              ("b1\n\n", 130, "stop"),           # path1 step1
              ("c1 \\boxed{5}", 10, "eos")]      # path1 step2
    fc = FakeClient(script)
    st, b = new_state(), Budget()
    policy = schedule_policy({1: "BRANCH"})
    run(StepExecutor(fc, {"step_tokens": 120}).run_problem(st, b, policy, seed=0))
    assert len(st.paths) == 2 and b.forks_used == 1
    p0, p1 = st.path(0), st.path(1)
    assert p1.parent == (0, 1) and p1.steps[0].text == p0.steps[0].text == "a\n\n"
    assert p0.finished and p1.finished
    first_calls = {c["path"]: c for c in st.call_log if c["step"] == 1 and c["call"] == 0}
    assert first_calls[0]["prompt_sha1"] == first_calls[1]["prompt_sha1"]   # same checkpoint prefix
    assert Action.BRANCH.value in [a["action"] for a in st.action_log]


def test_branch_steer_mode_adds_note():
    st = new_state(1)
    pid = branch_path(st, 0, Budget(), {"branch_mode": "steer"})
    assert st.path(pid).steps[-1].origin == "BRANCH"
    assert "different approach" in st.path(pid).steps[-1].text


def test_initial_paths_two_gives_independent_paths():
    fc = FakeClient([("x \\boxed{1}", 10, "eos"), ("y \\boxed{2}", 10, "eos")])
    st, b = new_state(), Budget(max_completion_tokens=8192, max_path_tokens=4096)
    run(StepExecutor(fc).run_problem(st, b, continue_only, seed=0, initial_paths=2))
    assert len(st.paths) == 2 and st.path(1).parent == (0, 0)
    assert fc.prompts[0] == fc.prompts[1] == st.header and fc.seeds[0] != fc.seeds[1]
    assert b.path_used[0] == 10 and b.path_used[1] == 10


def test_masked_branch_falls_back_to_continue():
    fc = FakeClient([("a\n\n", 130, "stop"), ("b \\boxed{1}", 10, "eos")])
    st = new_state()
    b = Budget(enabled_actions=["CONTINUE", "VERIFY", "ANSWER"])
    run(StepExecutor(fc, {"step_tokens": 120}).run_problem(st, b, schedule_policy({1: "BRANCH"}), seed=0))
    assert len(st.paths) == 1
    assert any(a.get("ineligible") and a["action"] == "BRANCH" for a in st.action_log)


def test_scheduled_verify_then_answer():
    fc = FakeClient([("a\n\n", 130, "stop"), ("ANSWER 7}", 3, "stop")],
                    chat_script=[("REASON: ok\nVERDICT: CORRECT", 8)])
    st = new_state()
    run(StepExecutor(fc, {"step_tokens": 120}).run_problem(st, Budget(), schedule_policy({1: "VERIFY", 2: "ANSWER"}), 0))
    p = st.path(0)
    assert [s.origin for s in p.steps] == ["CONTINUE", "VERIFY", "ANSWER"]
    assert p.finish_reason == "answer" and MathGrader().extract(p.prefix()) == "ANSWER 7"


# ---------------------------------------------------------------- selector

def two_path_state():
    st = new_state()
    st.path(0).steps.append(Step(idx=0, text="sol A \\boxed{5}", end="eos"))
    st.path(0).finish_reason = "eos"
    st.fork(0, 0).steps.append(Step(idx=0, text="sol B \\boxed{6}", end="eos"))
    return st


@pytest.mark.parametrize("preds,case,path", [
    ({0: "5", 1: "5.0"}, "agree", 0),
    ({0: None, 1: "6"}, "one_missing", 1),
    ({0: None, 1: None}, "none", 0),
    ({0: "5"}, "single", 0),
])
def test_selector_without_judge(preds, case, path):
    fc = FakeClient()
    sel = run(select_answer(fc, two_path_state(), preds, MathGrader(), seed=0))
    assert sel["case"] == case and sel["path"] == path and fc.chat_prompts == []


def test_selector_judges_disagreement_and_maps_order():
    st = two_path_state()
    fc = FakeClient(chat_script=[("A is right.\nCHOICE: B", 30)])
    sel = run(select_answer(fc, st, {0: "5", 1: "6"}, MathGrader(), seed=3))
    assert sel["case"] == "judged" and sel["path"] == sel["order"][1]
    assert sel["pred"] == {0: "5", 1: "6"}[sel["path"]] and st.call_log[-1]["kind"] == "SELECT"


def test_selector_unparseable_judge_falls_back_to_natural_finish():
    st = two_path_state()
    st.path(1).finish_reason = "budget_forced"
    fc = FakeClient(chat_script=[("hmm, hard to say", 30)])
    sel = run(select_answer(fc, st, {0: "5", 1: "6"}, MathGrader(), seed=0))
    assert sel["case"] == "fallback" and sel["path"] == 0


@pytest.mark.parametrize("grader_kind,stem", [
    ("math_train", "Therefore, the final answer is $\\boxed{"),
    ("gpqa_dev", "Therefore, the letter of the correct choice (A, B, C, or D) is $\\boxed{"),
    ("game24", "Therefore, the final expression is $\\boxed{"),
])
def test_answer_uses_task_stem(grader_kind, stem):
    from egpc.selection.math_grader import grader_for
    g = grader_for(grader_kind)
    assert g.answer_stem == stem
    st = new_state(1)
    fc = FakeClient([("B}", 2, "stop")])
    run(answer_path(fc, st, 0, Budget(), seed=0, cfg={"answer_stem": g.answer_stem}, forced=False))
    assert fc.prompts[0].endswith(stem) and st.path(0).prefix().endswith(stem + "B}$")


def test_soft_answer_finishes_when_model_boxes():
    st = new_state(2)
    fc = FakeClient([("5 * 3 = 15, so the answer is \\boxed{15}.", 20, "eos")])
    meta = run(answer_path(fc, st, 0, Budget(), seed=0, cfg={"answer_mode": "soft"}, forced=False))
    p = st.path(0)
    assert meta["soft"] and p.finish_reason == "answer" and len(fc.prompts) == 1
    assert "Let me finish the calculation" in p.steps[-1].text and MathGrader().extract(p.prefix()) == "15"


def test_soft_answer_falls_back_to_stem():
    st = new_state(2)
    fc = FakeClient([("Still working on it...", 256, "length"), ("42}", 3, "stop")])
    run(answer_path(fc, st, 0, Budget(), seed=0, cfg={"answer_mode": "soft"}, forced=False))
    p = st.path(0)
    assert [s.end for s in p.steps[-2:]] == ["soft_answer", "answer"] and MathGrader().extract(p.prefix()) == "42"


def test_forced_answer_skips_soft_finish():
    st = new_state(2)
    fc = FakeClient([("7}", 2, "stop")])
    run(answer_path(fc, st, 0, Budget(), seed=0, cfg={"answer_mode": "soft"}, forced=True))
    assert len(fc.prompts) == 1 and fc.prompts[0].endswith("$\\boxed{")


def test_answer_min_steps_rule():
    from egpc.budget import eligible_actions
    b = Budget(answer_min_steps=3)
    assert Action.ANSWER not in eligible_actions(new_state(2), 0, b)
    assert Action.ANSWER in eligible_actions(new_state(3), 0, b)
    done = new_state(1)
    done.path(0).finished = True
    assert eligible_actions(done, 0, b) == [Action.ANSWER]


class FakeJevNoul:
    def __init__(self, p, error=None):
        self.p, self.error, self.sent = p, error, []

    async def noul(self, state, instructions, *, criteria=None, question_name="q"):
        from egpc.controller.jev_client import JevNoul
        self.sent.append((state, instructions, criteria, question_name))
        if self.error:
            return JevNoul(p_true=None, error=self.error)
        return JevNoul(p_true=self.p, model="jev-1.14.0", input_tokens=700, cost_usd=700 * 0.042 / 1e6, latency_s=0.1)


@pytest.mark.parametrize("p,verdict,phrase", [(0.05, "INCORRECT", "may contain an error"),
                                              (0.15, "INCORRECT", "may contain an error"),
                                              (0.16, "CORRECT", "looks correct")])
def test_jev_verify_threshold_note_and_no_qwen_tokens(p, verdict, phrase):
    from egpc.actions_exec import JEV_VERIFY_INSTRUCTIONS
    st = new_state(3)
    st.path(0).steps.insert(1, Step(idx=1, text="(note)\n\n", origin="VERIFY"))   # non-reasoning step in path
    for i, s in enumerate(st.path(0).steps):
        s.idx = i
    jev, b, fc = FakeJevNoul(p), Budget(), FakeClient()
    meta = run(verify_step(fc, st, 0, b, seed=0, cfg={"verify_mode": "jev", "verify_jev_threshold": 0.15,
                                                      "_jev_client": jev}))
    view, instr, crit, qname = jev.sent[0]
    assert meta["verdict"] == verdict and meta["mode"] == "jev" and meta["p_correct"] == p
    assert phrase in st.path(0).steps[-1].text and st.path(0).steps[-1].origin == "VERIFY"
    assert b.used_completion_tokens == 0 and fc.chat_prompts == [] and st.call_log == []
    assert instr == JEV_VERIFY_INSTRUCTIONS and qname == "step_correct"
    assert view["step_to_check"].startswith("[Step 2] line 2")            # reasoning steps relabelled 0..n-1
    assert "(note)" not in view["solution_so_far"]
    log = st.jev_verify_log[0]
    assert log["verdict"] == verdict and log["input_tokens"] == 700
    assert st.totals()["jev_verify_calls"] == 1 and st.totals()["jev_calls"] == 1


def test_jev_verify_error_is_uncertain():
    st = new_state(2)
    meta = run(verify_step(FakeClient(), st, 0, Budget(), seed=0,
                           cfg={"verify_mode": "jev", "_jev_client": FakeJevNoul(None, error="HTTP 529")}))
    assert meta["verdict"] == "UNCERTAIN" and not meta["parse_ok"]
    assert "could not be checked" in st.path(0).steps[-1].text
