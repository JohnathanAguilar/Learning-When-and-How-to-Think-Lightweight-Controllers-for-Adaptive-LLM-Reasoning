import asyncio

import pytest

from egpc.actions import Action
from egpc.budget import Budget
from egpc.executor.llm_client import Generation, render_header
from egpc.executor.step_executor import ExecutorError, StepExecutor, continue_only, prompt_sha1
from egpc.state import ReasoningState


class FakeClient:
    """Replays scripted paragraphs: (text, tokens, how) with how in {'stop','eos','length'}."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts, self.seeds, self.max_tokens = [], [], []

    async def complete(self, prompt, *, max_tokens, stop=None, seed=None, include_stop=True):
        self.prompts.append(prompt)
        self.seeds.append(seed)
        self.max_tokens.append(max_tokens)
        if not self.script:
            return Generation("", "", None, 0, 0, 0.0, error="script exhausted")
        text, tok, how = self.script.pop(0)
        finish, stop_reason = {"stop": ("stop", "\n\n"), "eos": ("stop", None), "length": ("length", None)}[how]
        return Generation(text, "", finish, len(prompt), tok, 0.01, cached_tokens=len(prompt) // 2,
                          stop_reason=stop_reason)


def new_state():
    return ReasoningState(problem_id="p1", question="Q", header=render_header("Q"))


def run(coro):
    return asyncio.run(coro)


def test_render_header_matches_qwen3_template():
    assert render_header("Q") == "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_step_groups_paragraphs_until_step_tokens():
    fc = FakeClient([("a\n\n", 50, "stop"), ("b\n\n", 50, "stop"), ("c\n\n", 30, "stop"), ("d\n\n", 10, "stop")])
    st, b = new_state(), Budget()
    step = run(StepExecutor(fc, {"step_tokens": 120}).generate_step(st, 0, b, seed=0))
    assert step.text == "a\n\nb\n\nc\n\n" and step.n_paragraphs == 3 and step.end == "boundary"
    assert b.used_completion_tokens == 130
    # each call resumes from header + exact prefix so far
    assert fc.prompts == [st.header, st.header + "a\n\n", st.header + "a\n\nb\n\n"]
    assert [c["prompt_sha1"] for c in st.call_log] == [prompt_sha1(p) for p in fc.prompts]


def test_eos_finishes_path():
    fc = FakeClient([("a\n\n", 50, "stop"), ("\\boxed{3}", 20, "eos")])
    st = new_state()
    step = run(StepExecutor(fc).generate_step(st, 0, Budget(), seed=0))
    assert step.end == "eos" and st.path(0).finished and st.path(0).finish_reason == "eos"


def test_budget_caps_max_tokens_and_ends_path():
    fc = FakeClient([("a\n\n", 60, "stop"), ("bbb", 40, "length")])
    st, b = new_state(), Budget(max_completion_tokens=100)
    run(StepExecutor(fc, {"step_tokens": 500}).run_until_done(st, 0, b, continue_only, seed=0))
    assert fc.max_tokens == [100, 40]
    assert st.path(0).finished and st.path(0).finish_reason == "budget"
    assert st.action_log[-1]["action"] == "ANSWER" and st.action_log[-1]["forced"]


def test_long_paragraph_is_forced_boundary():
    fc = FakeClient([("x" * 10, 512, "length"), ("y\n\n", 5, "stop")])
    st = new_state()
    step = run(StepExecutor(fc, {"step_tokens": 120, "paragraph_max_tokens": 512}).generate_step(st, 0, Budget(), 0))
    assert step.end == "forced" and step.n_paragraphs == 1


def test_continue_only_runs_to_eos_and_logs_actions():
    script = [("p%d\n\n" % i, 60, "stop") for i in range(5)] + [("\\boxed{1}", 10, "eos")]
    fc = FakeClient(script)
    st, b = new_state(), Budget()
    run(StepExecutor(fc, {"step_tokens": 120}).run_until_done(st, 0, b, continue_only, seed=0))
    p = st.path(0)
    assert p.finished and [s.end for s in p.steps] == ["boundary", "boundary", "eos"]
    assert p.prefix().endswith("\\boxed{1}") and st.totals()["completion_tokens"] == 310
    assert [a["source"] for a in st.action_log] == ["first_step", "policy", "policy"]
    assert b.decisions[0] == 2


def test_seeds_are_deterministic_and_distinct():
    def go():
        fc = FakeClient([("a\n\n", 60, "stop"), ("b\n\n", 60, "stop"), ("c", 5, "eos")])
        run(StepExecutor(fc, {"step_tokens": 120}).run_until_done(new_state(), 0, Budget(), continue_only, 7))
        return fc.seeds
    s1, s2 = go(), go()
    assert s1 == s2 and len(set(s1)) == len(s1)


def test_ineligible_action_falls_back_to_continue():
    async def wants_backtrack(state, pid, budget, eligible):
        return Action.BACKTRACK

    fc = FakeClient([("a\n\n", 130, "stop"), ("b", 10, "eos")])
    st = new_state()
    run(StepExecutor(fc, {"step_tokens": 120}).run_until_done(st, 0, Budget(), wants_backtrack, 0))
    assert any(a.get("ineligible") for a in st.action_log)          # 1 step -> BACKTRACK not allowed
    assert st.path(0).finished


def test_executor_error_raises():
    st = new_state()
    with pytest.raises(ExecutorError):
        run(StepExecutor(FakeClient([])).generate_step(st, 0, Budget(), 0))
    assert st.call_log[0]["error"]
