"""End-to-end smoke test of the stepwise executor against the live vLLM server (Week 1 go/no-go).

Checks: (1) our Qwen3 header == tokenizer chat template; (2) generate steps, serialize/reload, resume;
(3) roll back to a checkpoint and continue; (4) fork at a checkpoint and continue both paths;
(5) every executor call's prompt == header + exact path prefix (sha1 compare).

Usage: python scripts/smoke_test.py [--problem-id mathtrain_XXXX]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys

from egpc.budget import Budget
from egpc.data import load_problems
from egpc.data.splits import load_manifest
from egpc.executor.llm_client import ExecutorClient, render_header
from egpc.executor.step_executor import StepExecutor, prompt_sha1
from egpc.methods.standard_cot import build_user_content
from egpc.state import ReasoningState
from egpc.utils.config import load_config

VLLM_PY = "/workspace/venvs/vllm/bin/python"
RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def tokenizer_header(model: str, content: str) -> str:
    code = ("import sys, json; from transformers import AutoTokenizer; "
            "t = AutoTokenizer.from_pretrained(sys.argv[1]); "
            "print(json.dumps(t.apply_chat_template([{'role':'user','content':sys.argv[2]}], tokenize=False, "
            "add_generation_prompt=True, enable_thinking=False)))")
    out = subprocess.run([VLLM_PY, "-c", code, model, content], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def prompts_match_prefixes(state: ReasoningState, calls: list[dict], expected_prompts: list[str]) -> bool:
    return [c["prompt_sha1"] for c in calls] == [prompt_sha1(p) for p in expected_prompts]


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem-id", default=None)
    args = ap.parse_args()

    cfg = load_config("configs/methods/stepwise_fixed_policy.yaml")
    ex_cfg, method = cfg["executor"], cfg["method"]
    ids = load_manifest("math_dev")["ids"]
    problems = {p.id: p for p in load_problems({"kind": "math_train"}) if p.id in set(ids)}
    problem = problems[args.problem_id or ids[0]]
    content = build_user_content(problem.question, method)
    header = render_header(content)

    # 1. header == tokenizer chat template
    check("header matches Qwen3 chat template", tokenizer_header(ex_cfg["model"], content) == header)

    client = ExecutorClient(ex_cfg)
    ex = StepExecutor(client, method["stepwise"])
    budget = Budget.from_cfg(method["budget"])
    st = ReasoningState(problem_id=problem.id, question=problem.question, header=header)

    # 2. three steps, then serialize -> reload -> resume
    for _ in range(3):
        await ex.generate_step(st, 0, budget, seed=0)
    p0 = st.path(0)
    check("generated 3 steps", len(p0.steps) == 3,
          f"tokens/step={[s.completion_tokens for s in p0.steps]} ends={[s.end for s in p0.steps]}")
    # every call so far: prompt == header + prefix of completed steps + paragraphs of the current step
    expected = []
    for s in p0.steps:
        base = st.prompt_for(0, s.idx)
        paras = _paragraphs(s.text, s.n_paragraphs)
        expected += [base + "".join(paras[:i]) for i in range(s.n_paragraphs)]
    check("every call resumed from header + exact prefix", prompts_match_prefixes(st, st.call_log, expected))

    reloaded = ReasoningState.from_json(st.to_json())
    check("serialize/reload is lossless", reloaded.to_dict() == st.to_dict())
    n_before = len(reloaded.call_log)
    await ex.generate_step(reloaded, 0, budget, seed=0)
    first = reloaded.call_log[n_before]
    check("resume after reload uses saved prefix", first["prompt_sha1"] == prompt_sha1(header + p0.prefix()),
          f"prefix_chars={len(p0.prefix())}, cached_tokens={first['cached_tokens']}/{first['prompt_tokens']}")

    # 3. rollback to checkpoint 1 and continue
    rb = ReasoningState.from_json(st.to_json())
    rb.rollback(0, 1, reason="smoke test")
    n_before = len(rb.call_log)
    step = await ex.generate_step(rb, 0, budget, seed=1)
    check("rollback to checkpoint 1 resumes from step 0 only",
          rb.call_log[n_before]["prompt_sha1"] == prompt_sha1(header + p0.prefix(1))
          and len(rb.path(0).steps) == 2 and len(rb.discarded[0]["steps"]) == 2,
          f"new step 1 differs from original: {step.text != p0.steps[1].text}")

    # 4. fork at checkpoint 2 and continue both paths
    fk = ReasoningState.from_json(st.to_json())
    fk.rollback(0, 2, reason="fork point")
    branch = fk.fork(0, 2)
    n_before = len(fk.call_log)
    await asyncio.gather(ex.generate_step(fk, 0, budget, seed=2), ex.generate_step(fk, branch.path_id, budget, seed=2))
    new_calls = fk.call_log[n_before:]
    starts = {c["path"]: c for c in new_calls if c["call"] == 0}
    check("fork: both paths resume from the same checkpoint-2 prefix",
          starts[0]["prompt_sha1"] == starts[branch.path_id]["prompt_sha1"] == prompt_sha1(header + p0.prefix(2)))
    check("fork: continuations are independent samples",
          fk.path(0).steps[2].text != fk.path(branch.path_id).steps[2].text and branch.parent == (0, 2))

    t = st.totals()
    print(f"\ncall log: {t} | budget used {budget.used_completion_tokens}")
    passed = all(ok for _, ok in RESULTS)
    print(f"\nSMOKE TEST: {'PASS' if passed else 'FAIL'} ({sum(ok for _, ok in RESULTS)}/{len(RESULTS)})")
    return 0 if passed else 1


def _paragraphs(text: str, n: int) -> list[str]:
    """Split a step's text back into the n paragraphs generated by n calls (each ends with '\\n\\n'
    except possibly the last)."""
    parts, rest = [], text
    for _ in range(n - 1):
        i = rest.find("\n\n")
        parts.append(rest[: i + 2])
        rest = rest[i + 2:]
    parts.append(rest)
    return parts


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
