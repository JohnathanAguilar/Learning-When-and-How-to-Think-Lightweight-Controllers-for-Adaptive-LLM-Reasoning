"""Sequential CoT baselines.

B0a native_cot:   Qwen3 thinking mode on; question + short suffix.
B0b prompted_cot: thinking off; explicit step-by-step prompt (prompts/baselines/standard_cot.txt).
Both run through run_cot; the method config decides prompt and executor settings.
"""

from __future__ import annotations

from typing import Any

from egpc.data.gsm8k import Problem
from egpc.executor.llm_client import ExecutorClient
from egpc.selection.math_grader import GSM8KGrader
from egpc.utils.config import ROOT


def build_user_content(question: str, method_cfg: dict[str, Any]) -> str:
    if method_cfg.get("prompt_file"):
        template = (ROOT / method_cfg["prompt_file"]).read_text()
        return template.replace("{question}", question).strip()
    return f"{question}\n{method_cfg['prompt_suffix']}"


def build_messages(question: str, method_cfg: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": build_user_content(question, method_cfg)}]


async def run_cot(problem: Problem, client: ExecutorClient, method_cfg: dict[str, Any], seed: int,
                  grader=None) -> dict[str, Any]:
    grader = grader or GSM8KGrader()
    gen = await client.chat(build_messages(problem.question, method_cfg), seed=seed)
    # Answer comes from the final response; if thinking ran out of budget there is no final
    # response, so fall back to the reasoning text (flagged via answer_source).
    pred = grader.extract(gen.content)
    source = "content"
    if pred is None and gen.reasoning:
        pred, source = grader.extract(gen.reasoning), "reasoning_fallback"
    correct, grade_method = grader.grade(pred, problem.gold)
    return {
        "id": problem.id,
        "question": problem.question,
        "gold": problem.gold,
        "pred": pred,
        "correct": correct,
        "grade_method": grade_method,
        "answer_source": source if pred is not None else None,
        **{k: v for k, v in problem.meta.items()},
        "seed": seed,
        "content": gen.content,
        "reasoning": gen.reasoning,
        "finish_reason": gen.finish_reason,
        "truncated": gen.finish_reason == "length",
        "prompt_tokens": gen.prompt_tokens,
        "completion_tokens": gen.completion_tokens,
        "latency_s": round(gen.latency_s, 3),
        "error": gen.error,
    }


run_native_cot = run_cot  # backwards-compatible name
