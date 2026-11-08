"""Sequential CoT baselines. B0a: native thinking-mode CoT (Qwen reasons on its own)."""

from __future__ import annotations

from typing import Any

from egpc.data.gsm8k import Problem
from egpc.executor.llm_client import ExecutorClient
from egpc.selection.answer_extraction import extract_answer, is_correct


def build_native_cot_messages(question: str, suffix: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"{question}\n{suffix}"}]


async def run_native_cot(problem: Problem, client: ExecutorClient, method_cfg: dict[str, Any],
                         seed: int) -> dict[str, Any]:
    messages = build_native_cot_messages(problem.question, method_cfg["prompt_suffix"])
    gen = await client.chat(messages, seed=seed)
    # Answer is taken from the final response only; if thinking ran out of budget there is no
    # final response, and we fall back to the reasoning text (flagged via answer_source).
    pred = extract_answer(gen.content)
    source = "content"
    if pred is None and gen.reasoning:
        pred, source = extract_answer(gen.reasoning), "reasoning_fallback"
    return {
        "id": problem.id,
        "question": problem.question,
        "gold": problem.gold,
        "pred": pred,
        "correct": is_correct(pred, problem.gold),
        "answer_source": source if pred is not None else None,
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
