"""Learned controller: Qwen3 (thinking disabled) + optional LoRA, as masked categorical heads.

Action head: logits of the digit tokens "1".."5" at the position after "Action: ", masked to the eligible
actions, softmax at temperature tau. Checkpoint head (only with `use_frozen_actions: ckpt`, for BACKTRACK/BRANCH
with >= 2 candidate checkpoints): logits of " A".." H" after "...Action: <d>\\nCheckpoint:". No text is generated,
so every decision is a valid eligible action by construction.

Concurrency: many episodes run concurrently on one asyncio loop; `AsyncBatchScorer` collects their requests
for a few ms and runs one batched no-grad forward in a worker thread, so executor calls keep flowing.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Any

from egpc.actions import ALL_ACTIONS, Action
from egpc.budget import Budget
from egpc.executor.step_executor import Decision
from egpc.rl.grpo import DecisionSample, HeadSample
from egpc.rl.prompt import (ACTION_LABELS, CHECKPOINT_ACTIONS, CKPT_LABELS, action_mask, ckpt_candidates,
                            ckpt_suffix, render_prompt)
from egpc.state import ReasoningState

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def single_token_ids(tokenizer: Any, labels: list[str]) -> list[int]:
    out = []
    for lab in labels:
        ids = tokenizer.encode(lab, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"option label {lab!r} is not a single token: {ids}")
        out.append(ids[0])
    return out


class HFController:
    """Qwen3 causal LM (+ LoRA) scoring option tokens at the last prompt position."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *, adapter: str | None = None, lora: dict | None = None,
                 trainable: bool = False, device: str = "cuda", dtype: str = "bfloat16",
                 grad_checkpointing: bool = True, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ.setdefault("HF_HOME", "/root/.hf_home")
        self.torch = torch
        self.model_name, self.adapter_path, self.device = model_name, adapter, device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=getattr(torch, dtype))
        model.to(device)
        self.has_adapter = False
        if adapter or trainable:
            from peft import LoraConfig, PeftModel, get_peft_model

            if adapter:
                model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
            else:
                lc = dict(lora or {})
                model = get_peft_model(model, LoraConfig(
                    r=int(lc.get("r", 16)), lora_alpha=int(lc.get("alpha", 32)),
                    lora_dropout=float(lc.get("dropout", 0.0)), target_modules=lc.get("targets", LORA_TARGETS),
                    task_type="CAUSAL_LM"))
            self.has_adapter = True
        if trainable and grad_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        model.eval()
        self.model = model
        self.action_option_ids = single_token_ids(self.tokenizer, [ACTION_LABELS[a] for a in ALL_ACTIONS])
        self.ckpt_option_ids = single_token_ids(self.tokenizer, [" " + c for c in CKPT_LABELS])
        self.lock = threading.Lock()           # one forward/backward at a time on the GPU

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def head_logits(self, prompts: list[list[int]], option_ids: list[int], *, grad: bool = False,
                    reference: bool = False):
        """-> [B, K] float32 logits of option_ids at each prompt's last position."""
        torch = self.torch
        pad = self.tokenizer.pad_token_id
        n = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), n), pad, dtype=torch.long)
        att = torch.zeros((len(prompts), n), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, n - len(p):] = torch.tensor(p)
            att[i, n - len(p):] = 1
        ids, att = ids.to(self.device), att.to(self.device)
        opt = torch.tensor(option_ids, device=self.device)

        def run():
            out = self.model(input_ids=ids, attention_mask=att, logits_to_keep=1)
            return out.logits[:, -1, :].index_select(-1, opt).float()

        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if reference and self.has_adapter:
                with self.model.disable_adapter():
                    return run()
            return run()

    def save_adapter(self, path: str) -> None:
        self.model.save_pretrained(path)


class AsyncBatchScorer:
    """Batches concurrent no-grad head requests: score(head, prompt_ids) -> list of K logits."""

    def __init__(self, controller: Any, *, max_batch: int = 16, window_s: float = 0.005):
        self.c = controller
        self.max_batch, self.window_s = max_batch, window_s
        self.queue: list[tuple[str, list[int], asyncio.Future]] = []
        self._worker: asyncio.Task | None = None
        self.n_forward = 0

    def _options(self, head: str) -> list[int]:
        return self.c.action_option_ids if head == "action" else self.c.ckpt_option_ids

    def _forward(self, head: str, prompts: list[list[int]]) -> list[list[float]]:
        with self.c.lock:
            return self.c.head_logits(prompts, self._options(head)).cpu().tolist()

    async def score(self, head: str, prompt_ids: list[int]) -> list[float]:
        fut = asyncio.get_running_loop().create_future()
        self.queue.append((head, prompt_ids, fut))
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())
        return await fut

    async def _run(self) -> None:
        while self.queue:
            await asyncio.sleep(self.window_s)
            head = self.queue[0][0]
            batch = [q for q in self.queue if q[0] == head][: self.max_batch]
            for q in batch:
                self.queue.remove(q)
            try:
                res = await asyncio.to_thread(self._forward, head, [q[1] for q in batch])
                self.n_forward += 1
                for (_, _, fut), r in zip(batch, res):
                    if not fut.done():
                        fut.set_result(r)
            except Exception as exc:          # surface the error to every waiting decision
                for _, _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)


def _softmax(logits: list[float], mask: list[bool], temperature: float) -> list[float]:
    z = [(x / temperature) if m else float("-inf") for x, m in zip(logits, mask)]
    mx = max(v for v in z if v != float("-inf"))
    e = [math.exp(v - mx) if v != float("-inf") else 0.0 for v in z]
    s = sum(e)
    return [v / s for v in e]


def _pick(probs: list[float], mode: str, rng: random.Random) -> int:
    if mode == "greedy":
        return max(range(len(probs)), key=lambda i: (probs[i], -i))
    r, acc = rng.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc and p > 0:
            return i
    return max(i for i, p in enumerate(probs) if p > 0)


@dataclass
class LearnedPolicy:
    """Policy callable. `recorder` (a list) receives one DecisionSample per scored decision (rollouts)."""
    scorer: AsyncBatchScorer
    mode: str = "greedy"                 # greedy | sample
    temperature: float = 1.0
    recent_chars: int = 1500
    checkpoint_head: bool = False
    seed: int = 0
    recorder: list | None = None

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    async def _head(self, head: str, text: str, mask: list[bool]) -> tuple[int, list[float], list[int], float, float]:
        ids = self.scorer.c.encode(text)
        t0 = time.perf_counter()
        logits = await self.scorer.score(head, ids)
        probs = _softmax(logits, mask, self.temperature)
        k = _pick(probs, self.mode, self.rng)
        return k, probs, ids, math.log(probs[k]), time.perf_counter() - t0

    async def __call__(self, state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action]):
        entry: dict[str, Any] = {"controller": "learned", "path": path_id, "step": len(state.path(path_id).steps),
                                 "eligible": [a.value for a in eligible]}
        if len(eligible) == 1:
            state.controller_log.append({**entry, "called": False, "choice": eligible[0].value})
            return eligible[0]
        tok = self.scorer.c.tokenizer
        text = render_prompt(tok, state, path_id, budget, eligible, recent_chars=self.recent_chars)
        mask = action_mask(eligible)
        k, probs, ids, logp, lat = await self._head("action", text, mask)
        action = ALL_ACTIONS[k]
        sample = DecisionSample(action=HeadSample(ids, list(self.scorer.c.action_option_ids), mask, k, logp),
                                meta={"path": path_id, "step": entry["step"], "action": action.value,
                                      "entropy": -sum(p * math.log(p) for p in probs if p > 0),
                                      "n_eligible": len(eligible)})
        entry.update({"called": True, "choice": action.value, "confidence": probs[k],
                      "probabilities": {a.value: round(p, 5) for a, p in zip(ALL_ACTIONS, probs) if p > 0},
                      "input_tokens": len(ids), "latency_s": round(lat, 4), "mode": self.mode})
        checkpoint = None
        if self.checkpoint_head and action in CHECKPOINT_ACTIONS:
            cands = ckpt_candidates(state, path_id, action)
            if len(cands) == 1:
                checkpoint = cands[0]
            elif cands:
                ctext = text + ACTION_LABELS[action] + ckpt_suffix(action, state.path(path_id), cands)
                cmask = [i < len(cands) for i in range(len(CKPT_LABELS))]
                j, cprobs, cids, clogp, clat = await self._head("ckpt", ctext, cmask)
                checkpoint = cands[j]
                sample.ckpt = HeadSample(cids, list(self.scorer.c.ckpt_option_ids), cmask, j, clogp)
                entry.update({"checkpoint": checkpoint, "ckpt_candidates": cands,
                              "ckpt_probabilities": [round(p, 5) for p in cprobs[:len(cands)]],
                              "input_tokens": len(ids) + len(cids), "latency_s": round(lat + clat, 4)})
            sample.meta["checkpoint"] = checkpoint
        state.controller_log.append(entry)
        if self.recorder is not None:
            self.recorder.append(sample)
        return Decision(action, checkpoint) if checkpoint is not None else action


# ------------------------------------------------------------------ process-wide shared controller

_CONTROLLERS: dict[tuple, Any] = {}
_SCORERS: dict[tuple, AsyncBatchScorer] = {}
_LOCK = threading.Lock()


def get_controller(model: str, adapter: str | None) -> HFController:
    with _LOCK:
        key = (model, adapter)
        if key not in _CONTROLLERS:
            _CONTROLLERS[key] = HFController(model, adapter=adapter)
        return _CONTROLLERS[key]


def get_scorer(controller: Any, max_batch: int = 16) -> AsyncBatchScorer:
    key = (id(controller), id(asyncio.get_running_loop()))
    if key not in _SCORERS:
        _SCORERS[key] = AsyncBatchScorer(controller, max_batch=max_batch)
    return _SCORERS[key]


def uses_checkpoint_head(method_cfg: dict[str, Any]) -> bool:
    a = method_cfg.get("actions") or {}
    return a.get("backtrack_mode") == "policy" or a.get("branch_point") == "policy"


def make_learned_policy(ctrl_cfg: dict[str, Any] | None, method_cfg: dict[str, Any]):
    """Evaluation policy for run_stepwise (`policy: learned`). The model is loaded once per process."""
    cfg = ctrl_cfg or {}
    controller = get_controller(cfg.get("model", DEFAULT_MODEL), cfg.get("adapter"))
    ckpt = uses_checkpoint_head(method_cfg)
    mode, temp = cfg.get("mode", "greedy"), float(cfg.get("temperature", 1.0))
    recent = int(cfg.get("recent_chars", 1500))
    max_batch = int(cfg.get("max_batch", 16))

    async def policy(state, path_id, budget, eligible):
        from egpc.utils.seeding import example_seed

        p = LearnedPolicy(get_scorer(controller, max_batch), mode=mode, temperature=temp, recent_chars=recent,
                          checkpoint_head=ckpt, seed=example_seed(0, f"{state.problem_id}/{path_id}/"
                                                                     f"{len(state.controller_log)}"))
        return await p(state, path_id, budget, eligible)

    return policy
