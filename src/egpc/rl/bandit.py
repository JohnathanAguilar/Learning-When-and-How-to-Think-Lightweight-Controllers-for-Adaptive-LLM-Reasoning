"""B3 (new numbering): matched contextual-bandit controller, LinUCB with disjoint per-action models.

"Meta-Reasoner-inspired matched baseline", not a reproduction: same eligibility masks, executor, budget,
answer selector and terminal reward as the GRPO controller; every scored decision of an episode is credited
the episode reward R (no sequential credit assignment, which is the point of the comparison).

Context x(s) = scalar state features (the controller prompt's STATUS block) + a fixed seeded Gaussian
random projection (384 -> `proj_dim`) of a bge-small embedding of question + trace tail. The projection is
fixed (not fit on data) so the feature map needs no training pass and is identical at train and eval time.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from egpc.actions import ALL_ACTIONS, Action
from egpc.budget import Budget
from egpc.state import ReasoningState

DOMAINS = ("math", "gpqa", "game24")
FEATURE_VERSION = "linucb-v1"
N_SCALAR = 15


def scalar_features(state: ReasoningState, path_id: int, budget: Budget, domain: str | None) -> np.ndarray:
    path = state.path(path_id)
    prev = state.previous_actions(path_id)
    max_path = budget.max_path_tokens or budget.max_completion_tokens
    last = path.steps[-1] if path.steps else None
    f = [1.0,
         min(len(path.steps), 16) / 16,
         budget.remaining_for(path_id) / max_path,
         budget.decisions_left(path_id) / max(1, budget.max_decisions_per_path),
         *[min(prev.count(a.value), 8) / 8 for a in (Action.CONTINUE, Action.VERIFY, Action.BACKTRACK, Action.BRANCH)],
         len(state.paths) - 1,
         float(budget.forks_used < budget.fork_budget),
         float(budget.backtracks[path_id] < budget.max_backtracks_per_path),
         min(last.completion_tokens, 256) / 256 if last else 0.0,
         float("\\boxed" in path.prefix()),
         ]
    f += [float(domain == d) for d in DOMAINS[:2]]   # game24 = both zero (bias absorbs it)
    assert len(f) == N_SCALAR
    return np.asarray(f, dtype=np.float64)


class FeatureMap:
    def __init__(self, encoder: Any, proj_dim: int = 32, seed: int = 20261127, recent_chars: int = 600):
        self.encoder, self.proj_dim, self.recent_chars = encoder, proj_dim, recent_chars
        self.seed = seed
        self._proj: np.ndarray | None = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return N_SCALAR + self.proj_dim

    def text(self, state: ReasoningState, path_id: int) -> str:
        trace = "".join(s.text for s in state.path(path_id).steps)[-self.recent_chars:]
        return f"{state.question.strip()[:600]}\n---\n{trace}"

    def __call__(self, state, path_id, budget, domain) -> np.ndarray:
        with self._lock:
            v = self.encoder.encode([self.text(state, path_id)])[0].astype(np.float64)
            if self._proj is None:
                self._proj = np.random.default_rng(self.seed).normal(size=(v.shape[0], self.proj_dim)) / np.sqrt(self.proj_dim)
            e = v @ self._proj
        return np.concatenate([scalar_features(state, path_id, budget, domain), e])


class LinUCB:
    """Disjoint LinUCB: per action a, A_a = reg*I + sum x x^T, b_a = sum r x, score = theta_a.x + alpha*sqrt(x A^-1 x)."""

    def __init__(self, dim: int, *, alpha: float = 1.0, reg: float = 1.0):
        self.dim, self.alpha, self.reg = dim, alpha, reg
        self.A = np.stack([np.eye(dim) * reg for _ in ALL_ACTIONS])
        self.b = np.zeros((len(ALL_ACTIONS), dim))
        self.n = np.zeros(len(ALL_ACTIONS), dtype=np.int64)
        self._lock = threading.Lock()

    def scores(self, x: np.ndarray, alpha: float | None = None) -> np.ndarray:
        a = self.alpha if alpha is None else alpha
        out = np.empty(len(ALL_ACTIONS))
        with self._lock:
            for i in range(len(ALL_ACTIONS)):
                Ainv = np.linalg.inv(self.A[i])
                theta = Ainv @ self.b[i]
                out[i] = theta @ x + a * np.sqrt(max(0.0, x @ Ainv @ x))
        return out

    def select(self, x: np.ndarray, eligible: list[Action], alpha: float | None = None) -> tuple[Action, np.ndarray]:
        s = self.scores(x, alpha)
        idx = [i for i, act in enumerate(ALL_ACTIONS) if act in eligible]
        best = max(idx, key=lambda i: (s[i], -i))
        return ALL_ACTIONS[best], s

    def update(self, x: np.ndarray, action: Action, r: float) -> None:
        i = ALL_ACTIONS.index(action)
        with self._lock:
            self.A[i] += np.outer(x, x)
            self.b[i] += r * x
            self.n[i] += 1

    def save(self, path: str | Path, meta: dict[str, Any] | None = None) -> None:
        np.savez(path, A=self.A, b=self.b, n=self.n, alpha=self.alpha, reg=self.reg,
                 version=FEATURE_VERSION, meta=str(meta or {}))

    @classmethod
    def load(cls, path: str | Path) -> "LinUCB":
        z = np.load(path, allow_pickle=False)
        if str(z["version"]) != FEATURE_VERSION:
            raise ValueError(f"{path}: feature version {z['version']} != {FEATURE_VERSION}")
        m = cls(z["A"].shape[1], alpha=float(z["alpha"]), reg=float(z["reg"]))
        m.A, m.b, m.n = z["A"].copy(), z["b"].copy(), z["n"].copy()
        return m


class BanditPolicy:
    """Policy callable. With `recorder`, appends (x, action) for every scored decision (for the episode update)."""

    def __init__(self, model: LinUCB, features: FeatureMap, domain: str | None, *, alpha: float | None = None,
                 recorder: list | None = None):
        self.model, self.features, self.domain, self.alpha, self.recorder = model, features, domain, alpha, recorder

    async def __call__(self, state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action]):
        entry: dict[str, Any] = {"controller": "linucb", "path": path_id, "step": len(state.path(path_id).steps),
                                 "eligible": [a.value for a in eligible]}
        if len(eligible) == 1:
            state.controller_log.append({**entry, "called": False, "choice": eligible[0].value})
            return eligible[0]
        t0 = time.perf_counter()
        x = await asyncio.to_thread(self.features, state, path_id, budget, self.domain)
        action, s = self.model.select(x, eligible, self.alpha)
        entry.update({"called": True, "choice": action.value, "input_tokens": 0,
                      "scores": {a.value: round(float(v), 4) for a, v in zip(ALL_ACTIONS, s) if a in eligible},
                      "alpha": self.model.alpha if self.alpha is None else self.alpha,
                      "latency_s": round(time.perf_counter() - t0, 4)})
        state.controller_log.append(entry)
        if self.recorder is not None:
            self.recorder.append((x, action))
        return action


_SHARED: dict[str, Any] = {}


def make_features(ctrl_cfg: dict[str, Any]) -> FeatureMap:
    if "features" not in _SHARED:
        from egpc.memory.embeddings import make_encoder
        from egpc.memory.retrieval import load_retrieval_cfg

        enc_cfg = ctrl_cfg.get("encoder") or load_retrieval_cfg(ctrl_cfg.get("retrieval_config",
                                                                             "configs/retrieval.yaml"))["encoder"]
        _SHARED["features"] = FeatureMap(make_encoder(enc_cfg), int(ctrl_cfg.get("proj_dim", 32)))
    return _SHARED["features"]


def make_linucb_policy(ctrl_cfg: dict[str, Any] | None, method_cfg: dict[str, Any]):
    """Frozen evaluation policy (`policy: linucb`, controller.state = trained npz, eval alpha default 0)."""
    cfg = ctrl_cfg or {}
    if not cfg.get("state"):
        raise ValueError("policy linucb needs controller.state (a trained .npz from scripts/rl/train_linucb.py)")
    model = LinUCB.load(cfg["state"])
    return BanditPolicy(model, make_features(cfg), cfg.get("domain"), alpha=float(cfg.get("eval_alpha", 0.0)))
