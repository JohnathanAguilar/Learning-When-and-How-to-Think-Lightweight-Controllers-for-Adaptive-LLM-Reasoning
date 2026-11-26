"""Sentence encoder for the retrieval indexes (pinned revision, L2-normalized float32 vectors)."""

from __future__ import annotations

import hashlib
import os
from typing import Any

import numpy as np

from egpc.utils.config import ROOT


class Encoder:
    """Lazy sentence-transformers wrapper; `id` (name@revision) is recorded in every index's meta."""

    def __init__(self, cfg: dict[str, Any]):
        self.name = cfg["name"]
        self.revision = cfg.get("revision")
        self.device = cfg.get("device", "cpu")
        self.batch_size = int(cfg.get("batch_size", 64))
        self.max_seq_length = int(cfg.get("max_seq_length", 512))
        self._model = None

    @property
    def id(self) -> str:
        return f"{self.name}@{self.revision}"

    def _load(self):
        if self._model is None:
            os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, revision=self.revision, device=self.device)
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def n_tokens(self, texts: list[str]) -> list[int]:
        tok = self._load().tokenizer
        return [len(ids) for ids in tok(texts, add_special_tokens=True)["input_ids"]]

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._load().get_sentence_embedding_dimension()), dtype=np.float32)
        v = self._load().encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=len(texts) > 500)
        return v.astype(np.float32)


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder for offline tests (similar text -> similar vector)."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.id = f"fake-hash-{dim}"

    def n_tokens(self, texts: list[str]) -> list[int]:
        return [len(t.split()) for t in texts]

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def make_encoder(cfg: dict[str, Any]):
    return FakeEncoder(int(cfg.get("dim", 64))) if cfg.get("name") == "fake" else Encoder(cfg)
