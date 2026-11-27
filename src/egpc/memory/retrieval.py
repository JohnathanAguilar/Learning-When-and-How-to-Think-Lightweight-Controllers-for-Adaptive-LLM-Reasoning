"""Experience retrieval for B3 (question memory), M (state memory) and the random-memory control (plan §3.4).

Two indexes over the read-only memory (data/memory/memory_v1.jsonl), built by scripts/build_index.py:
- question index: one vector per training problem (`question_key_text`).
- state index: one vector per decision record (`record_state_text`: recent-trace tail + previous actions +
  budget bucket). The problem is NOT inside this text; M scores a record as
      w_q * cos(query question, record's problem) + w_s * cos(query state, record state)
  so a long problem (GPQA) cannot truncate the trace out of a 512-token encoder window.

Every mode retrieves k memories from the same domain, at most one per source problem, and renders each into
at most `max_chars_per_memory` characters, so B3, M and random see the same retrieved-text budget.
B3 shows a problem card (that problem's controller actions + outcome); M and random show a decision record
(state, action taken, downstream outcome, paired trials). The branch gate (method G; modes `branch` /
`branch_random`) retrieves only states with paired CONTINUE-vs-BRANCH trials and shows how each action did from
that state. Snippets never include the memory's answer fields.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from egpc.memory.embeddings import make_encoder
from egpc.memory.schema import MemoryRecord
from egpc.memory.trajectory_builder import budget_bucket, record_state_text
from egpc.utils.config import ROOT
from egpc.utils.logging import read_jsonl
from egpc.utils.seeding import example_seed

MODES = ("question", "state", "random", "branch", "branch_random")
BRANCH_MODES = ("branch", "branch_random")
_ORDER = {"CONTINUE": 0, "BRANCH": 1, "BACKTRACK": 2, "ANSWER": 3}
INDEX_FORMAT = "egpc-index-v1"


class RetrievalIndexError(RuntimeError):
    pass


@dataclass
class Hit:
    id: str             # problem_id (question mode) or state_id
    problem_id: str
    score: float
    text: str

    def to_log(self) -> dict[str, Any]:
        return {"id": self.id, "score": round(self.score, 4)}


def domain_for(dataset_kind: str) -> str:
    """Evaluation dataset kind -> memory domain (MATH-500 / AIME / MATH dev use the MATH memory)."""
    k = dataset_kind.lower()
    return "gpqa" if "gpqa" in k else "game24" if "game24" in k else "math"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clip(text: str, n: int, tail: bool = False) -> str:
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    if n <= 1:
        return ""
    return "…" + text[-(n - 1):] if tail else text[:n - 1] + "…"


def _ok(x: bool | None) -> str:
    return "unknown" if x is None else "correct" if x else "wrong"


# ------------------------------------------------------------------ snippets
def action_summary(records: list[MemoryRecord]) -> str:
    """Path-0 controller decisions in order, runs of CONTINUE collapsed: 'CONTINUE×3, BRANCH@s4 (branch correct), ANSWER@s6'."""
    recs = sorted((r for r in records if r.path == 0), key=lambda r: r.decision_index)
    parts: list[str] = []
    run = 0
    for r in recs:
        if r.action_taken == "CONTINUE":
            run += 1
            continue
        if run:
            parts.append(f"CONTINUE×{run}")
            run = 0
        a = f"{r.action_taken}@s{r.n_steps}"
        if r.action_taken == "BACKTRACK" and r.action_target_step is not None:
            a += f"→s{r.action_target_step}"
        elif r.action_taken == "BRANCH" and "child_correct" in r.action_detail:
            a += f" (branch {_ok(r.action_detail.get('child_correct'))})"
        parts.append(a)
    if run:
        parts.append(f"CONTINUE×{run}")
    return ", ".join(parts) or "none"


def render_card(records: list[MemoryRecord], max_chars: int) -> str:
    """B3: one training problem's controller history and outcome."""
    first = min(records, key=lambda r: (r.path, r.decision_index))
    solved = "solved" if first.downstream_final_answer_correct else "not solved"
    tail = (f"\nController actions: {action_summary(records)}\n"
            f"Outcome: {solved}; {first.tokens_from_state} tokens after the first decision")
    head = "Similar problem: "
    room = max(0, max_chars - len(head) - len(tail))
    return (head + _clip(first.problem_text, room) + tail)[:max_chars]


def trials_summary(r: MemoryRecord) -> str:
    if not r.counterfactual_trials:
        return ""
    return " | ".join(f"{t['action']} {_ok(t.get('correct'))} {t.get('tokens_from_state')} tok"
                      for t in sorted(r.counterfactual_trials, key=lambda t: (_ORDER.get(t["action"], 9), t["rollout"])))


def render_record(r: MemoryRecord, max_chars: int) -> str:
    """M / random: one decision state, the action taken there and what followed."""
    prev = ", ".join(r.previous_actions[-6:]) or "none"
    bucket = budget_bucket(r.remaining_budget_tokens, r.max_path_tokens)
    trials = trials_summary(r)
    tail = (f"\nAction taken: {r.action_taken} → this path {_ok(r.downstream_path_correct)}, final answer "
            f"{_ok(r.downstream_final_answer_correct)}; {r.tokens_from_state} tokens after"
            + (f"\nPaired trials from this state: {trials}" if trials else ""))
    head = f"Similar state (step {r.n_steps}, budget {bucket}, previous: {prev}): "
    room = max(0, max_chars - len(head) - len(tail))
    return (head + _clip(r.recent_trace, room, tail=True) + tail)[:max_chars]


def has_branch_trials(r: MemoryRecord) -> bool:
    acts = {t["action"] for t in r.counterfactual_trials if t.get("correct") is not None}
    return {"CONTINUE", "BRANCH"} <= acts


def branch_counts(r: MemoryRecord) -> dict[str, tuple[int, int, float]]:
    """action -> (n solved, n rollouts, mean tokens) over this state's paired trials (CONTINUE / BRANCH only)."""
    out = {}
    for a in ("CONTINUE", "BRANCH"):
        ts = [t for t in r.counterfactual_trials if t["action"] == a and t.get("correct") is not None]
        if ts:
            out[a] = (sum(bool(t["correct"]) for t in ts), len(ts),
                      sum(t.get("tokens_from_state") or 0 for t in ts) / len(ts))
    return out


def render_branch_evidence(r: MemoryRecord, max_chars: int) -> str:
    """Branch gate (G): a similar training state and how CONTINUE vs BRANCH from exactly that state turned out."""
    prev = ", ".join(r.previous_actions[-6:]) or "none"
    bucket = budget_bucket(r.remaining_budget_tokens, r.max_path_tokens)
    c = branch_counts(r)
    tail = "\nFrom this state: " + " | ".join(f"{a} solved {c[a][0]}/{c[a][1]} (avg {c[a][2]:,.0f} tok)"
                                             for a in ("CONTINUE", "BRANCH") if a in c)
    head = f"Similar state (step {r.n_steps}, budget {bucket}, previous: {prev}): "
    room = max(0, max_chars - len(head) - len(tail))
    return (head + _clip(r.recent_trace, room, tail=True) + tail)[:max_chars]


# ------------------------------------------------------------------ index
class MemoryIndex:
    """Memory records + question/state vectors (float32, L2-normalized)."""

    def __init__(self, records: list[MemoryRecord], q_ids: list[str], q_vecs: np.ndarray,
                 s_ids: list[str], s_vecs: np.ndarray, meta: dict[str, Any]):
        self.records = {r.state_id: r for r in records}
        self.q_ids, self.q_vecs = q_ids, q_vecs.astype(np.float32)
        self.s_ids, self.s_vecs = s_ids, s_vecs.astype(np.float32)
        self.meta = meta
        self.by_problem: dict[str, list[MemoryRecord]] = defaultdict(list)
        for r in records:
            self.by_problem[r.problem_id].append(r)
        self.q_row = {pid: i for i, pid in enumerate(q_ids)}
        self.q_domain = np.array([self.by_problem[p][0].domain for p in q_ids])
        self.s_domain = np.array([self.records[s].domain for s in s_ids])
        self.s_problem = [self.records[s].problem_id for s in s_ids]
        self.s_qrow = np.array([self.q_row[p] for p in self.s_problem], dtype=np.int64)
        if set(self.q_ids) != set(self.by_problem) or set(self.s_ids) != set(self.records):
            raise RetrievalIndexError("index ids do not match the memory records")

    @staticmethod
    def texts(records: list[MemoryRecord]) -> tuple[list[str], list[str], list[str], list[str]]:
        q: dict[str, str] = {}
        for r in records:
            q.setdefault(r.problem_id, r.question_key_text or r.problem_text.strip())
        q_ids = sorted(q)
        s_ids = sorted(r.state_id for r in records)
        by_id = {r.state_id: r for r in records}
        return q_ids, [q[p] for p in q_ids], s_ids, [record_state_text(by_id[s]) for s in s_ids]

    @classmethod
    def build(cls, memory_path: Path, encoder) -> "MemoryIndex":
        memory_path = Path(memory_path)
        records = [MemoryRecord.from_dict(d) for d in read_jsonl(memory_path)]
        q_ids, q_texts, s_ids, s_texts = cls.texts(records)
        q_tok, s_tok = encoder.n_tokens(q_texts), encoder.n_tokens(s_texts)
        limit = getattr(encoder, "max_seq_length", None)
        meta = {"format": INDEX_FORMAT, "encoder": encoder.id, "memory": _rel(memory_path),
                "memory_sha256": file_sha256(memory_path), "n_problems": len(q_ids), "n_states": len(s_ids),
                "by_domain": {d: {"problems": len({r.problem_id for r in records if r.domain == d}),
                                  "states": sum(r.domain == d for r in records)}
                              for d in sorted({r.domain for r in records})},
                "question_tokens": _stats(q_tok, limit), "state_tokens": _stats(s_tok, limit)}
        q_vecs, s_vecs = encoder.encode(q_texts), encoder.encode(s_texts)
        meta["dim"] = int(q_vecs.shape[1])
        return cls(records, q_ids, q_vecs, s_ids, s_vecs, meta)

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"{out_dir} exists; indexes are write-once — choose a new name")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "question.npy", self.q_vecs.astype(np.float16))
        np.save(out_dir / "state.npy", self.s_vecs.astype(np.float16))
        (out_dir / "question_ids.json").write_text(json.dumps(self.q_ids))
        (out_dir / "state_ids.json").write_text(json.dumps(self.s_ids))
        (out_dir / "meta.json").write_text(json.dumps(self.meta, indent=1))

    @classmethod
    def load(cls, index_dir: Path, memory_path: Path | None = None, encoder_id: str | None = None) -> "MemoryIndex":
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "meta.json").read_text())
        if meta.get("format") != INDEX_FORMAT:
            raise RetrievalIndexError(f"{index_dir}: unknown index format {meta.get('format')}")
        memory_path = Path(memory_path) if memory_path else ROOT / meta["memory"]
        if file_sha256(memory_path) != meta["memory_sha256"]:
            raise RetrievalIndexError(f"{memory_path} changed since {index_dir} was built (sha256 mismatch)")
        if encoder_id is not None and encoder_id != meta["encoder"]:
            raise RetrievalIndexError(f"query encoder {encoder_id} != index encoder {meta['encoder']}")
        records = [MemoryRecord.from_dict(d) for d in read_jsonl(memory_path)]
        return cls(records, json.loads((index_dir / "question_ids.json").read_text()),
                   np.load(index_dir / "question.npy"), json.loads((index_dir / "state_ids.json").read_text()),
                   np.load(index_dir / "state.npy"), meta)


def _stats(n_tok: list[int], limit: int | None) -> dict[str, Any]:
    a = np.array(n_tok or [0])
    out = {"median": int(np.median(a)), "p95": int(np.percentile(a, 95)), "max": int(a.max())}
    if limit:
        out.update({"limit": limit, "n_over_limit": int((a > limit).sum())})
    return out


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ------------------------------------------------------------------ retriever
class Retriever:
    """`retrieve(query, domain)` -> top-k Hits; query = {"question": ..., "state": ...} (trajectory_builder.query_from_state)."""

    def __init__(self, index: MemoryIndex, encoder, mode: str, cfg: dict[str, Any]):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.index, self.encoder, self.mode = index, encoder, mode
        self.k = int(cfg.get("k", 3))
        self.max_chars = int(cfg.get("max_chars_per_memory", 500))
        w = cfg.get("state_weights") or {}
        self.w_q, self.w_s = float(w.get("question", 0.5)), float(w.get("state", 0.5))
        self.one_per_problem = bool(cfg.get("one_per_problem", True))
        self.seed = int(cfg.get("random_seed", 0))
        self._cache: dict[str, np.ndarray] = {}
        if mode in BRANCH_MODES:            # branch gate: only states with paired CONTINUE-vs-BRANCH trials
            self._paired = np.array([has_branch_trials(index.records[s]) for s in index.s_ids], dtype=bool)

    def _vec(self, text: str) -> np.ndarray:
        if text not in self._cache:
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[text] = self.encoder.encode([text])[0]
        return self._cache[text]

    def retrieve(self, query: dict[str, str], domain: str, exclude_problem_ids=()) -> list[Hit]:
        excl = set(exclude_problem_ids)
        if self.mode == "question":
            return self._question(query, domain, excl)
        if self.mode == "state":
            return self._state(query, domain, excl)
        if self.mode == "branch":
            return self._state(query, domain, excl, only=self._paired, render=render_branch_evidence)
        if self.mode == "branch_random":
            return self._random_paired(query, domain, excl)
        return self._random(query, domain, excl)

    def branch_aggregate(self, hits: list[Hit]) -> str:
        """One summary line over the retrieved paired states (branch modes only)."""
        tot = {a: [0, 0] for a in ("CONTINUE", "BRANCH")}
        for h in hits:
            for a, (ok, n, _) in branch_counts(self.index.records[h.id]).items():
                tot[a][0] += ok
                tot[a][1] += n
        return (f"Across these {len(hits)} similar states: CONTINUE solved {tot['CONTINUE'][0]}/{tot['CONTINUE'][1]}, "
                f"BRANCH solved {tot['BRANCH'][0]}/{tot['BRANCH'][1]}")

    def _question(self, query, domain, excl) -> list[Hit]:
        ix = self.index
        scores = ix.q_vecs @ self._vec(query["question"])
        cand = [i for i in np.flatnonzero(ix.q_domain == domain) if ix.q_ids[i] not in excl]
        cand.sort(key=lambda i: (-scores[i], ix.q_ids[i]))
        return [Hit(ix.q_ids[i], ix.q_ids[i], float(scores[i]),
                    render_card(ix.by_problem[ix.q_ids[i]], self.max_chars)) for i in cand[:self.k]]

    def _state(self, query, domain, excl, only=None, render=render_record) -> list[Hit]:
        ix = self.index
        q = ix.q_vecs @ self._vec(query["question"])
        scores = self.w_q * q[ix.s_qrow] + self.w_s * (ix.s_vecs @ self._vec(query["state"]))
        mask = ix.s_domain == domain if only is None else (ix.s_domain == domain) & only
        cand = [i for i in np.flatnonzero(mask) if ix.s_problem[i] not in excl]
        cand.sort(key=lambda i: (-scores[i], ix.s_ids[i]))
        hits, seen = [], set()
        for i in cand:
            pid = ix.s_problem[i]
            if self.one_per_problem and pid in seen:
                continue
            seen.add(pid)
            hits.append(Hit(ix.s_ids[i], pid, float(scores[i]),
                            render(ix.records[ix.s_ids[i]], self.max_chars)))
            if len(hits) == self.k:
                break
        return hits

    def _random(self, query, domain, excl) -> list[Hit]:
        """Shuffled-memory control: k random same-domain records from distinct problems, seeded by the query."""
        ix = self.index
        rng = random.Random(example_seed(self.seed, query["question"] + "\n" + query["state"]))
        pids = sorted(p for p, recs in ix.by_problem.items() if recs[0].domain == domain and p not in excl)
        hits = []
        for pid in rng.sample(pids, min(self.k, len(pids))):
            r = rng.choice(sorted(ix.by_problem[pid], key=lambda r: r.state_id))
            hits.append(Hit(r.state_id, pid, 0.0, render_record(r, self.max_chars)))
        return hits


    def _random_paired(self, query, domain, excl) -> list[Hit]:
        """Shuffled branch evidence: k random same-domain paired states from distinct problems."""
        ix = self.index
        rng = random.Random(example_seed(self.seed, query["question"] + "\n" + query["state"]))
        by_pid: dict[str, list[str]] = defaultdict(list)
        for i in np.flatnonzero((ix.s_domain == domain) & self._paired):
            if ix.s_problem[i] not in excl:
                by_pid[ix.s_problem[i]].append(ix.s_ids[i])
        hits = []
        for pid in rng.sample(sorted(by_pid), min(self.k, len(by_pid))):
            sid = rng.choice(sorted(by_pid[pid]))
            hits.append(Hit(sid, pid, 0.0, render_branch_evidence(ix.records[sid], self.max_chars)))
        return hits


def load_retrieval_cfg(path: str | Path = "configs/retrieval.yaml") -> dict[str, Any]:
    import yaml

    return yaml.safe_load((ROOT / path).read_text())


def make_retriever(mode: str, cfg: dict[str, Any] | None = None, *, index: MemoryIndex | None = None,
                   encoder=None) -> Retriever:
    cfg = cfg or load_retrieval_cfg()
    encoder = encoder or make_encoder(cfg["encoder"])
    if index is None:
        index = MemoryIndex.load(ROOT / cfg["index_dir"], ROOT / cfg["memory"], encoder_id=encoder.id)
    return Retriever(index, encoder, mode, cfg)
