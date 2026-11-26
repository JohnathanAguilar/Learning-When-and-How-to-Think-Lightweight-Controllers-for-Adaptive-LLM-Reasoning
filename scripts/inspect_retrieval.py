"""Sanity-check the B3 / M / random retrievers (src/egpc/memory/retrieval.py).

  python scripts/inspect_retrieval.py loo                    # leave-one-problem-out over the memory itself
  python scripts/inspect_retrieval.py examples --runs results/runs/<dev run> ... [--n 2]

`loo`: every memory record is used as a query against the OTHER problems (stored vectors, no re-encoding).
Reports, per domain and mode, (a) how often the top-k neighbours took the query's action (also restricted to
non-CONTINUE queries, since CONTINUE dominates), and (b) the AUC of the neighbours' mean final-answer
success for predicting the query's own outcome. Offline signals only — not evidence that Jev will use them.
`examples`: rebuilds decision states from dev runs (never memory) and prints the rendered memories per mode,
with the real encoder's query latency.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from egpc.memory.embeddings import make_encoder
from egpc.memory.retrieval import MODES, MemoryIndex, Retriever, domain_for, load_retrieval_cfg
from egpc.memory.trajectory_builder import record_state_text, transitions_from_prediction
from egpc.utils.config import ROOT
from egpc.utils.logging import read_jsonl


class StoredVectors(Retriever):
    """Looks query texts up in the index's own vectors (exact text match) instead of encoding them."""

    def __init__(self, *a, table: dict[str, np.ndarray], **kw):
        super().__init__(*a, **kw)
        self.table = table

    def _vec(self, text):
        return self.table[text]


def auc(scores: list[float], labels: list[bool]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    s = np.array(scores)
    ranks = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort") + 1.0
    for v in np.unique(s):                                   # average ranks over ties
        m = s == v
        ranks[m] = ranks[m].mean()
    y = np.array(labels)
    return float((ranks[y].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cmd_loo(cfg, args) -> int:
    ix = MemoryIndex.load(ROOT / cfg["index_dir"], ROOT / cfg["memory"])
    q_ids, q_texts, s_ids, s_texts = MemoryIndex.texts(list(ix.records.values()))
    table = {t: ix.q_vecs[ix.q_row[p]] for p, t in zip(q_ids, q_texts)}
    srow = {s: i for i, s in enumerate(ix.s_ids)}
    table.update({t: ix.s_vecs[srow[s]] for s, t in zip(s_ids, s_texts)})
    recs = sorted(ix.records.values(), key=lambda r: r.state_id)
    if args.sample:
        recs = random.Random(0).sample(recs, min(args.sample, len(recs)))
    report = {}
    for mode in MODES:
        r = StoredVectors(ix, None, mode, cfg, table=table)
        acc = defaultdict(lambda: defaultdict(list))
        for m in recs:
            hits = r.retrieve({"question": m.question_key_text, "state": record_state_text(m)}, m.domain,
                              exclude_problem_ids={m.problem_id})
            a = acc[m.domain]
            if mode == "question":
                outs = [ix.by_problem[h.id][0].downstream_final_answer_correct for h in hits]
            else:
                nb = [ix.records[h.id] for h in hits]
                outs = [n.downstream_final_answer_correct for n in nb]
                same = [n.action_taken == m.action_taken for n in nb]
                a["action_agree"] += same
                if m.action_taken != "CONTINUE":
                    a["action_agree_nonC"] += same
                a["top_score"].append(hits[0].score if hits else 0.0)
            a["pred"].append(float(np.mean(outs)) if outs else 0.5)
            a["label"].append(m.downstream_final_answer_correct)
        report[mode] = {d: {"n_queries": len(a["label"]),
                            "outcome_auc": _r(auc(a["pred"], a["label"])),
                            "action_agree": _r(np.mean(a["action_agree"])) if a["action_agree"] else None,
                            "action_agree_nonCONTINUE": _r(np.mean(a["action_agree_nonC"])) if a["action_agree_nonC"] else None}
                        for d, a in sorted(acc.items())}
    base = defaultdict(lambda: defaultdict(int))
    for m in recs:
        base[m.domain][m.action_taken] += 1
    report["action_base_rates"] = {d: {k: _r(v / sum(c.values())) for k, v in sorted(c.items())} for d, c in base.items()}
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


def _r(x):
    return None if x is None else round(float(x), 3)


def cmd_examples(cfg, args) -> int:
    encoder = make_encoder(cfg["encoder"])
    ix = MemoryIndex.load(ROOT / cfg["index_dir"], ROOT / cfg["memory"], encoder_id=encoder.id)
    retrievers = {m: Retriever(ix, encoder, m, cfg) for m in MODES}
    rng = random.Random(0)
    lat = []
    for run in args.runs:
        run = Path(run)
        kind = json.loads((run / "config.json").read_text())["dataset_resolved"]["kind"]
        domain = domain_for(kind)
        states = [s for p in read_jsonl(run / "predictions.jsonl") if not p.get("error")
                  for s in transitions_from_prediction(p, domain, {})]
        for s in rng.sample(states, min(args.n, len(states))):
            q = {"question": s.question_key_text, "state": record_state_text(s)}
            print(f"\n{'=' * 100}\n{run.name} [{domain}] {s.state_id}  action={s.action_taken} "
                  f"final={'correct' if s.downstream_final_answer_correct else 'wrong'}\n"
                  f"QUERY STATE: {q['state'][-300:]}")
            for mode, r in retrievers.items():
                t0 = time.perf_counter()
                hits = r.retrieve(q, domain)
                lat.append(time.perf_counter() - t0)
                print(f"\n--- {mode}")
                for h in hits:
                    print(f"[{h.score:.3f} {h.id}]\n{h.text}\n")
    print(f"\nquery latency (incl. encoding, CPU): median {np.median(lat) * 1000:.0f} ms, max {max(lat) * 1000:.0f} ms")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/retrieval.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("loo")
    lo.add_argument("--sample", type=int, default=0, help="query only this many random records (0 = all)")
    lo.add_argument("--out", default=None)
    ex = sub.add_parser("examples")
    ex.add_argument("--runs", nargs="+", required=True)
    ex.add_argument("--n", type=int, default=2)
    args = ap.parse_args()
    cfg = load_retrieval_cfg(args.config)
    return cmd_loo(cfg, args) if args.cmd == "loo" else cmd_examples(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
