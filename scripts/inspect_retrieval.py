"""Sanity-check the B3 / M / random retrievers (src/egpc/memory/retrieval.py).

  python scripts/inspect_retrieval.py loo                    # leave-one-problem-out over the memory itself
  python scripts/inspect_retrieval.py examples --runs results/runs/<dev run> ... [--n 2]
  python scripts/inspect_retrieval.py --config configs/retrieval_branch.yaml branch-loo   # branch gate (G)

`loo`: every memory record is used as a query against the OTHER problems (stored vectors, no re-encoding).
Reports, per domain and mode, (a) how often the top-k neighbours took the query's action (also restricted to
non-CONTINUE queries, since CONTINUE dominates), and (b) the AUC of the neighbours' mean final-answer
success for predicting the query's own outcome. Offline signals only — not evidence that Jev will use them.
`branch-loo`: every state with paired CONTINUE-vs-BRANCH trials queries the OTHER problems' paired states
(branch / branch_random modes). Does the neighbours' pooled branch advantage (BRANCH solve rate − CONTINUE solve
rate) predict the state's own advantage? AUC over informative states (own BRANCH ≠ CONTINUE rate) and Spearman
correlation over all paired states.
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
from egpc.memory.retrieval import (MODES, MemoryIndex, Retriever, branch_counts, domain_for, has_branch_trials,
                                   load_retrieval_cfg)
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


def _adv(counts) -> float:
    c, b = counts.get("CONTINUE"), counts.get("BRANCH")
    return (b[0] / b[1]) - (c[0] / c[1])


def _ranks(a: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (advantages are mostly 0, so ties dominate)."""
    r = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(float)
    for v in np.unique(a):
        m = a == v
        r[m] = r[m].mean()
    return r


def _spearman(x, y) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = _ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def cmd_branch_loo(cfg, args) -> int:
    ix = MemoryIndex.load(ROOT / cfg["index_dir"], ROOT / cfg["memory"])
    q_ids, q_texts, s_ids, s_texts = MemoryIndex.texts(list(ix.records.values()))
    table = {t: ix.q_vecs[ix.q_row[p]] for p, t in zip(q_ids, q_texts)}
    srow = {s: i for i, s in enumerate(ix.s_ids)}
    table.update({t: ix.s_vecs[srow[s]] for s, t in zip(s_ids, s_texts)})
    paired = sorted((r for r in ix.records.values() if has_branch_trials(r)), key=lambda r: r.state_id)
    report = {}
    for mode in ("branch", "branch_random"):
        r = StoredVectors(ix, None, mode, cfg, table=table)
        by = defaultdict(lambda: {"own": [], "nb": []})
        for m in paired:
            hits = r.retrieve({"question": m.question_key_text, "state": record_state_text(m)}, m.domain,
                              exclude_problem_ids={m.problem_id})
            tot = {a: [0, 0] for a in ("CONTINUE", "BRANCH")}
            for h in hits:
                for a, (ok, n, _) in branch_counts(ix.records[h.id]).items():
                    tot[a][0] += ok
                    tot[a][1] += n
            if not (tot["CONTINUE"][1] and tot["BRANCH"][1]):
                continue
            by[m.domain]["own"].append(_adv(branch_counts(m)))
            by[m.domain]["nb"].append(tot["BRANCH"][0] / tot["BRANCH"][1] - tot["CONTINUE"][0] / tot["CONTINUE"][1])
        report[mode] = {}
        for d, v in sorted(by.items()):
            own, nb = np.array(v["own"]), np.array(v["nb"])
            inf = own != 0
            report[mode][d] = {"n_paired_states": len(own), "n_informative": int(inf.sum()),
                               "share_branch_better": _r((own > 0).sum() / inf.sum()) if inf.any() else None,
                               "mean_own_advantage": _r(own.mean()),
                               "auc_informative": _r(auc(list(nb[inf]), list(own[inf] > 0))),
                               "spearman_all": _r(_spearman(nb, own))}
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
    bl = sub.add_parser("branch-loo")
    bl.add_argument("--out", default=None)
    ex = sub.add_parser("examples")
    ex.add_argument("--runs", nargs="+", required=True)
    ex.add_argument("--n", type=int, default=2)
    args = ap.parse_args()
    cfg = load_retrieval_cfg(args.config)
    return {"loo": cmd_loo, "branch-loo": cmd_branch_loo, "examples": cmd_examples}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
