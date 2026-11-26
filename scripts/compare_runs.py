"""Compare stepwise/baseline runs across the dev sets (same problems, same seeds).

  python scripts/compare_runs.py --spec compare.json [--pairs M:B2v2 M:B3 M:Rand] [--out results/logs/x.md]

spec = {"methods": {label: {dataset_key: run_dir, ...}, ...}, "order": [labels...]}.
Columns: accuracy per dev set, MATH pooled (math + math_dev2), 3-domain mean (MATH pooled, GPQA, Game24; only
when all are present), mean completion tokens per problem over every problem run, Jev calls/cost and Jev input
tokens per call, retrieval latency per call, and the share of Jev decisions that chose each non-CONTINUE action.
Pairs: per-problem fixed / broken vs a reference with a two-sided exact sign test.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from egpc.utils.config import ROOT
from egpc.utils.logging import read_jsonl

DEV = ["math", "math_dev2", "gpqa_dev", "game24_dev"]
NAMES = {"math": "MATH-dev", "math_dev2": "MATH-dev2", "gpqa_dev": "GPQA-dev", "game24_dev": "Game24-dev"}


def load(run: str) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(ROOT / run / "predictions.jsonl")}


def sign_p(fixed: int, broken: int) -> float:
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    order = spec.get("order") or list(spec["methods"])
    preds = {m: {d: load(r) for d, r in spec["methods"][m].items()} for m in order}
    out = []

    head = ["Method"] + [f"{NAMES[d]}" for d in DEV] + ["MATH pooled", "3-domain mean", "mean tok", "Jev $/problem",
                                                         "Jev in-tok/call", "retr s/call", "BRANCH", "BACKTRACK", "ANSWER"]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m in order:
        P = preds[m]
        acc = {d: sum(r["correct"] for r in P[d].values()) / len(P[d]) for d in P}
        cells = [m] + [pct(acc.get(d)) + (f" ({len(P[d])})" if d in P else "") for d in DEV]
        pooled = None
        if "math" in P and "math_dev2" in P:
            rs = list(P["math"].values()) + list(P["math_dev2"].values())
            pooled = sum(r["correct"] for r in rs) / len(rs)
        dom = [pooled, acc.get("gpqa_dev"), acc.get("game24_dev")]
        allr = [r for d in P for r in P[d].values()]
        jc = sum(r.get("jev_calls", 0) for r in allr)
        rc = sum(r.get("retrieval_calls", 0) for r in allr)
        ch = Counter()
        for r in allr:
            ch.update(r.get("controller_choices") or {})
        nch = sum(ch.values())
        cells += [pct(pooled), pct(sum(dom) / 3) if None not in dom else "—",
                  f"{sum(r['completion_tokens'] for r in allr) / len(allr):,.0f}",
                  f"{sum(r.get('jev_cost_usd', 0) for r in allr) / len(allr):.5f}" if jc else "—",
                  f"{sum(r.get('jev_input_tokens', 0) for r in allr) / jc:,.0f}" if jc else "—",
                  f"{sum(r.get('retrieval_latency_s', 0) for r in allr) / rc:.3f}" if rc else "—"]
        cells += [pct(ch[a] / nch) if nch else "—" for a in ("BRANCH", "BACKTRACK", "ANSWER")]
        out.append("| " + " | ".join(cells) + " |")
    out.append("\nBRANCH / BACKTRACK / ANSWER = share of Jev-called decisions that chose that action.")

    if args.pairs:
        out += ["", "### Paired per-problem comparisons (fixed = right only in A, broken = right only in B)", "",
                "| A vs B | " + " | ".join(NAMES[d] for d in DEV) + " | all | sign-test p |", "|" + "---|" * 7]
        for pair in args.pairs:
            a, b = pair.split(":")
            cells, F, B = [f"{a} vs {b}"], 0, 0
            for d in DEV:
                if d not in preds[a] or d not in preds[b]:
                    cells.append("—")
                    continue
                pa, pb = preds[a][d], preds[b][d]
                common = sorted(set(pa) & set(pb))
                f = sum(pa[i]["correct"] and not pb[i]["correct"] for i in common)
                k = sum(pb[i]["correct"] and not pa[i]["correct"] for i in common)
                F, B = F + f, B + k
                cells.append(f"+{f} / −{k}")
            cells += [f"+{F} / −{B} (net {F - B:+d})", f"{sign_p(F, B):.2f}"]
            out.append("| " + " | ".join(cells) + " |")
    text = "\n".join(out)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
