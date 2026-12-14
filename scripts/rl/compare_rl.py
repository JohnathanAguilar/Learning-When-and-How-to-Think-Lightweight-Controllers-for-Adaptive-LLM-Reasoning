"""Compare controller runs on the same problems: accuracy, cost, controller overhead, paired bootstrap CIs.

  python scripts/rl/compare_rl.py --spec results/logs/rl_pilot/compare_spec.json --ref "B4 prompted" \
      --out results/logs/rl_pilot/compare.md --plot results/figures/rl_frontier.png

spec = {"methods": {label: {dataset_key: run_dir}}, "order": [...]}. A run dir with only summary.json (no
predictions, e.g. the archived B2 v2 rerun) contributes accuracy / mean tokens but no paired statistics.
3-domain mean = unweighted mean of MATH pooled (math + math_dev2, or math_heldout), GPQA and Game24.
Paired CI: problem-level bootstrap (2,000 resamples, same problems in both arms) of the difference in that
3-domain mean, plus the exact sign test on fixed/broken problems.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from egpc.utils.config import ROOT
from egpc.utils.logging import read_jsonl

DOMAIN = {"math": "math", "math_dev2": "math", "math_heldout": "math", "math500": "math", "math_rl_cal": "math",
          "gpqa_dev": "gpqa", "gpqa": "gpqa", "game24_dev": "game24", "game24": "game24", "game24_heldout": "game24",
          "game24_rl_cal": "game24"}


def load(run: str):
    d = ROOT / run
    p = d / "predictions.jsonl"
    preds = {r["id"]: r for r in read_jsonl(p)} if p.exists() else None
    return preds, json.loads((d / "summary.json").read_text())


def sign_p(fixed: int, broken: int) -> float:
    n, k = fixed + broken, min(fixed, broken)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def domain_mean(by_dom: dict[str, list[float]]) -> float:
    return mean(mean(v) for v in by_dom.values())


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    order = spec.get("order") or list(spec["methods"])
    data = {m: {d: load(r) for d, r in spec["methods"][m].items()} for m in order}
    doms = sorted({DOMAIN[d] for m in order for d in data[m]}, key=["math", "gpqa", "game24"].index)
    lines = ["| Method | " + " | ".join(doms) + " | domain mean | mean tok | ctrl calls/prob | ctrl in-tok/call | "
             "ctrl s/call | BRANCH | BACKTRACK | ANSWER |", "|" + "---|" * (len(doms) + 9)]
    points = []
    for m in order:
        acc, toks, n_all = {}, [], 0
        ctrl = {"calls": 0, "tok": 0, "lat": 0.0}
        choices = {}
        for d, (preds, summ) in data[m].items():
            dom = DOMAIN[d]
            if preds is not None:
                acc.setdefault(dom, []).extend(float(r["correct"]) for r in preds.values())
                toks += [r["completion_tokens"] for r in preds.values()]
                for r in preds.values():
                    ctrl["calls"] += r.get("controller_calls", r.get("jev_calls", 0))
                    ctrl["tok"] += r.get("controller_input_tokens", r.get("jev_input_tokens", 0))
                    ctrl["lat"] += r.get("controller_latency_s", r.get("jev_latency_s", 0.0))
                    for k, v in (r.get("controller_choices") or {}).items():
                        choices[k] = choices.get(k, 0) + v
                n_all += len(preds)
            else:
                acc.setdefault(dom, []).extend([1.0] * summ["n_correct"] + [0.0] * (summ["n"] - summ["n_correct"]))
                toks += [summ["completion_tokens_mean"]] * summ["n"]
        dm = domain_mean(acc) if set(acc) == set(doms) else None
        tot_choices = sum(choices.values()) or 1
        cells = [pct(mean(acc[x])) + f" ({len(acc[x])})" if x in acc else "—" for x in doms]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {pct(dm)} | {mean(toks):.0f} | "
                     + (f"{ctrl['calls'] / n_all:.2f} | {ctrl['tok'] / max(1, ctrl['calls']):.0f} | "
                        f"{ctrl['lat'] / max(1, ctrl['calls']):.3f} | " if n_all else "— | — | — | ")
                     + " | ".join(pct(choices.get(a, 0) / tot_choices) if n_all else "—"
                                  for a in ("BRANCH", "BACKTRACK", "ANSWER")) + " |")
        if dm is not None:
            points.append((m, mean(toks), dm))
    if args.ref:
        lines += ["", f"Paired vs **{args.ref}** (same problems; bootstrap 95% CI of the domain-mean difference):", "",
                  "| Method | fixed | broken | sign p | Δ domain mean | 95% CI | Δ mean tok |", "|---|---|---|---|---|---|---|"]
        R = data[args.ref]
        for m in order:
            if m == args.ref:
                continue
            common = []
            for d, (preds, _) in data[m].items():
                if preds is None or d not in R or R[d][0] is None:
                    continue
                rp = R[d][0]
                common += [(DOMAIN[d], preds[i], rp[i]) for i in preds if i in rp]
            if not common:
                continue
            fixed = sum(1 for _, a, b in common if a["correct"] and not b["correct"])
            broken = sum(1 for _, a, b in common if b["correct"] and not a["correct"])

            def diff(sample):
                by_a, by_b = {}, {}
                for dom, a, b in sample:
                    by_a.setdefault(dom, []).append(float(a["correct"]))
                    by_b.setdefault(dom, []).append(float(b["correct"]))
                return domain_mean(by_a) - domain_mean(by_b)

            rng = random.Random(0)
            by_dom = {}
            for x in common:
                by_dom.setdefault(x[0], []).append(x)
            bs = sorted(diff([x for v in by_dom.values() for x in (rng.choice(v) for _ in v)]) for _ in range(2000))
            dt = mean(a["completion_tokens"] - b["completion_tokens"] for _, a, b in common)
            lines.append(f"| {m} | {fixed} | {broken} | {sign_p(fixed, broken):.3f} | {100 * diff(common):+.1f} | "
                         f"[{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}] | {dt:+.0f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(text + "\n")
    if args.plot and points:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot")
            return 0
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for m, t, a in points:
            ax.scatter(t, 100 * a, color="#3b6ea8")
            ax.annotate(m, (t, 100 * a), textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set_xlabel("mean executor completion tokens / problem")
        ax.set_ylabel("domain-mean accuracy (%)")
        ax.set_title("Accuracy–cost operating points")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(ROOT / args.plot, dpi=150)
        print("plot:", args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
