"""Final-test report for the intervention_v1 controllers (smaller token penalty + entropy bonus), on the five held-out
splits, eval seed 0 (scripts/run_final_intervention.sh). Compares against the Phase 2 arms of the same executor.

  * Primary (fixed before results were read), Holm-adjusted over 3: new GRPO − Phase 2 GRPO for E8-C1.7B, E8-C4B,
    E14-C1.7B. Same executor, controller size, budgets, view, actions, splits and eval seed; only the training differs.
  * Added cell E14-C4B (trained after the first three results were read): new − Phase 2 GRPO, reported unadjusted
    and outside the primary family. Skipped if its runs are not all present.
  * Exploratory (unadjusted): new GRPO vs Jev, prompted controller (same size), CONTINUE-only and fixed two paths.
These splits were already used in the Phase 1/2 reports (which motivated this follow-up), so all results are an
exploratory follow-up, not an independent confirmation.

  python scripts/final/intervention_report.py
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_report as p1  # noqa: E402
import phase2_report as p2  # noqa: E402

ROOT = p1.ROOT
OUT = ROOT / "results" / "final" / "intervention"
SPLITS, SHORT, pct, macro, paired, holm = p1.SPLITS, p1.SHORT, p1.pct, p1.macro, p1.paired, p1.holm
PRIMARY_CELLS = [("e8", "c17"), ("e8", "c4"), ("e14", "c17")]
ADDED_CELLS = [("e14", "c4")]


def label(arm: str) -> str:
    if arm.startswith("new_"):
        return f"New GRPO {p2.CTRL[arm[4:]]}"
    return p2.label(arm)


def load() -> dict:
    data = p2.load()
    for f in sorted(OUT.glob("e*/s0/*/predictions.jsonl")):
        m = re.match(r"\d{8}-\d{6}_rl_m_grpo_multi_(" + "|".join(SPLITS) + r")_(c17|c4)$", f.parent.name)
        if m and (f.parent / "summary.json").exists():
            data.setdefault((f.parts[-4], "new_" + m.group(2)), {})[m.group(1)] = p1.load_predictions(f)
    return data


def best_iter(e: str, c: str) -> str:
    it = ROOT / f"results/rl/intervention/rl_{e}_{c}_intervention_v1_trainseed01/adapter_best/iteration.txt"
    return it.read_text().strip() if it.exists() else "?"


def main() -> int:
    data = load()
    added = [(e, c) for e, c in ADDED_CELLS if all(s in data.get((e, f"new_{c}"), {}) for s in SPLITS)]
    CELLS = PRIMARY_CELLS + added
    keys = [(e, a) for e, c in CELLS for a in ("continue_only", "jev", f"b4_{c}", f"grpo_{c}", f"new_{c}")]
    missing = [(k, s) for k in keys for s in SPLITS if k not in data or s not in data[k]]
    if missing:
        print("missing cells:", missing)
        return 1
    L = ["# Final test: GRPO with a smaller token penalty and an entropy bonus", "",
         "Five held-out splits (2,163 questions), eval seed 0, same method config, budgets and splits as Phase 2 "
         "(`scripts/run_final_intervention.sh`). New arms use each run's predeclared `adapter_best/` "
         "(training: reward lambda 0.05, entropy coefficient 0.005; both picked on calibration, "
         "`results/rl/intervention/pick_*.json`). Other arms are the Phase 1/2 runs of the same executor. Accuracy in %; "
         "95% paired bootstrap CIs over problem IDs; the macro mean weights each split equally.", "",
         "**Caveat:** these splits were already used in the Phase 1/2 reports that motivated this follow-up, so the "
         "results are an exploratory follow-up, not an independent confirmation. One training seed and one eval seed "
         "per cell.", "", "## 1. Accuracy and cost", "",
         "| Executor | Arm | " + " | ".join(SHORT[s] for s in SPLITS) + " | **5-split macro** | Tokens / q (macro) | "
         "Truncated % | Errors |", "|---|---|" + "---:|" * 9]
    rows, tokm = [], {}
    for k in keys:
        acc = {s: np.mean([r["correct"] for r in data[k][s].values()]) for s in SPLITS}
        tok = {s: np.mean([r["tokens"] for r in data[k][s].values()]) for s in SPLITS}
        allr = [r for s in SPLITS for r in data[k][s].values()]
        tokm[k] = macro(tok)
        rows.append({"executor": k[0], "arm": k[1], **acc, "macro": macro(acc), "tok_macro": macro(tok),
                     "truncated": np.mean([r["truncated"] for r in allr]), "errors": sum(bool(r["error"]) for r in allr)})
        lab = label(k[1])
        if k[1].startswith("new_"):
            lab = f"**{lab} (iter {best_iter(k[0], k[1][4:])})**"
        elif k[1].startswith("grpo_"):
            lab = f"Phase 2 {lab} (iter {p2.BEST_ITER[(k[0], k[1][5:])]})"
        L.append(f"| {k[0][1:]}B | {lab} | " + " | ".join(pct(acc[s]) for s in SPLITS) +
                 f" | **{pct(macro(acc))}** | {macro(tok):.0f} | {pct(rows[-1]['truncated'])} | {rows[-1]['errors']} |")
    with (OUT / "table_accuracy_cost.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def block(title, specs, adjust):
        res = [(e, a, b, paired(data, (e, a), (e, b))) for e, a, b in specs]
        adj = holm([r[3]["p_perm"] for r in res]) if adjust else [None] * len(res)
        out = [f"### {title}", "", "| Executor | Contrast | Δ macro (pts) | 95% CI | p (perm.) | " +
               ("p Holm | " if adjust else "") + "Δ tokens / q | " +
               " | ".join(f"Δ {SHORT[s]} (fix/brk)" for s in SPLITS) + " |",
               "|---|---|---:|---|---:|" + ("---:|" if adjust else "") + "---:|" + "---|" * len(SPLITS)]
        crs = []
        for (e, a, b, r), pa in zip(res, adj):
            cells = [f"{100 * r['per'][s]['diff']:+.1f} ({r['per'][s]['fixes']}/{r['per'][s]['breaks']}"
                     f"{', p=' + format(r['per'][s]['mcnemar_p'], '.3f') if r['per'][s]['mcnemar_p'] < 0.05 else ''})"
                     for s in SPLITS]
            dt = tokm[(e, a)] - tokm[(e, b)]
            lb = ("Phase 2 " if b.startswith("grpo_") else "") + label(b)
            out.append(f"| {e[1:]}B | {label(a)} − {lb} | {100 * r['diff']:+.1f} | "
                       f"[{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] | {r['p_perm']:.4f} | " +
                       (f"{pa:.4f} | " if adjust else "") + f"{dt:+.0f} | " + " | ".join(cells) + " |")
            crs.append({"executor": e, "a": a, "b": b, "diff": r["diff"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1],
                        "p_perm": r["p_perm"], "p_holm": pa, "d_tokens": dt})
        return out + [""], crs

    primary = [(e, f"new_{c}", f"grpo_{c}") for e, c in PRIMARY_CELLS]
    extra = [(e, f"new_{c}", f"grpo_{c}") for e, c in added]
    expl = [(e, f"new_{c}", b) for e, c in CELLS for b in ("jev", f"b4_{c}", "continue_only")]
    L += ["", "## 2. Paired contrasts", "",
          "Per-split cells: Δ points, then fixes / breaks; the exact McNemar p is shown when < 0.05 (unadjusted).", ""]
    blk, prim = block("2a. Primary (fixed before results, Holm-adjusted over 3)", primary, True)
    L += blk
    blk, ex = block("2b. Exploratory (unadjusted)", expl, False)
    L += blk
    if extra:
        blk, ad = block("2c. Added cell, trained after the first results were read (unadjusted)", extra, False)
        L += blk
        ex += ad
    with (OUT / "contrasts.csv").open("w", newline="") as fh:
        allc = [dict(c, set="primary") for c in prim] + [dict(c, set="exploratory") for c in ex]
        w = csv.DictWriter(fh, fieldnames=list(allc[0]))
        w.writeheader()
        w.writerows(allc)

    L += ["## 3. Controller actions (all splits)", "",
          "| Executor | Arm | Decisions / q | CONTINUE | BRANCH | BACKTRACK | ANSWER | Q with BRANCH | Q with BACKTRACK |",
          "|---|---|" + "---:|" * 7]
    arows = []
    for k in keys:
        if k[1] == "continue_only":
            continue
        for s in [*SPLITS, "all"]:
            recs = [r for ss in (SPLITS if s == "all" else [s]) for r in data[k][ss].values()]
            ch = Counter(c for r in recs for c in r["choices"])
            n = sum(ch.values()) or 1
            row = {"executor": k[0], "arm": k[1], "split": s, "dec_per_q": sum(ch.values()) / len(recs),
                   **{a: ch[a] / n for a in ("CONTINUE", "BRANCH", "BACKTRACK", "ANSWER")},
                   "q_branch": np.mean([("BRANCH" in r["choices"]) or r["forks"] > 0 for r in recs]),
                   "q_backtrack": np.mean([r["backtracks"] > 0 for r in recs])}
            arows.append(row)
            if s == "all":
                lb = ("Phase 2 " if k[1].startswith("grpo_") else "") + label(k[1])
                L.append(f"| {k[0][1:]}B | {lb} | {row['dec_per_q']:.2f} | " +
                         " | ".join(pct(row[a]) for a in ("CONTINUE", "BRANCH", "BACKTRACK", "ANSWER")) +
                         f" | {pct(row['q_branch'])} | {pct(row['q_backtrack'])} |")
    with (OUT / "actions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(arows[0]))
        w.writeheader()
        w.writerows(arows)
    L += ["", "Per-split action rates are in `actions.csv`.", ""]
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
