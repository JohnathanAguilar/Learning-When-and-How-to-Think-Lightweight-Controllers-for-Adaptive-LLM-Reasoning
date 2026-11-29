"""Phase 1 report (final_evaluation_phases.md): experience-guided reasoning, Jev and static baselines on the five
held-out splits, eval seed 0. Reads results/final/phase1/e{8,14}/s0/*/predictions.jsonl; writes
results/final/phase1/report.md plus CSVs. Statistics follow CS269 plan §8 "Statistical reporting":

  * Primary metric: five-split macro-mean accuracy (each split weighted equally). Also per split, and the original
    two-split mean (frozen math_heldout 500 + game24_heldout).
  * Paired 95% CIs: bootstrap over problem IDs, resampled within each split and jointly across arms (B = 10,000).
  * Primary-contrast p-values: paired sign-flip permutation test on the macro difference (20,000 draws), Holm-
    adjusted over the 7 predeclared Phase 1 contrasts (plan §8: state vs no memory at 8B; Jev vs each static
    baseline at each executor size). Everything else is labelled exploratory (unadjusted).
  * Per split: fixes / breaks and the exact McNemar test.
  * Sensitivity: macro with the 4 MATH items flagged by the near-duplicate audit removed.

  python scripts/final/phase1_report.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "results" / "final" / "phase1"
SPLITS = ["math_heldout_1000", "game24_heldout", "compmath_heldout", "olympiad_heldout", "countdown_heldout"]
SHORT = {"math_heldout_1000": "MATH-1000", "game24_heldout": "Game24", "compmath_heldout": "Comp math",
         "olympiad_heldout": "Olympiad", "countdown_heldout": "Countdown"}
ARMS = {  # run-dir method name -> (arm id, label)
    "b0b_prompted_cot": ("cot", "CoT"),
    "stepwise_continue_only": ("continue_only", "CONTINUE-only"),
    "b1_fixed_parallel": ("fixed2", "Fixed two paths"),
    "b2_jev_adaptive": ("jev", "Jev (no memory)"),
    "jev_no_branch": ("jev_no_branch", "Jev no-BRANCH"),
    "jev_no_backtrack": ("jev_no_backtrack", "Jev no-BACKTRACK"),
    "b3_jev_question_memory": ("jev_qmem", "Jev + question memory"),
    "m_jev_state_memory": ("jev_smem", "Jev + state memory"),
    "abl_random_memory": ("jev_rmem", "Jev + random memory"),
}
LABEL = {a: lab for a, lab in ARMS.values()}
ORDER = [a for a, _ in ARMS.values()]
FLAGGED_MATH = {"mathtest_1201", "mathtest_1835", "mathtest_3965", "mathtest_4636"}
PRIMARY = [("e8", "jev_smem", "jev")] + [(e, "jev", b) for e in ("e8", "e14") for b in ("cot", "continue_only", "fixed2")]
EXPLORATORY = ([("e8", m, "jev") for m in ("jev_qmem", "jev_rmem")] + [("e8", "jev_smem", "jev_rmem"),
               ("e8", "jev_qmem", "jev_rmem")] +
               [(e, a, "jev") for e in ("e8", "e14") for a in ("jev_no_branch", "jev_no_backtrack")] +
               [(e, "fixed2", "cot") for e in ("e8", "e14")])
CROSS = ["cot", "continue_only", "fixed2", "jev", "jev_no_branch", "jev_no_backtrack"]   # 14B vs 8B, same arm
B, NPERM = 10_000, 20_000
RNG = np.random.default_rng(20261129)


def load() -> dict:
    """data[(exec, arm)][split] = dict(ids, correct, tokens, truncated, ...) aligned on sorted ids."""
    data = {}
    for f in sorted(P1.glob("e*/s0/*/predictions.jsonl")):
        ex, d = f.parts[-4], f.parent.name
        m = re.match(r"\d{8}-\d{6}_(.+)_(" + "|".join(SPLITS) + r")$", d)
        if not m or m.group(1) not in ARMS or not (f.parent / "summary.json").exists():
            continue
        arm, split = ARMS[m.group(1)][0], m.group(2)
        recs = {}
        for line in f.open():
            r = json.loads(line)
            dec = [c["choice"] for c in r.get("controller_decisions") or []]
            recs[r["id"]] = {
                "correct": bool(r["correct"]), "tokens": r.get("completion_tokens") or 0,
                "truncated": bool(r.get("truncated")), "error": r.get("error"), "pred": r.get("pred"),
                "gold": r.get("gold"), "n_paths": r.get("n_paths", 1), "choices": dec,
                "backtracks": len(r.get("backtracks") or []), "forks": (r.get("budget") or {}).get("forks_used", 0),
                "jev_usd": (r.get("jev_cost_usd") or 0) + (r.get("backtrack_jev_cost_usd") or 0)
                           + (r.get("jev_verify_cost_usd") or 0),
                "no_answer": r.get("pred") in (None, ""), "finish": r.get("finish_reason"),
                "hits": [h["id"] for c in (r.get("state") or {}).get("controller_log") or []
                         for h in ((c.get("memory") or {}).get("hits") or [])[:1]],
            }
        data.setdefault((ex, arm), {})[split] = recs
    return data


def aligned(data, keys, split, drop=frozenset()):
    ids = sorted(set.intersection(*(set(data[k][split]) for k in keys)) - drop)
    return ids, {k: np.array([data[k][split][i]["correct"] for i in ids], dtype=float) for k in keys}


def macro(vals: dict[str, float]) -> float:
    return float(np.mean([vals[s] for s in SPLITS]))


def paired(data, a, b, drop=frozenset()):
    """Macro difference a - b, bootstrap CI, permutation p, per-split fixes/breaks/McNemar."""
    per = {}
    boots = np.zeros(B)
    perms = np.zeros(NPERM)
    for s in SPLITS:
        ids, x = aligned(data, [a, b], s, drop if s == "math_heldout_1000" else frozenset())
        d = x[a] - x[b]
        n = len(d)
        idx = RNG.integers(0, n, size=(B, n))
        boots += d[idx].mean(1) / len(SPLITS)
        signs = RNG.choice([-1.0, 1.0], size=(NPERM, n))
        perms += (signs * d).mean(1) / len(SPLITS)
        fix, brk = int(((x[a] == 1) & (x[b] == 0)).sum()), int(((x[a] == 0) & (x[b] == 1)).sum())
        k, m = min(fix, brk), fix + brk
        p_mc = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
        per[s] = {"n": n, "acc_a": x[a].mean(), "acc_b": x[b].mean(), "diff": d.mean(), "fixes": fix,
                  "breaks": brk, "mcnemar_p": p_mc}
    obs = float(np.mean([per[s]["diff"] for s in SPLITS]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float((np.abs(perms) >= abs(obs) - 1e-12).mean())
    return {"diff": obs, "ci": (float(lo), float(hi)), "p_perm": max(p, 1 / NPERM), "per": per}


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def pct(x):
    return f"{100 * x:.1f}"


def main() -> int:
    data = load()
    keys = [(e, a) for e in ("e8", "e14") for a in ORDER if (e, a) in data]
    missing = [(k, s) for k in keys for s in SPLITS if s not in data[k]]
    if missing:
        print("missing cells:", missing)
        return 1
    frozen500 = set(json.loads((ROOT / "data/splits/math_heldout.json").read_text())["ids"])
    lines = ["# Phase 1 report: experience-guided reasoning, Jev and static baselines", "",
             "Five final held-out splits (2,163 questions), eval seed 0, frozen configurations "
             "(`scripts/run_final_phase1.sh`). Generated by `scripts/final/phase1_report.py`. "
             "Accuracy in %; CIs are 95% paired bootstrap over problem IDs; the macro mean weights each split "
             "equally.", ""]

    # ---- Table 1: accuracy
    rows = []
    lines += ["## 1. Accuracy", "", "| Executor | Arm | " + " | ".join(SHORT[s] for s in SPLITS) +
              " | **5-split macro** | 2-split (orig.) | Macro w/o 4 flagged |", "|---|---|" + "---:|" * 8]
    for k in keys:
        acc = {s: np.mean([r["correct"] for r in data[k][s].values()]) for s in SPLITS}
        m500 = np.mean([r["correct"] for i, r in data[k]["math_heldout_1000"].items() if i in frozen500])
        two = (m500 + acc["game24_heldout"]) / 2
        acc_nf = dict(acc, math_heldout_1000=np.mean([r["correct"] for i, r in data[k]["math_heldout_1000"].items()
                                                      if i not in FLAGGED_MATH]))
        rows.append({"executor": k[0], "arm": k[1], **{s: acc[s] for s in SPLITS}, "macro": macro(acc),
                     "two_split": two, "macro_no_flagged": macro(acc_nf)})
        lines.append(f"| {k[0][1:]}B | {LABEL[k[1]]} | " + " | ".join(pct(acc[s]) for s in SPLITS) +
                     f" | **{pct(macro(acc))}** | {pct(two)} | {pct(macro(acc_nf))} |")
    with (P1 / "table1_accuracy.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- Table 2: cost
    lines += ["", "## 2. Cost and truncation", "",
              "Completion tokens per question include every path and discarded backtrack tokens. Jev $ is the hosted "
              "controller's input-token cost.", "",
              "| Executor | Arm | Tokens / q (macro) | " + " | ".join(f"Tok {SHORT[s]}" for s in SPLITS) +
              " | Truncated % | No answer % | Jev $ total | Errors |", "|---|---|" + "---:|" * 10]
    crows = []
    for k in keys:
        tok = {s: np.mean([r["tokens"] for r in data[k][s].values()]) for s in SPLITS}
        allr = [r for s in SPLITS for r in data[k][s].values()]
        tr = np.mean([r["truncated"] for r in allr])
        na = np.mean([r["no_answer"] for r in allr])
        usd = sum(r["jev_usd"] for r in allr)
        err = sum(1 for r in allr if r["error"])
        crows.append({"executor": k[0], "arm": k[1], **{f"tok_{s}": tok[s] for s in SPLITS},
                      "tok_macro": macro(tok), "truncated": tr, "no_answer": na, "jev_usd": usd, "errors": err})
        lines.append(f"| {k[0][1:]}B | {LABEL[k[1]]} | {macro(tok):.0f} | " + " | ".join(f"{tok[s]:.0f}" for s in SPLITS)
                     + f" | {pct(tr)} | {pct(na)} | {usd:.2f} | {err} |")
    with (P1 / "table2_cost.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(crows[0]))
        w.writeheader()
        w.writerows(crows)

    # ---- Contrasts
    def contrast_block(title, specs, adjust, drop=frozenset()):
        res = [(e, a, b, paired(data, (e, a), (e, b), drop)) for e, a, b in specs]
        adj = holm([r[3]["p_perm"] for r in res]) if adjust else [None] * len(res)
        out = [f"### {title}", "", "| Executor | Contrast | Δ macro (pts) | 95% CI | p (perm.) | " +
               ("p Holm | " if adjust else "") + " | ".join(f"Δ {SHORT[s]} (fix/brk)" for s in SPLITS) + " |",
               "|---|---|---:|---|---:|" + ("---:|" if adjust else "") + "---|" * len(SPLITS)]
        crs = []
        for (e, a, b, r), pa in zip(res, adj):
            cells = [f"{100 * r['per'][s]['diff']:+.1f} ({r['per'][s]['fixes']}/{r['per'][s]['breaks']}"
                     f"{', p=' + format(r['per'][s]['mcnemar_p'], '.3f') if r['per'][s]['mcnemar_p'] < 0.05 else ''})"
                     for s in SPLITS]
            out.append(f"| {e[1:]}B | {LABEL[a]} − {LABEL[b]} | {100 * r['diff']:+.1f} | "
                       f"[{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] | {r['p_perm']:.4f} | " +
                       (f"{pa:.4f} | " if adjust else "") + " | ".join(cells) + " |")
            crs.append({"executor": e, "a": a, "b": b, "diff": r["diff"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1],
                        "p_perm": r["p_perm"], "p_holm": pa, **{f"diff_{s}": r["per"][s]["diff"] for s in SPLITS},
                        **{f"fix_{s}": r["per"][s]["fixes"] for s in SPLITS},
                        **{f"brk_{s}": r["per"][s]["breaks"] for s in SPLITS},
                        **{f"mcnemar_{s}": r["per"][s]["mcnemar_p"] for s in SPLITS}})
        return out + [""], crs

    lines += ["", "## 3. Paired contrasts", "",
              "Per-split cells: accuracy difference in points, then fixes / breaks (a right & b wrong / a wrong & b "
              "right); the exact McNemar p is shown when < 0.05 (unadjusted). The permutation p tests the macro "
              "difference.", ""]
    blk, prim = contrast_block("3a. Primary (predeclared, Holm-adjusted over 7)", PRIMARY, True)
    lines += blk
    blk, expl = contrast_block("3b. Exploratory (unadjusted)", EXPLORATORY, False)
    lines += blk
    # 14B vs 8B, same arm (different executors, same problems)
    cr = []
    for a in CROSS:
        res = paired({("x", "14"): data[("e14", a)], ("x", "8"): data[("e8", a)]}, ("x", "14"), ("x", "8"))
        cr.append((a, res))
    lines += ["### 3c. Executor scaling, 14B − 8B per arm (exploratory)", "",
              "| Arm | Δ macro | 95% CI | p (perm.) | " + " | ".join(f"Δ {SHORT[s]}" for s in SPLITS) + " |",
              "|---|---:|---|---:|" + "---:|" * len(SPLITS)]
    for a, r in cr:
        lines.append(f"| {LABEL[a]} | {100 * r['diff']:+.1f} | [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] | "
                     f"{r['p_perm']:.4f} | " + " | ".join(f"{100 * r['per'][s]['diff']:+.1f}" for s in SPLITS) + " |")
    # sensitivity: primary without flagged MATH items
    blk, prim_nf = contrast_block("3d. Sensitivity: primary contrasts without the 4 flagged MATH items",
                                  PRIMARY, True, drop=frozenset(FLAGGED_MATH))
    lines += [""] + blk
    with (P1 / "contrasts.csv").open("w", newline="") as fh:
        allc = [dict(c, set="primary") for c in prim] + [dict(c, set="exploratory") for c in expl] + \
               [dict(c, set="primary_no_flagged") for c in prim_nf]
        w = csv.DictWriter(fh, fieldnames=list(allc[0]))
        w.writeheader()
        w.writerows(allc)

    # ---- Actions
    lines += ["## 4. Controller actions", "",
              "Share of controller decisions (stepwise arms), mean decisions per question, share of questions "
              "with ≥1 BRANCH / ≥1 BACKTRACK, and the share whose first decision is ANSWER.", "",
              "| Executor | Arm | Split | Decisions / q | CONTINUE | BRANCH | BACKTRACK | ANSWER | Q with BRANCH | "
              "Q with BACKTRACK | First = ANSWER |", "|---|---|---|" + "---:|" * 8]
    arows = []
    for k in keys:
        if k[1] in ("cot", "fixed2"):
            continue
        for s in [*SPLITS, "all"]:
            recs = [r for ss in (SPLITS if s == "all" else [s]) for r in data[k][ss].values()]
            ch = Counter(c for r in recs for c in r["choices"])
            n = sum(ch.values()) or 1
            qb = np.mean([("BRANCH" in r["choices"]) or r["forks"] > 0 for r in recs])
            qk = np.mean([r["backtracks"] > 0 for r in recs])
            fa = np.mean([bool(r["choices"]) and r["choices"][0] == "ANSWER" for r in recs])
            row = {"executor": k[0], "arm": k[1], "split": s, "dec_per_q": sum(ch.values()) / len(recs),
                   **{a: ch[a] / n for a in ("CONTINUE", "BRANCH", "BACKTRACK", "ANSWER")},
                   "q_branch": qb, "q_backtrack": qk, "first_answer": fa}
            arows.append(row)
            if s == "all" or k[1] in ("jev", "jev_smem"):
                lines.append(f"| {k[0][1:]}B | {LABEL[k[1]]} | {SHORT.get(s, 'all')} | {row['dec_per_q']:.2f} | " +
                             " | ".join(pct(row[a]) for a in ("CONTINUE", "BRANCH", "BACKTRACK", "ANSWER")) +
                             f" | {pct(qb)} | {pct(qk)} | {pct(fa)} |")
    with (P1 / "actions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(arows[0]))
        w.writeheader()
        w.writerows(arows)

    # ---- Memory mechanism: divergence from no-memory Jev
    lines += ["", "## 5. Memory mechanism (8B)", "",
              "Divergence = share of questions whose controller decision sequence differs from Jev without memory "
              "(same question, same seed). Outcome flips are counted only among diverged questions.", "",
              "| Arm | Diverged % | Δ acc among diverged (pts) | fixes / breaks among diverged | Δ acc among "
              "identical (pts) |", "|---|---:|---:|---|---:|"]
    for a in ("jev_qmem", "jev_smem", "jev_rmem"):
        div, fx, bk, nd, same_d = 0, 0, 0, 0, []
        dd = []
        for s in SPLITS:
            for i, r in data[("e8", a)][s].items():
                r0 = data[("e8", "jev")][s].get(i)
                if r0 is None:
                    continue
                nd += 1
                if r["choices"] != r0["choices"]:
                    div += 1
                    dd.append(r["correct"] - r0["correct"])
                    fx += r["correct"] and not r0["correct"]
                    bk += r0["correct"] and not r["correct"]
                else:
                    same_d.append(r["correct"] - r0["correct"])
        lines.append(f"| {LABEL[a]} | {pct(div / nd)} | {100 * np.mean(dd):+.1f} | {fx} / {bk} | "
                     f"{100 * np.mean(same_d):+.1f} |")
    lines += ["", "A non-zero Δ among identical decision sequences measures executor sampling noise that is not "
              "caused by the controller (vLLM batching is not bit-deterministic).", ""]

    # ---- Grader sanity and caveats
    sus = []
    for k in keys:
        for s in SPLITS:
            for i, r in data[k][s].items():
                p, g = (str(r["pred"] or "").replace(" ", ""), str(r["gold"] or "").replace(" ", ""))
                if not r["correct"] and p and p == g:
                    sus.append((k, s, i))
    lines += ["## 6. Checks and caveats", "",
              f"* Errors: {sum(c['errors'] for c in crows)} across {sum(len(data[k][s]) for k in keys for s in SPLITS):,}"
              " episodes.",
              f"* Grader: {len(sus)} graded-wrong answers whose prediction equals the gold string up to spaces "
              f"(possible false negatives){': ' + ', '.join(f'{k[0]}/{k[1]}/{i}' for k, s, i in sus[:10]) if sus else ''}.",
              "* `mathtest_4791` (answer `70, 110` vs gold `70,110`) is a math-verify false negative for the arms "
              "that put a space in the list; 1 item = 0.1 pts on MATH-1000. Left as graded (frozen grader).",
              "* 14B CoT on Game24 (25% vs 49% at 8B) is model behaviour, not grading: no-answers are all "
              "truncations, and 35 of its 60 answered questions use a number twice or invent one, against 6 of "
              "55 for 8B CoT. Stepwise arms at 14B do not show this.",
              "* One eval seed (decided 2026-11-29): CIs cover problem sampling only, not seed variance.",
              "* Request concurrency was raised 16 → 32 partway through (2026-11-29); per-question seeds make this "
              "result-neutral, but wall-clock latency is not comparable across cells and is not reported.",
              "* The 8B and 14B blocks ran concurrently on separate GPUs from 17:32 UTC; served models were "
              "verified per run (`config.json` server_models).",
              "* 4 frozen MATH items resemble RL-training items (audit Jaccard 0.74–0.83); §3d shows the primary "
              "contrasts without them.",
              "* Countdown uses the Game24 memory and competition math / OlympiadBench the MATH memory "
              "(predeclared, `retrieval.domain_for`).", ""]
    (P1 / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
