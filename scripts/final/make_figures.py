"""Paper figures from the Phase 1 / Phase 2 final-evaluation reports, plus code-drawn method diagrams.

  python scripts/final/make_figures.py          # writes figures/*.png (200 dpi) and figures/*.pdf

Inputs: results/final/phase{1,2}/*.csv (written by phase{1,2}_report.py) and, for the training curves,
results/rl/rl_e*_c*_recipe_v2_trainseed01/eval.jsonl. Colors: validated categorical slots (dataviz reference
palette, adjacent + 3-slot all-pairs checks pass on white); sub-3:1 slots always carry direct labels or values.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
P1, P2 = ROOT / "results/final/phase1", ROOT / "results/final/phase2"

# ---- palette (light chart surface #ffffff)
S1, S2, S3, S4, S5, S6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div", ["#c4501a", "#f6a57c", "#efefef", "#6aabf1", "#1757ac"])

SPLITS = ["math_heldout_1000", "game24_heldout", "compmath_heldout", "olympiad_heldout", "countdown_heldout"]
SHORT = {"math_heldout_1000": "MATH-1000", "game24_heldout": "Game24", "compmath_heldout": "Comp math",
         "olympiad_heldout": "OlympiadBench", "countdown_heldout": "Countdown"}
CTRL = {"c06": "0.6B", "c17": "1.7B", "c4": "4B"}
LABEL = {"cot": "CoT", "continue_only": "CONTINUE-only", "fixed2": "Fixed two paths", "jev": "Jev",
         "jev_no_branch": "Jev no-BRANCH", "jev_no_backtrack": "Jev no-BACKTRACK", "jev_qmem": "Jev + question mem.",
         "jev_smem": "Jev + state mem.", "jev_rmem": "Jev + random mem.",
         **{f"b4_{c}": f"Prompted {v}" for c, v in CTRL.items()}, **{f"grpo_{c}": f"GRPO {v}" for c, v in CTRL.items()}}
EX = {"e8": "8B executor", "e14": "14B executor"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "legend.labelcolor": INK2, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def read(path: Path) -> list[dict]:
    with path.open() as fh:
        return [{k: (float(v) if _num(v) else v) for k, v in r.items()} for r in csv.DictReader(fh)]


def _num(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def save(fig, name: str):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def load_rows():
    acc = {}
    for r in read(P1 / "table1_accuracy.csv"):
        acc[(r["executor"], r["arm"])] = r
    for r in read(P2 / "table_accuracy_cost.csv"):
        acc.setdefault((r["executor"], r["arm"]), r)
    tok = {(r["executor"], r["arm"]): r for r in read(P1 / "table2_cost.csv")}
    for r in read(P2 / "table_accuracy_cost.csv"):
        tok.setdefault((r["executor"], r["arm"]), r)
    con = read(P1 / "contrasts.csv") + read(P2 / "contrasts.csv")
    act = read(P1 / "actions.csv") + [r for r in read(P2 / "actions.csv") if r["arm"].startswith(("b4_", "grpo_"))]
    return acc, tok, con, act


def hgrid(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ figures
def fig_grpo_grid(acc, con, split: str = "macro"):
    """3x3 per executor: rows = controller size; columns = CoT, Jev (no memory), GRPO. CoT and Jev use no
    controller, so each is one merged cell spanning the rows. GRPO cells also show the difference from Jev
    (* = Holm p < 0.05 among the 12 primary Phase 2 contrasts)."""
    prim = {(c["executor"], c["a"], c["b"]): c for c in con if c.get("set") == "primary"}
    key = split
    if split == "macro":
        lo, hi = 50, 60                               # colour range of the sequential scale
    else:                                             # per split: range from the cells shown, padded
        vs = [100 * acc[(e, a)][key] for e in ("e8", "e14") for a in ("cot", "jev", *[f"grpo_{c}" for c in CTRL])]
        lo, hi = min(vs) - 2, max(vs) + 2

    def shade(v):
        return SEQ(min(max((v - lo) / (hi - lo), 0), 1))

    def ink(v):                                       # dark text on light cells, white on dark (by luminance)
        r, g_, b, _ = shade(v)
        return INK if 0.2126 * r + 0.7152 * g_ + 0.0722 * b > 0.5 else "white"

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.12})
    for ax, e in zip(axes, ("e8", "e14")):
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.invert_yaxis()
        for j, arm in enumerate(("cot", "jev")):      # merged cells
            v = 100 * acc[(e, arm)][key]
            ax.add_patch(FancyBboxPatch((j + 0.04, 0.04), 0.92, 2.92, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=shade(v), edgecolor="white", linewidth=2))
            ax.text(j + 0.5, 1.5, f"{v:.1f}", ha="center", va="center", fontsize=13, fontweight="bold",
                    color=ink(v))
            ax.text(j + 0.5, 1.85, "no controller" if arm == "cot" else "hosted controller", ha="center",
                    va="center", fontsize=7, color=ink(v))
        jev = 100 * acc[(e, "jev")][key]
        for i, c in enumerate(CTRL):
            g = 100 * acc[(e, f"grpo_{c}")][key]
            ax.add_patch(FancyBboxPatch((2.04, i + 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=shade(g), edgecolor="white", linewidth=2))
            tc = ink(g)
            ax.text(2.5, i + 0.42, f"{g:.1f}", ha="center", va="center", fontsize=11, fontweight="bold", color=tc)
            row = prim.get((e, f"grpo_{c}", "jev"))
            if split == "macro":
                mark = "*" if row and row["p_holm"] < 0.05 else ""
            else:
                mark = "†" if row and row[f"mcnemar_{split}"] < 0.05 else ""
            ax.text(2.5, i + 0.74, f"{g - jev:+.1f} vs Jev" + mark,
                    ha="center", va="center", fontsize=7, color=tc)
        ax.set_xticks([0.5, 1.5, 2.5], ["CoT", "Jev (no memory)", "GRPO"])
        ax.set_yticks([0.5, 1.5, 2.5], [f"{v} controller" for v in CTRL.values()] if e == "e8" else [])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.xaxis.tick_top()
        ax.set_title(EX[e], pad=24)
    if split == "macro":
        note = ("Five-split macro-mean accuracy (%) on the final held-out sets, eval seed 0. "
                "* = Holm-adjusted p < 0.05 (12 primary Phase 2 contrasts).")
        title, name = "Multi-turn GRPO controllers vs CoT and Jev", "fig01_grpo_grid_3x3"
    else:
        n = {"math_heldout_1000": 1000, "game24_heldout": 100, "compmath_heldout": 163, "olympiad_heldout": 500,
             "countdown_heldout": 400}[split]
        note = (f"Accuracy (%) on {SHORT[split]} (n = {n}), eval seed 0; colour range {lo:.0f}–{hi:.0f}%. "
                "† = exact McNemar p < 0.05 vs Jev (per split, unadjusted).")
        title = f"Multi-turn GRPO controllers vs CoT and Jev: {SHORT[split]}"
        name = f"fig01_grpo_grid_3x3_{split.replace('_heldout', '').replace('_1000', '')}"
    fig.text(0.5, -0.04, note, ha="center", color=INK2, fontsize=8)
    fig.suptitle(title, y=1.06, fontweight="bold", color=INK)
    save(fig, name)


def fig_grid_per_dataset(acc, con):
    """One heatmap: rows = the five held-out splits + the macro mean; columns = CoT, Jev (no memory) and the three
    GRPO controllers, grouped by executor. Colour is scaled within each row (accuracy levels differ by split);
    GRPO cells add the difference from Jev of the same executor (* Holm p < 0.05 for the macro row,
    † exact McNemar p < 0.05 per split, unadjusted)."""
    prim = {(c["executor"], c["a"], c["b"]): c for c in con if c.get("set") == "primary"}
    rows = [*SPLITS, "macro"]
    cols = [(e, a) for e in ("e8", "e14") for a in ("cot", "jev", "grpo_c06", "grpo_c17", "grpo_c4")]
    head = {"cot": "CoT", "jev": "Jev", "grpo_c06": "GRPO\n0.6B", "grpo_c17": "GRPO\n1.7B", "grpo_c4": "GRPO\n4B"}
    gap = 0.35                                        # space between the executor groups
    xs = [j + (gap if j >= 5 else 0) for j in range(len(cols))]
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    for i, r in enumerate(rows):
        vals = [100 * acc[k][r] for k in cols]
        lo, hi = min(vals), max(vals)
        y = i + (0.25 if r == "macro" else 0)
        for x, (e, a), v in zip(xs, cols, vals):
            t = (v - lo) / (hi - lo) if hi > lo else 0.5
            col = SEQ(0.12 + 0.78 * t)
            ax.add_patch(FancyBboxPatch((x + 0.04, y + 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.05",
                                        facecolor=col, edgecolor="white", linewidth=1.5))
            rr, gg, bb, _ = col
            tc = INK if 0.2126 * rr + 0.7152 * gg + 0.0722 * bb > 0.5 else "white"
            if a.startswith("grpo_"):
                jev = 100 * acc[(e, "jev")][r]
                row = prim.get((e, a, "jev"))
                if r == "macro":
                    mark = "*" if row and row["p_holm"] < 0.05 else ""
                else:
                    mark = "†" if row and row[f"mcnemar_{r}"] < 0.05 else ""
                ax.text(x + 0.5, y + 0.4, f"{v:.1f}", ha="center", va="center", fontsize=10, fontweight="bold",
                        color=tc)
                ax.text(x + 0.5, y + 0.72, f"{v - jev:+.1f}{mark}", ha="center", va="center", fontsize=7, color=tc)
            else:
                ax.text(x + 0.5, y + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=10, fontweight="bold",
                        color=tc)
    ax.set_xlim(0, xs[-1] + 1)
    ax.set_ylim(len(rows) + 0.25, 0)
    ax.set_yticks([i + 0.5 + (0.25 if r == "macro" else 0) for i, r in enumerate(rows)],
                  [SHORT.get(r, "5-split macro") for r in rows], fontsize=9)
    ax.set_xticks([x + 0.5 for x in xs], [head[a] for _, a in cols], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for e, x0 in (("e8", xs[0]), ("e14", xs[5])):
        ax.text(x0 + 2.5, -0.85, EX[e], ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    ax.axhline(len(SPLITS) + 0.12, color=AXIS, linewidth=0.8, xmin=0.01, xmax=0.99)
    fig.suptitle("CoT, Jev and multi-turn GRPO on every held-out split", fontweight="bold", color=INK, y=1.08)
    fig.text(0.5, 0.0, "Accuracy (%), eval seed 0. Colour is scaled within each row (darker = higher in that row). "
             "Small number under GRPO = difference from Jev with the same executor;\n† exact McNemar p < 0.05 "
             "(per split, unadjusted), * Holm-adjusted p < 0.05 (macro row, 12 primary Phase 2 contrasts).",
             ha="center", va="top", fontsize=8, color=INK2)
    save(fig, "fig01b_grid_per_dataset")


def fig_macro_all(acc):
    arms = ["cot", "continue_only", "fixed2", "jev", "jev_no_branch", "jev_no_backtrack", "jev_qmem", "jev_smem",
            "jev_rmem", "b4_c06", "grpo_c06", "b4_c17", "grpo_c17", "b4_c4", "grpo_c4"]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    y = np.arange(len(arms))[::-1]
    val = {e: [100 * acc[(e, a)]["macro"] if (e, a) in acc else np.nan for a in arms] for e in ("e8", "e14")}
    for e, col, dy, mk in (("e8", S1, 0.14, "o"), ("e14", S2, -0.14, "D")):
        xs = val[e]
        other = val["e14" if e == "e8" else "e8"]
        ax.scatter(xs, y + dy, s=42, color=col, marker=mk, edgecolor="white", linewidth=1.5, zorder=3, label=EX[e])
        for xi, oi, yi in zip(xs, other, y + dy):   # lower of the pair labelled on the left, higher on the right
            if not np.isnan(xi):
                left = not np.isnan(oi) and (xi < oi or (xi == oi and e == "e8"))
                ax.text(xi + (-0.6 if left else 0.6), yi, f"{xi:.1f}", va="center", fontsize=7, color=INK2,
                        ha="right" if left else "left")
    for k in (3, 9):   # group separators: static | Jev family | learned controllers
        ax.axhline(len(arms) - k - 0.5, color=GRID, linewidth=0.8)
    ax.set_yticks(y, [LABEL[a] for a in arms])
    ax.set_xlabel("Five-split macro-mean accuracy (%)")
    ax.set_xlim(30, 64)
    hgrid(ax)
    ax.legend(loc="lower left")
    ax.set_title("All arms, final held-out evaluation (memory arms: 8B only)", loc="left")
    save(fig, "fig02_macro_accuracy_all_arms")


def fig_split_heatmap(acc):
    arms = ["cot", "continue_only", "fixed2", "jev", "jev_no_branch", "jev_no_backtrack", "b4_c06", "grpo_c06",
            "b4_c17", "grpo_c17", "b4_c4", "grpo_c4"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for ax, e in zip(axes, ("e8", "e14")):
        m = np.array([[100 * acc[(e, a)][s] for s in SPLITS] + [100 * acc[(e, a)]["macro"]] for a in arms])
        ax.imshow(m, cmap=SEQ, vmin=0, vmax=95, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 55 else INK, fontweight="bold" if j == 5 else "normal")
        ax.set_xticks(range(6), [SHORT[s] for s in SPLITS] + ["Macro"], rotation=30, ha="right")
        ax.set_yticks(range(len(arms)), [LABEL[a] for a in arms])
        ax.axvline(4.5, color="white", linewidth=3)
        for k in (2.5, 5.5):
            ax.axhline(k, color="white", linewidth=3)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(EX[e])
    fig.suptitle("Accuracy (%) per held-out split", fontweight="bold", color=INK, y=1.0)
    save(fig, "fig03_accuracy_per_split_heatmap")


def fig_acc_vs_tokens(acc, tok, prompted=True):
    """prompted=False: no prompted-Qwen points or prompted -> GRPO arrows (fig04b)."""
    fam = {"CoT": (NEUTRAL, "s", ["cot"]),                     # static baselines: one shape each
           "CONTINUE-only": (NEUTRAL, "P", ["continue_only"]),
           "Fixed two paths": (NEUTRAL, "X", ["fixed2"]),
           "Jev (no memory, ablations)": (S1, "o", ["jev", "jev_no_branch", "jev_no_backtrack"]),
           "Prompted Qwen": (S2, "^", ["b4_c06", "b4_c17", "b4_c4"]),
           "GRPO": (S3, "D", ["grpo_c06", "grpo_c17", "grpo_c4"])}
    off = {  # (dx pt, dy pt, ha) per panel, placed by hand against the rendered layout
        "e8": {"cot": (-8, 10, "right"), "continue_only": (-8, -11, "right"), "fixed2": (-8, 8, "right"),
               "jev": (-8, 10, "right"), "jev_no_branch": (8, 6, "left"), "jev_no_backtrack": (10, 6, "left"),
               "b4_c17": (10, -4, "left"), "b4_c4": (-8, 8, "right"), "grpo_c06": (10, -8, "left"),
               "grpo_c17": (10, 0, "left"), "grpo_c4": (-8, -9, "right")},
        "e14": {"cot": (-8, -8, "right"), "continue_only": (-8, -7, "right"), "fixed2": (-8, 8, "right"),
                "jev": (-8, 6, "right"), "jev_no_branch": (10, -8, "left"), "jev_no_backtrack": (10, -4, "left"),
                "b4_c17": (10, -6, "left"), "b4_c4": (-8, 0, "right"), "grpo_c06": (8, 6, "left"),
                "grpo_c17": (8, -10, "left"), "grpo_c4": (-8, 6, "right")}}
    lo, hi = 51, 60
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, e in zip(axes, ("e8", "e14")):
        for c in (CTRL if prompted else []):   # prompted -> GRPO, same controller size
            p, g = (e, f"b4_{c}"), (e, f"grpo_{c}")
            py = max(100 * acc[p]["macro"], lo + 0.25)
            ax.annotate("", xy=(tok[g]["tok_macro"], 100 * acc[g]["macro"]), xytext=(tok[p]["tok_macro"], py),
                        arrowprops=dict(arrowstyle="-|>", color=S3, alpha=0.45, linewidth=1, shrinkA=5, shrinkB=6))
        for name, (col, mk, arms) in fam.items():
            if not prompted and name == "Prompted Qwen":
                continue
            pts = [(tok[(e, a)]["tok_macro"], 100 * acc[(e, a)]["macro"], a) for a in arms]
            on = [q for q in pts if q[1] >= lo]
            ax.scatter([q[0] for q in on], [q[1] for q in on], s=70 if mk in "PX" else 50, color=col, marker=mk,
                       edgecolor="white", linewidth=1.2 if mk in "PX" else 1.5, zorder=3, label=name)
            for x, yv, a in pts:
                if yv < lo:     # off-scale outlier: marker on the floor + value
                    ax.scatter([x], [lo + 0.25], s=50, color=col, marker="v", edgecolor="white", linewidth=1.5,
                               zorder=3, clip_on=False)
                    ax.annotate(f"{LABEL[a]}: {yv:.1f}% (off scale)", (x, lo + 0.25), xytext=(8, 2),
                                textcoords="offset points", fontsize=7, color=INK2, va="center")
                    continue
                dx, dy, ha = off[e][a]
                ax.annotate(LABEL[a], (x, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK2,
                            ha=ha, va="center")
        ax.set_xlabel("Completion tokens per question (macro over splits)")
        ax.set_title(EX[e], loc="left")
        ax.set_xlim(600, 3900)
        ax.set_ylim(lo, hi)
        hgrid(ax, "both")
    axes[0].set_ylabel("Five-split macro accuracy (%)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Accuracy vs executor compute" + (" (arrows: prompted → GRPO, same controller)" if prompted
                 else ": GRPO, Jev and static baselines"), fontweight="bold", color=INK, y=1.02)
    save(fig, "fig04_accuracy_vs_tokens" if prompted else "fig04b_accuracy_vs_tokens_no_prompted")


def fig_acc_vs_tokens_by_split(acc, tok, e: str):
    """Accuracy vs tokens per held-out split for one executor (GRPO, Jev + ablations, static baselines)."""
    arms = [("cot", NEUTRAL, "s"), ("continue_only", NEUTRAL, "P"), ("fixed2", NEUTRAL, "X"),
            ("jev", S1, "o"), ("jev_no_branch", S1, "v"), ("jev_no_backtrack", S1, "^"),
            ("grpo_c06", S3, "D"), ("grpo_c17", S3, "*"), ("grpo_c4", S3, "h")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    for ax, s in zip(axes.flat, SPLITS):
        for a, col, mk in arms:
            ax.scatter(tok[(e, a)][f"tok_{s}"], 100 * acc[(e, a)][s], s={"*": 150, "P": 80, "X": 80, "h": 80}.get(mk, 60),
                       color=col, marker=mk, edgecolor="white", linewidth=1.0, alpha=0.92, zorder=3, label=LABEL[a])
        ax.set_title(SHORT[s], loc="left")
        ax.set_xlabel("Completion tokens / question")
        ax.set_ylabel("Accuracy (%)")
        ax.margins(0.12)
        hgrid(ax, "both")
    leg = axes.flat[5]
    leg.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    leg.legend(h, lab, loc="center", fontsize=9, title="Gray: static · blue: Jev · green: GRPO",
               title_fontsize=8, labelspacing=0.9)
    fig.suptitle(f"Accuracy vs executor compute per held-out split, {EX[e]}", fontweight="bold", color=INK, y=1.01)
    fig.text(0.5, 0.965, "Each panel has its own axis ranges (zoomed to the data); exact values in fig03 / the reports.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, f"fig04{'c' if e == 'e8' else 'd'}_accuracy_vs_tokens_by_split_{e[1:]}b")


def fig_tokens_per_split(tok):
    arms = [("cot", S1), ("continue_only", S2), ("fixed2", S3), ("jev", S4), ("grpo_c17", S5), ("grpo_c4", S6)]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    w = 0.13
    x = np.arange(len(SPLITS))
    for ax, e in zip(axes, ("e8", "e14")):
        for k, (a, col) in enumerate(arms):
            v = [tok[(e, a)][f"tok_{s}"] for s in SPLITS]
            ax.bar(x + (k - 2.5) * w, v, w * 0.88, color=col, label=LABEL[a], edgecolor="white", linewidth=0.5)
        ax.set_ylabel("Tokens / question")
        ax.set_title(EX[e], loc="left")
        hgrid(ax, "y")
    axes[1].set_xticks(x, [SHORT[s] for s in SPLITS])
    axes[0].legend(ncol=6, loc="upper left", bbox_to_anchor=(0, 1.32), fontsize=8)
    fig.suptitle("Executor completion tokens per question, by split", fontweight="bold", color=INK, y=1.04)
    save(fig, "fig05_tokens_per_split")


def fig_actions(act):
    arms = ["jev", "b4_c06", "grpo_c06", "b4_c17", "grpo_c17", "b4_c4", "grpo_c4"]
    acts = [("CONTINUE", "#c2c2c2"), ("BRANCH", S1), ("BACKTRACK", S2), ("ANSWER", S3)]
    idx = {(r["executor"], r["arm"], r["split"]): r for r in act}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, e in zip(axes, ("e8", "e14")):
        y = np.arange(len(arms))[::-1]
        left = np.zeros(len(arms))
        for name, col in acts:
            v = np.array([100 * idx[(e, a, "all")][name] for a in arms])
            ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.66, label=name)
            for yi, l0, vi in zip(y, left, v):
                if vi >= 7:
                    ax.text(l0 + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=7,
                            color=INK if col in ("#c2c2c2", S3, S2) else "white")
            left += v
        ax.set_yticks(y, [LABEL[a] for a in arms])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of controller decisions (%)")
        ax.set_title(EX[e], loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.suptitle("What the controllers choose (all five splits pooled)", fontweight="bold", color=INK, y=1.08)
    save(fig, "fig06_action_distribution")


def fig_forest(con):
    rows = [c for c in con if c.get("set") == "primary"]
    lab = []
    for c in rows:
        lab.append(f"{c['executor'][1:]}B  {LABEL.get(c['a'], c['a'])} − {LABEL.get(c['b'], c['b'])}")
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, c in zip(y, rows):
        sig = c["p_holm"] < 0.05
        col = S1 if c["diff"] > 0 else S2
        ax.plot([100 * c["ci_lo"], 100 * c["ci_hi"]], [yi, yi], color=col, linewidth=2, solid_capstyle="round")
        ax.scatter([100 * c["diff"]], [yi], s=40, color=col if sig else "white", edgecolor=col, linewidth=1.8,
                   zorder=3)
        ax.text(100 * c["ci_hi"] + 0.6, yi, f"{100 * c['diff']:+.1f}  (Holm p {c['p_holm']:.3f})", va="center",
                fontsize=7, color=INK2)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.axhline(len(rows) - 7 - 0.5, color=GRID, linewidth=0.8)
    ax.set_yticks(y, lab, fontsize=8)
    ax.set_xlabel("Δ five-split macro accuracy (points), paired bootstrap 95% CI")
    ax.set_xlim(-8, 32)
    hgrid(ax)
    ax.text(0.99, 0.995, "filled = significant after Holm\ntop 7: Phase 1 family · bottom 12: Phase 2 family",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2)
    ax.set_title("Predeclared primary contrasts", loc="left")
    save(fig, "fig07_primary_contrasts_forest")


def fig_training_curves(acc):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    cols = {"c06": S1, "c17": S2, "c4": S3}
    for ax, e in zip(axes, ("e8", "e14")):
        for c, col in cols.items():
            d = ROOT / f"results/rl/rl_{e}_{c}_recipe_v2_trainseed01"
            ev = [json.loads(line) for line in (d / "eval.jsonl").read_text().splitlines()]
            pts = sorted({int(x["tag"][4:]) if x["tag"].startswith("iter") else 69: 100 * x["domain_mean_accuracy"]
                          for x in ev if x["tag"].startswith("iter") or x["tag"] == "final"}.items())
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=col, linewidth=2, label=f"{CTRL[c]} controller")
            best = int((d / "adapter_best/iteration.txt").read_text().strip())
            by = dict(pts).get(best)
            if by is not None:
                ax.scatter([best], [by], s=60, color=col, edgecolor="white", linewidth=1.5, zorder=4)
            ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                        color=INK2, va="center")
        ax.set_xlabel("GRPO iteration (16 questions × G = 8 rollouts each)")
        ax.set_title(EX[e], loc="left")
        hgrid(ax, "y")
    axes[0].set_ylabel("Calibration domain-mean accuracy (%)")
    axes[0].legend(loc="lower right")
    fig.suptitle("GRPO training: calibration accuracy (dot = predeclared best checkpoint, used on held-out)",
                 fontweight="bold", color=INK, y=1.02)
    save(fig, "fig08_grpo_training_curves")


# ------------------------------------------------------------------ diagrams
def box(ax, x, y, w, h, text, fc="#f4f8fe", ec=S1, fs=8, bold=False, tc=INK, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.015", facecolor=fc,
                                edgecolor=ec, linewidth=1.2))
    if sub:
        ax.text(x + w / 2, y + h * 0.68, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal")
        ax.text(x + w / 2, y + h * 0.25, sub, ha="center", va="center", fontsize=fs - 1.5, color=INK2)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal")


def arrow(ax, p, q, col=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=col, linewidth=1.1,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def stepwise_core(ax, y0, ctrl_title, ctrl_sub, ctrl_fc, ctrl_ec):
    """The shared stepwise loop, drawn in inches with its bottom at y0 (height 4.5)."""
    top = y0 + 2.9
    box(ax, 0.2, top, 1.6, 1.2, "Question\n(held-out split)", fc="#f9f9f9", ec=AXIS)
    box(ax, 2.3, top - 0.15, 2.3, 1.5, "Frozen executor", fc="#f4f8fe", ec=S1, bold=True,
        sub="Qwen3-8B / 14B-AWQ (vLLM)\ngenerates one step: a paragraph,\n≤512 tokens, stops at a blank line")
    box(ax, 5.1, top - 0.15, 2.4, 1.5, "Step boundary", fc="#f9f9f9", ec=AXIS, bold=True,
        sub="controller view: question\n+ last 1,500 chars of the trace\n+ budget left + eligible actions")
    box(ax, 8.0, top - 0.15, 2.8, 1.5, ctrl_title, fc=ctrl_fc, ec=ctrl_ec, bold=True, fs=9, sub=ctrl_sub)
    yc = top + 0.6
    arrow(ax, (1.8, yc), (2.3, yc))
    arrow(ax, (4.6, yc), (5.1, yc))
    arrow(ax, (7.5, yc), (8.0, yc))
    acts = [("CONTINUE", "next step on this path", "#efefef", AXIS),
            ("BRANCH", "fork a 2nd path here,\nresampled (max 2 paths)", "#e8f1fc", S1),
            ("BACKTRACK", "drop the latest step and\nregenerate (≤1 per path)", "#fdeee6", S2),
            ("ANSWER", "≤256-token wrap-up,\nthen the answer stem", "#e5f7f2", S3)]
    ay = y0 + 1.05
    xs = [0.6, 3.15, 5.7, 8.25]
    ax.text(5.5, y0 + 2.42, "one action per decision", ha="center", fontsize=7.5, color=INK2, style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for x, (n, d, fc, ec) in zip(xs, acts):
        box(ax, x, ay, 2.2, 0.95, n, fc=fc, ec=ec, bold=True, fs=8, sub=d)
        arrow(ax, (9.4, top - 0.15), (x + 1.1, ay + 0.95), col=AXIS)
    arrow(ax, (1.2, ay + 0.95), (3.0, top - 0.15), col=S1, rad=-0.3)
    ax.text(0.25, y0 + 2.45, "CONTINUE / BRANCH /\nBACKTRACK: back to\nthe executor", fontsize=7, color=S1)
    box(ax, 5.2, y0 - 0.1, 5.6, 0.75, "Answer selector", fc="#f9f9f9", ec=AXIS, bold=True, fs=8,
        sub="one path → its answer · two agree → that answer · disagree → executor judges (greedy)")
    arrow(ax, (9.35, ay), (8.6, y0 + 0.65))
    ax.text(0.2, y0 + 0.25, "Budget: 6,144 completion tokens per question,\n4,096 per path, ≤8 decisions per path.\n"
            "Graded by math-verify or the expression checker.", fontsize=7.5, color=INK2, va="center")


def diagram_jev():
    fig, ax = canvas(11, 5.7)
    ax.text(0.2, 5.5, "Jev: adaptive stepwise reasoning with a hosted controller", fontsize=12, fontweight="bold",
            color=INK, va="top")
    ax.text(0.2, 5.15, "No training. Memory variants add retrieved training-only decision records (matched by question "
            "or by reasoning state) to the controller view; random memory is the control.", fontsize=8, color=INK2,
            va="top")
    stepwise_core(ax, 0.25, "Jev controller", "hosted, frozen, pinned jev-1.14.0;\none API call per decision\n"
                  "(next_action over eligible actions)", "#e8f1fc", S1)
    save(fig, "fig09_method_jev_diagram")


def diagram_grpo():
    fig, ax = canvas(11, 9.6)
    ax.text(0.2, 9.4, "Multi-turn GRPO controller: the same stepwise loop with a learned policy", fontsize=12,
            fontweight="bold", color=INK, va="top")
    ax.text(0.2, 9.05, "Evaluation (as Jev, but the controller is a small local model)", fontsize=10,
            fontweight="bold", color=INK, va="top")
    stepwise_core(ax, 4.2, "Qwen3 controller + LoRA", "0.6B / 1.7B / 4B, LoRA r 16; scores each\neligible action as a "
                  "masked single-token\nchoice; greedy at evaluation", "#e5f7f2", S3)
    ax.plot([0.2, 10.8], [3.85, 3.85], color=GRID, linewidth=1)
    ax.text(0.2, 3.7, "Training (one run per executor × controller cell; executor frozen throughout)", fontsize=10,
            fontweight="bold", color=INK, va="top")
    y, h, w = 1.75, 1.45, 1.95
    xs = [0.2, 2.35, 4.5, 6.65, 8.8]
    steps = [("16 questions / iter", "MATH 800 + Game24 300,\nfixed order, one pass", "#f9f9f9", AXIS),
             ("G = 8 rollouts each", "full stepwise episodes;\ncontroller samples, T = 1.0", "#f4f8fe", S1),
             ("Gated reward", "correct: R = 1 − 0.2·C / 2,000\nwrong: R = 0\n(C = executor tokens)", "#fdeee6", S2),
             ("Group-relative advantage", "A = (R − mean) / max(std, 0.1)\nover the 8 rollouts; shared by\n"
              "every decision in the episode", "#fdf5e0", S4),
             ("PPO-clip update", "ε 0.2, KL β 0.02 to the\nprompted init (π_ref),\nlr 1e-5, 2 epochs", "#e5f7f2", S3)]
    for x, (t, d, fc, ec) in zip(xs, steps):
        box(ax, x, y, w, h, t, fc=fc, ec=ec, bold=True, fs=8, sub=d)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    arrow(ax, (xs[4] + w / 2, y), (xs[1] + w / 2, y), col=S3, rad=-0.18)
    ax.text(6.0, 1.05, "next iteration · 69 iterations ≈ one pass over 1,100 training questions", ha="center",
            fontsize=7.5, color=S3)
    box(ax, 0.2, 0.1, 5.6, 0.7, "Checkpoint selection (predeclared)", fc="#f9f9f9", ec=AXIS, bold=True, fs=8,
        sub="every 5 iterations: greedy eval on calibration (150 q); best = max accuracy with ≤2,000 tokens")
    box(ax, 6.3, 0.1, 4.5, 0.7, "adapter_best/ → final held-out evaluation", fc="#e5f7f2", ec=S3, bold=True, fs=8.5)
    arrow(ax, (5.8, 0.45), (6.3, 0.45))
    save(fig, "fig10_method_grpo_diagram")


def main() -> int:
    acc, tok, con, act = load_rows()
    fig_grpo_grid(acc, con)
    fig_grid_per_dataset(acc, con)
    fig_macro_all(acc)
    fig_split_heatmap(acc)
    fig_acc_vs_tokens(acc, tok)
    fig_acc_vs_tokens(acc, tok, prompted=False)
    fig_acc_vs_tokens_by_split(acc, tok, "e8")
    fig_acc_vs_tokens_by_split(acc, tok, "e14")
    fig_tokens_per_split(tok)
    fig_actions(act)
    fig_forest(con)
    fig_training_curves(acc)
    diagram_jev()
    diagram_grpo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
