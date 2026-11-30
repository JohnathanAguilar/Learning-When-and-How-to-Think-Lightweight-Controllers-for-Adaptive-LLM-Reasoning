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


def fig_ablation(acc, tok, con):
    """Jev action ablations: Δ accuracy (pp) and Δ executor tokens (%) vs full Jev, per split and macro."""
    arms = [("jev_no_branch", "Jev without BRANCH", S1), ("jev_no_backtrack", "Jev without BACKTRACK", S2)]
    rows = SPLITS + ["macro"]
    names = [SHORT[s] for s in SPLITS] + ["5-split macro"]
    cidx = {(r["executor"], r["a"]): r for r in con if r["b"] == "jev"}
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.45                                            # macro row set apart below the splits
    hgt, off = 0.34, 0.19
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharey=True, gridspec_kw={"hspace": 0.38, "wspace": 0.08})
    for r_i, e in enumerate(("e8", "e14")):
        ax_a, ax_t = axes[r_i]
        for k, (a, lab, col) in enumerate(arms):
            yy = y + (off if k == 0 else -off)
            c = cidx[(e, a)]
            da = [100 * float(c[f"diff_{s}"]) for s in SPLITS] + [100 * float(c["diff"])]
            ax_a.barh(yy, da, height=hgt, color=col, edgecolor="white", linewidth=1, label=lab, zorder=2)
            lo, hi = 100 * float(c["ci_lo"]), 100 * float(c["ci_hi"])
            ax_a.plot([lo, hi], [yy[-1]] * 2, color=INK, linewidth=1.2, zorder=3)
            for cap in (lo, hi):
                ax_a.plot([cap] * 2, [yy[-1] - 0.09, yy[-1] + 0.09], color=INK, linewidth=1.2, zorder=3)
            for i, s in enumerate(SPLITS):
                if float(c[f"mcnemar_{s}"]) < 0.05:
                    xv = da[i]
                    ax_a.text(xv + (-0.4 if xv < 0 else 0.4), yy[i], "†", ha="right" if xv < 0 else "left",
                              va="center", fontsize=9, color=INK)
            p = float(c["p_perm"])
            ax_a.text(13, yy[-1], f"{da[-1]:+.1f}  (p {'< 0.001' if p < 0.001 else f'= {p:.3f}' if p < 0.01 else f'= {p:.2f}'})", va="center",
                      fontsize=7.5, color=INK, ha="right")
            base = tok[(e, "jev")]
            dt = [100 * (float(tok[(e, a)][f"tok_{s}"]) / float(base[f"tok_{s}"]) - 1) for s in SPLITS]
            dt.append(100 * (float(tok[(e, a)]["tok_macro"]) / float(base["tok_macro"]) - 1))
            ax_t.barh(yy, dt, height=hgt, color=col, edgecolor="white", linewidth=1, zorder=2)
            ax_t.text(5 if dt[-1] < 0 else dt[-1] + 1.5, yy[-1], f"{dt[-1]:+.0f}%", va="center", fontsize=7.5,
                      color=INK)
        for ax in (ax_a, ax_t):
            ax.axvline(0, color=INK2, linewidth=0.9, zorder=4)
            ax.axhline((y[-2] + y[-1]) / 2, color=GRID, linewidth=0.8)
            hgrid(ax, "x")
            ax.tick_params(axis="y", length=0)
        ax_a.set_xlim(-17, 13)
        ax_t.set_xlim(-45, 22)
        ax_a.set_title(f"{EX[e]}: accuracy change vs full Jev", loc="left")
        ax_t.set_title(f"{EX[e]}: executor tokens per question vs full Jev", loc="left")
        ax_a.set_xlabel("Δ accuracy (percentage points)")
        ax_t.set_xlabel("Δ completion tokens (%)")
    axes[0, 0].set_yticks(y, names)
    axes[1, 0].set_yticks(y, names)
    for lab in axes[0, 0].get_yticklabels() + axes[1, 0].get_yticklabels():
        if lab.get_text() == "5-split macro":
            lab.set_fontweight("bold")
            lab.set_color(INK)
    axes[0, 0].legend(ncol=2, loc="upper left", bbox_to_anchor=(0, 1.3))
    fig.suptitle("Action ablations: removing BRANCH or BACKTRACK from Jev", fontweight="bold", color=INK, y=1.02)
    fig.text(0.5, -0.03, "Eval seed 0; each ablation is compared with full Jev on the same questions. Macro row: paired "
             "bootstrap 95% CI and sign-flip permutation p (exploratory, no Holm correction).\n"
             "† = exact McNemar p < 0.05 on that split.", ha="center", fontsize=7.5, color=INK2, linespacing=1.5)
    save(fig, "fig12b_action_ablation_detail")


def fig_dot_rows(tok, con, groups, panels, title, name, note):
    """Horizontal dot plot, one row per variant: dot = five-split macro Δ accuracy (a − b) with a paired-bootstrap 95%
    CI; filled orange = significant (Holm p for predeclared contrasts, else permutation p, < 0.05). Each panel lists
    Δ, p and the executor-token change (a vs b) in columns on its right.
    groups: [(header, [(executor, row_key, row_label), ...]), ...]; panels: [(subtitle, f(row_key) -> (a, b)), ...]."""
    cidx = {(r["executor"], r["a"], r["b"]): r for r in con if r["set"] != "primary_no_flagged"}
    rows, heads, y = [], [], 0.0
    for head, items in groups:
        heads.append((y, head))
        y -= 0.8
        for e, key, lab in items:
            rows.append((y, e, key, lab))
            y -= 1.0
        y -= 0.3
    ybot = rows[-1][0] - 0.4
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels) + 1.3, 0.5 * (len(rows) + len(groups)) + 1.9),
                             sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=1.45 / (4.9 * len(panels) + 1.3), right=0.985 - 1.45 / (4.9 * len(panels) + 1.3),
                        wspace=0.62, top=1 - 0.62 / (0.5 * (len(rows) + len(groups)) + 1.9),
                        bottom=1.05 / (0.5 * (len(rows) + len(groups)) + 1.9))
    for ax, (sub, pair) in zip(axes, panels):
        tr = ax.get_yaxis_transform()
        lo_all, hi_all = 0.0, 0.0
        for yy, e, key, lab in rows:
            a, b = pair(key)
            c = cidx[(e, a, b)]
            d, lo, hi = 100 * float(c["diff"]), 100 * float(c["ci_lo"]), 100 * float(c["ci_hi"])
            holm = c.get("p_holm", "") != ""
            p = float(c["p_holm"] if holm else c["p_perm"])
            lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
            sig = p < 0.05
            col = S2 if sig else INK2
            ax.plot([lo, hi], [yy, yy], color=col, linewidth=2.2, solid_capstyle="round", zorder=2)
            ax.scatter([d], [yy], s=80, color=col if sig else "white", edgecolor=col, linewidth=2, zorder=3)
            ptxt = "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
            dt = 100 * (float(tok[(e, a)]["tok_macro"]) / float(tok[(e, b)]["tok_macro"]) - 1)
            ax.text(1.17, yy, f"{d:+.1f}", transform=tr, ha="right", va="center", fontsize=10, fontweight="bold",
                    color=INK)
            ax.text(1.36, yy, ptxt, transform=tr, ha="right", va="center", fontsize=8.5, color=INK2)
            ax.text(1.58, yy, f"{dt:+.0f}%", transform=tr, ha="right", va="center", fontsize=8.5, color=INK2)
        top = heads[0][0]
        for xx, h in ((1.17, "Δ acc."), (1.36, "p"), (1.58, "tokens")):
            ax.text(xx, top, h, transform=tr, ha="right", va="center", fontsize=8, color=INK2, fontweight="bold")
        ax.axvline(0, color=INK2, linewidth=1, zorder=1)
        span = hi_all - lo_all
        ax.set_xlim(min(-1.0, lo_all - 0.08 * span), max(1.0, hi_all + 0.08 * span))
        ax.set_ylim(ybot - 0.2, heads[0][0] + 0.6)
        hgrid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Change in accuracy (points)")
        ax.set_title(sub, loc="left", fontsize=10)
    for yy, head in heads:
        axes[0].text(-0.02, yy, head, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=9.5,
                     fontweight="bold", color=INK)
    axes[0].set_yticks([r[0] for r in rows], [r[3] for r in rows], fontsize=9.5, color=INK)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, 0.02, note, fontsize=7.5, color=INK2, va="bottom", linespacing=1.5)
    save(fig, name)


# ------------------------------------------------------------------ diagrams
# Drawn on an inch-based canvas (1 data unit = 1 inch), top-down, orthogonal connectors.
# Colour carries one meaning only: blue = frozen executor, green = controller; everything else is neutral.
FILL = {"exec": ("#eef5fd", S1), "ctrl": ("#e6f7f2", S3), "neutral": ("#f6f6f6", AXIS), "out": ("#ffffff", INK)}
LANE = INK2


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def node(ax, cx, cy, w, h, title, sub=None, kind="neutral", fs=10):
    """Rounded box with a bold title and an optional grey sub-text block, vertically centred as one unit."""
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fc, edgecolor=ec, linewidth=1.4 if kind != "neutral" else 1.0))
    sfs = fs - 2
    th = fs * 1.25 / 72
    sh = (sub.count("\n") + 1) * sfs * 1.4 / 72 if sub else 0
    gap = 0.07 if sub else 0
    top = cy + (th + gap + sh) / 2
    ax.text(cx, top - th / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
    if sub:
        ax.text(cx, top - th - gap, sub, ha="center", va="top", fontsize=sfs, color=INK2, linespacing=1.4)


def wire(ax, pts, col=LANE, head=True, lw=1.2):
    """Orthogonal polyline through pts; arrowhead on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=col, linewidth=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=1)
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25",
                    color=col, lw=lw, shrinkA=0, shrinkB=0), zorder=2)


def heading(ax, w, h, title, sub):
    ax.text(0.35, h - 0.3, title, fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(0.35, h - 0.68, sub, fontsize=8.5, color=INK2, va="top", linespacing=1.4)


def inference_flow(ax, cx, ctrl_title, ctrl_sub, lane_x=0.55):
    """Top-down stepwise inference loop. Returns nothing; draws between y = 0.55 and y = 9.5."""
    W = 5.6
    node(ax, cx, 9.05, W, 0.6, "Question")
    node(ax, cx, 7.95, W, 0.95, "Frozen executor", "Qwen3-8B / 14B-AWQ (vLLM)\nwrites one reasoning step: a paragraph, ≤ 512 tokens",
         kind="exec")
    node(ax, cx, 6.7, W, 0.95, "Step boundary", "controller sees the question, the last 1,500 characters of the trace,\n"
         "the token budget left and the eligible actions")
    node(ax, cx, 5.45, W, 0.95, ctrl_title, ctrl_sub, kind="ctrl")
    for y0, y1 in ((8.75, 8.425), (7.475, 7.175), (6.225, 5.925)):
        wire(ax, [(cx, y0), (cx, y1)])

    aw, gap = 1.3, 0.1
    xs = [cx - 1.5 * (aw + gap) + i * (aw + gap) for i in range(4)]
    acts = [("CONTINUE", "next step on\nthis path"), ("BRANCH", "fork a second path\n(max 2 paths)"),
            ("BACKTRACK", "drop the last step\nand regenerate"), ("ANSWER", "≤ 256-token wrap-up,\nthen the answer")]
    bus, ay, ah = 4.62, 3.8, 1.0
    wire(ax, [(cx, 4.975), (cx, bus)], head=False)
    wire(ax, [(xs[0], bus), (xs[-1], bus)], head=False)
    ax.text(cx + 0.08, (4.975 + bus) / 2, "one action per decision", fontsize=7.5, color=INK2, style="italic",
            va="center")
    for x, (t, s) in zip(xs, acts):
        wire(ax, [(x, bus), (x, ay + ah / 2)])
        node(ax, x, ay, aw, ah, t, s, kind="out" if t == "ANSWER" else "neutral", fs=9)

    # loop back: the three non-terminal actions return to the executor along the left lane
    ret = 2.95
    for x in xs[:3]:
        wire(ax, [(x, ay - ah / 2), (x, ret)], head=False)
    wire(ax, [(xs[2], ret), (lane_x, ret), (lane_x, 7.95), (cx - W / 2, 7.95)])
    ax.text(lane_x - 0.12, 5.45, "next step  ·  same path, new path or regenerated step", rotation=90, ha="center",
            va="center", fontsize=7.5, color=INK2, style="italic")

    node(ax, cx, 1.95, W, 0.85, "Answer selector", "one path → its answer  ·  two paths agree → that answer\n"
         "two paths disagree → the executor judges (greedy)")
    wire(ax, [(xs[3], ay - ah / 2), (xs[3], 1.95 + 0.425)])
    node(ax, cx, 0.85, W, 0.55, "Final answer → graded (math-verify / expression checker)", kind="out", fs=9)
    wire(ax, [(cx, 1.525), (cx, 1.125)])
    ax.text(cx, 0.3, "Budget: 6,144 executor completion tokens per question, 4,096 per path, ≤ 8 decisions per path.",
            ha="center", fontsize=7.5, color=INK2)


def diagram_inference():
    fig, ax = canvas(8, 10.6)
    heading(ax, 8, 10.6, "Stepwise inference with a controller",
            "The executor writes the reasoning; after every step a controller decides what happens next.")
    inference_flow(ax, 4.45, "Controller", "Jev (hosted, frozen, no training)  or  Qwen3 0.6B / 1.7B / 4B + LoRA (GRPO)\n"
                   "picks one of the eligible actions")
    save(fig, "fig11_method_inference_diagram")


def diagram_jev():
    fig, ax = canvas(8, 10.6)
    heading(ax, 8, 10.6, "Jev: stepwise reasoning with a hosted controller",
            "No training. Memory variants add retrieved training-only decision records to the controller's view.")
    inference_flow(ax, 4.45, "Jev controller", "hosted and frozen (jev-1.14.0), one API call per decision\n"
                   "next_action over the eligible actions")
    save(fig, "fig09_method_jev_diagram")


def diagram_grpo():
    fig, ax = canvas(8, 10.6)
    heading(ax, 8, 10.6, "Multi-turn GRPO training of the controller",
            "One run per executor × controller cell. The executor stays frozen; only the controller's LoRA is updated.")
    cx, W, lane = 3.95, 5.6, 7.45
    steps = [
        (9.0, "Sample 16 training questions", "MATH 800 + Game24 300, fixed order, one pass (69 iterations)", "neutral"),
        (7.75, "Roll out G = 8 episodes per question",
         "full stepwise inference loop (fig11) with the frozen executor;\nthe controller samples its actions at T = 1.0",
         "exec"),
        (6.5, "Gated reward", "correct: R = 1 − 0.2 · C / 2,000     wrong: R = 0\n(C = executor completion tokens)",
         "neutral"),
        (5.25, "Group-relative advantage", "A = (R − mean) / max(std, 0.1) over the 8 rollouts,\n"
         "shared by every decision in the episode", "neutral"),
        (4.0, "PPO-clip update of the controller (LoRA r 16)",
         "ε = 0.2,  KL β = 0.02 to the prompted init,  lr 1e-5,  2 epochs", "ctrl"),
    ]
    h = 0.95
    for y, t, s, k in steps:
        node(ax, cx, y, W, h if y != 9.0 else 0.75, t, s, kind=k)
    for (y0, *_), (y1, *_) in zip(steps[:-1], steps[1:]):
        top_h = 0.75 if y0 == 9.0 else h
        wire(ax, [(cx, y0 - top_h / 2), (cx, y1 + h / 2)])
    wire(ax, [(cx + W / 2, 4.0), (lane, 4.0), (lane, 9.0), (cx + W / 2, 9.0)])
    ax.text(lane + 0.14, 6.5, "next iteration", rotation=-90, ha="center", va="center", fontsize=7.5, color=INK2,
            style="italic")

    wire(ax, [(cx, 4.0 - h / 2), (cx, 2.7)], col=INK2)
    ax.text(cx + 0.08, 3.1, "every 5 iterations", fontsize=7.5, color=INK2, style="italic", va="center")
    node(ax, cx, 2.25, W, 0.9, "Checkpoint selection (predeclared)",
         "greedy evaluation on calibration (150 questions);\nbest = highest accuracy with ≤ 2,000 tokens per question")
    wire(ax, [(cx, 1.8), (cx, 1.375)])
    node(ax, cx, 1.05, W, 0.65, "adapter_best → held-out evaluation (fig11, greedy)", kind="ctrl", fs=9.5)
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
    fig_ablation(acc, tok, con)
    jev = lambda k: (k, "jev")                                   # noqa: E731
    fig_dot_rows(tok, con, [
        ("8B executor", [("e8", "jev_no_branch", "No BRANCH"), ("e8", "jev_no_backtrack", "No BACKTRACK")]),
        ("14B executor", [("e14", "jev_no_branch", "No BRANCH"), ("e14", "jev_no_backtrack", "No BACKTRACK")])],
        [("vs full Jev", jev)], "Removing BRANCH or BACKTRACK from Jev", "fig12_action_ablation",
        "Five-split macro accuracy, eval seed 0. Line = paired bootstrap 95% CI; filled = permutation p < 0.05\n"
        "(exploratory). tokens = executor completion tokens per question vs full Jev.")
    fig_dot_rows(tok, con, [
        ("8B executor", [("e8", "jev_qmem", "Question memory"), ("e8", "jev_smem", "State memory"),
                         ("e8", "jev_rmem", "Random memory")])],
        [("vs full Jev (no memory)", jev)], "Adding memory to Jev", "fig13_memory_ablation",
        "Five-split macro accuracy, eval seed 0. Line = paired bootstrap 95% CI; filled = p < 0.05. Random memory is\n"
        "the control. State memory vs Jev was predeclared (Holm p shown); the others are exploratory (permutation p).")
    sizes = [(c, f"{v} controller") for c, v in CTRL.items()]
    fig_dot_rows(tok, con, [(EX[e], [(e, c, lab) for c, lab in sizes]) for e in ("e8", "e14")],
                 [("GRPO vs prompted Qwen (same size)", lambda c: (f"grpo_{c}", f"b4_{c}")),
                  ("GRPO vs Jev", lambda c: (f"grpo_{c}", "jev"))],
                 "Multi-turn GRPO controllers", "fig14_grpo_results",
                 "Five-split macro accuracy, eval seed 0. Line = paired bootstrap 95% CI; filled = Holm-corrected p < 0.05 "
                 "(12 predeclared contrasts).\ntokens = executor completion tokens per question, GRPO vs the comparison arm.")
    diagram_jev()
    diagram_grpo()
    diagram_inference()
    return 0


if __name__ == "__main__":
    sys.exit(main())
