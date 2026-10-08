"""Generate the result figures from the frozen evidence JSON.

COLOUR POLICY: colour is used, but never as the ONLY cue, and no caption or label names a
colour. Every series also differs by line style and marker shape, and every bar also differs by
hatch pattern, so the figures survive a black-and-white printer and a colour-blind reader.

Every number is read from reports/v2/seed3_router_20260924/evidence/, so the figures and the
text cannot disagree.

Run: .venv/bin/python SAC2027_final/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EV = HERE / "evidence"
P = json.loads((EV / "paper_numbers.json").read_text())
REL = json.loads((EV / "related_baselines.json").read_text())
N = P["n_bugs"]
REFR = P["reference"]["repairs"]
REFC = P["reference"]["pflops"]

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "legend.fontsize": 7.4, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "grid.color": "#bbbbbb",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "hatch.linewidth": 0.6,
})
# Scientific palette: two desaturated hues plus neutrals, legible in greyscale and to
# colour-blind readers. Colour is never the only cue -- line style, marker shape and hatch
# pattern also separate every series. All data labels are black.
K = "#1f4b73"      # router / observed          (muted blue)
MID = "#8c4a3f"    # frontier / shuffled best   (muted brick)
LIGHT = "#8a8a8a"  # best single configuration  (neutral grey)
FILL = "#c8d4e0"   # bar fill, unemphasised
FILL_HI = "#1f4b73"
GAIN = "#cfd8cd"   # repairs gained fill
GAIN_E = "#4a6b4e"
LOSS = "#e4d2cf"   # repairs lost fill
LOSS_E = "#8c4a3f"
TXT = "#000000"    # every data label
MARK = "#000000"

_EST = np.array([m["est_repairs"] for m in P["matrix"]])
_CST = np.array([m["pflops"] for m in P["matrix"]])
_PAIRS = [(i, j) for i in range(27) for j in range(27) if _CST[j] > _CST[i]]


def _single(B):
    aff = [_EST[j] for j in range(27) if _CST[j] <= B]
    return float(max(aff)) if aff else 0.0


def _blend(B):
    best = _single(B)
    best = max(best, max(min(1.0, B / _CST[j]) * _EST[j] for j in range(27)))
    for i, j in _PAIRS:
        if _CST[i] <= B <= _CST[j]:
            w = (B - _CST[j]) / (_CST[i] - _CST[j])
            if 0 <= w <= 1:
                best = max(best, w * _EST[i] + (1 - w) * _EST[j])
    return float(best)


def _best_within(key):
    rows = [r for r in REL["methods"][key] if r["pflops"] <= REFC + 1e-9]
    return max(rows, key=lambda r: (r["repairs"], -r["pflops"])) if rows else None


# =============================================================== figure 4: margin by budget
def fig_margin_by_budget():
    cur = sorted([c for c in P["router_curve"] if c["repairs"] >= 200],
                 key=lambda c: c["cut_pct"])
    marg = [c["margin"] for c in cur]
    pos = np.arange(len(cur))
    best = int(np.argmax(marg))

    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    top = max(marg)
    for i, m in enumerate(marg):
        ax.bar(i, m, width=0.62, facecolor=FILL if i != best else FILL_HI,
               edgecolor=K, lw=0.7, hatch="" if i != best else "///", zorder=3)
    ax.axhline(0, color="#333333", lw=0.9)
    # Repair counts sit on one reserved band above every bar, all at the same height and in
    # black, so no label can collide with a bar. The "best" callout is stacked directly above
    # the tallest bar horizontally, avoiding clipping at the top edge.
    for i, c in enumerate(cur):
        ax.text(i, top * 1.07, f"{c['repairs']}", ha="center", va="bottom",
                fontsize=5.4, color=TXT, rotation=90,
                fontweight="bold" if i == best else "normal")
    ax.text(best, top * 1.40, f"Largest margin: +{marg[best]:.1f}", ha="left", va="bottom",
            fontsize=7.0, fontweight="bold", color=TXT)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{c['cut_pct']:.0f}" for c in cur], fontsize=6.8)
    ax.set_ylim(0, top * 1.80)
    ax.set_xlabel("Cost reduction relative to reference (%)")
    ax.set_ylabel("Additional repairs\nover feature-free frontier")
    fig.savefig(HERE / "fig4-margin-by-budget.png")
    fig.savefig(HERE / "fig4-margin-by-budget.pdf")
    plt.close(fig)


# =============================================================== figure 5: permutation test
def fig_permutation():
    """Use the current two-row presentation of the unchanged permutation data."""
    from make_fig5 import make_figure
    make_figure()



if __name__ == "__main__":
    fig_margin_by_budget()
    fig_permutation()

