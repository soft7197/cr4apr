"""Plot every saved curve with a broken linear overview and linked enlargement."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
D = json.loads((P / "evidence/paper_numbers.json").read_text())
REL = json.loads((P / "evidence/related_baselines.json").read_text())
R = D["reference"]
cur = sorted(D["router_curve"], key=lambda r: r["pflops"])
cs = np.array([r["pflops"] for r in D["matrix"]])
ys = np.array([r["est_repairs"] for r in D["matrix"]])

def single(b):
    return max([0.] + list(ys[cs <= b]))

def blend(b):
    best = max(np.minimum(1, b / cs) * ys)
    for i in range(len(cs)):
        for j in range(i):
            if cs[i] == cs[j]:
                continue
            w = (b - cs[j]) / (cs[i] - cs[j])
            if 0 <= w <= 1:
                best = max(best, w * ys[i] + (1 - w) * ys[j])
    return best

def nondominated(rows):
    out = []
    for r in sorted(rows, key=lambda r: (r["pflops"], -r["repairs"])):
        if not out or r["repairs"] > out[-1]["repairs"]:
            out.append(r)
    return out

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 350,
})
blue, orange = "#17618a", "#aa5533"
x = np.array([r["pflops"] for r in cur])
y = np.array([r["repairs"] for r in cur])
fig = plt.figure(figsize=(7.15, 3.9))
layout = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=.30)
overview = layout[0].subgridspec(1, 2, width_ratios=[1, .23], wspace=.10)
full = fig.add_subplot(overview[0])
tail = fig.add_subplot(overview[1], sharey=full)
zoom = fig.add_subplot(layout[1])
grid = np.unique(np.r_[np.geomspace(.001, 180, 650),
                       np.linspace(2.95, 6.1, 350), cs])
base = np.array([blend(v) for v in grid])
styles = [
    ("triage", "v", "#60804c", (0, (4, 2, 1, 2)), "Triage adaptation"),
    ("routellm", "s", "#333", (0, (6, 2)), "RouteLLM adaptation"),
    ("irtrouter", "D", "#79528b", ":", "IRT-Router adaptation"),
    ("frugalgpt", "h", "#ad6380", (0, (3, 2)), "FrugalGPT cascade"),
]
visible_ranges = {full: (0, 8.2), tail: (8.5, 175), zoom: (2.95, 5.99)}
for ax in (full, tail, zoom):
    low, high_cost = visible_ranges[ax]
    ax.plot(grid, [single(v) for v in grid], color="#999", ls="-.",
            lw=.8, drawstyle="steps-post", label="Best single fixed configuration")
    ax.plot(grid, base, color=orange, ls="--", lw=1.2, label="Best fixed mixture")
    ax.plot(x, y, color=blue, lw=1.7,
            label="Our router envelope")
    visible = (x >= low) & (x <= high_cost)
    ax.plot(x[visible], y[visible], color=blue, ls="none", marker="o", ms=2.7)
    high = y >= 200
    ax.fill_between(x[high], [blend(v) for v in x[high]], y[high],
                    color=blue, alpha=.13)
    if low <= R["pflops"] <= high_cost:
        ax.plot(R["pflops"], R["repairs"], "*", ms=9, color="black", zorder=6,
                label="Fixed reference (263)")
    for key, mk, col, ls, lab in styles:
        raw = REL["methods"][key]
        shown = [r for r in raw if low <= r["pflops"] <= high_cost]
        ax.plot([r["pflops"] for r in shown], [r["repairs"] for r in shown],
                ls="none", marker=mk, ms=2.8, mfc="none", mec=col, mew=.5,
                alpha=.45, zorder=3)
        front = nondominated(raw)
        ax.plot([r["pflops"] for r in front], [r["repairs"] for r in front],
                ls=ls, color=col, lw=1.05, zorder=4, label=lab)
        shown_front = [r for r in front if low <= r["pflops"] <= high_cost]
        ax.plot([r["pflops"] for r in shown_front], [r["repairs"] for r in shown_front],
                ls="none", marker=mk, ms=3.8, mfc="white", mec=col, mew=.7, zorder=4)
    if low <= D["oracle"]["pflops"] <= high_cost:
        ax.plot(D["oracle"]["pflops"], D["oracle"]["repairs"], "P", ms=6,
                mfc="white", mec="#333", label="Oracle (355)", zorder=5)
    if ax is zoom:
        for idx, mk in [(1, "s"), (3, "D"), (4, "^")]:
            row = D["policies"][idx]
            ax.plot(row["pflops"], row["repairs"], mk, ms=5, mfc="white", mec=blue,
                    mew=1.2, zorder=8)
    ax.set_xlabel("Mean cost (PFLOPs per bug)")
    ax.set_ylabel("Number of repaired bugs")
    ax.grid(color="#e3e3e3", lw=.5)

full.set(xlim=(0, 8.2), ylim=(-5, 373))
full.set_xticks([0, 2, 4, 6, 8])
tail.set(xlim=(8.5, 175))
tail.set_xticks([50, 150])
tail.tick_params(axis="y", which="both", left=False, labelleft=False)
tail.set_ylabel("")
tail.spines["left"].set_visible(False)
tail.set_xlabel("")
full.set_xlabel("")
# Both cost segments are linear. A visible break separates the expensive
# cascade region. All saved settings fall outside the omitted 8.2--8.5 gap.
saved_costs = list(x) + list(cs) + [D["oracle"]["pflops"]]
saved_costs += [r["pflops"] for rows in REL["methods"].values() for r in rows]
assert not any(8.2 < v < 8.5 for v in saved_costs)
zoom.set(xlim=(2.95, 5.99), ylim=(170, 282),
         title="(b) Enlarged reference region")

# A rectangle and a cross-panel connector identify exactly which data region
# is enlarged. The overview has a broken linear axis and the zoom is linear.
full.add_patch(Rectangle((2.95, 170), 3.04, 112, facecolor=blue, alpha=.07,
                         edgecolor="none", zorder=0))
full.add_patch(Rectangle((2.95, 170), 3.04, 112, fill=False, ls="--",
                         ec=blue, lw=.8, zorder=7))
for y_full, y_zoom in [(282, 1)]:
    connector = ConnectionPatch(
        xyA=(5.99, y_full), coordsA="data", axesA=full,
        xyB=(0, y_zoom), coordsB="axes fraction", axesB=zoom,
        color=blue, lw=.65, ls="--", alpha=.45, zorder=2)
    fig.add_artist(connector)
full.annotate("Enlarged in (b)", (4.2, 282), xytext=(.45, 306),
              fontsize=6.7, arrowprops={"arrowstyle": "-", "lw": .6,
                                       "color": blue},
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
zoom.annotate("A: 264 at 5.010\n13.04% below reference", (5.009963, 264),
              xytext=(4.0, 274), fontsize=6.8, ha="center",
              arrowprops={"arrowstyle": "-", "lw": .6, "color": "#555"},
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
zoom.annotate("B: 266", (5.68015, 266), xytext=(5.60, 277), fontsize=6.8,
              ha="center", arrowprops={"arrowstyle": "-", "lw": .6,
                                        "color": "#555"})
zoom.annotate("Validation policy: 263", (D["policies"][1]["pflops"], 263),
              xytext=(3.2, 257), fontsize=6.5,
              arrowprops={"arrowstyle": "-", "lw": .6, "color": "#555"},
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
zoom.annotate("Reference: 263", (R["pflops"], R["repairs"]),
              xytext=(5.05, 219), fontsize=6.5,
              arrowprops={"arrowstyle": "-", "lw": .6, "color": "#555"},
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
zoom.annotate("", (5.009963, 264), (5.009963, 244.62267),
              arrowprops={"arrowstyle": "<->", "lw": .7, "color": "#444"})
zoom.text(3.12, 240, "+19.4 repairs over mixture", fontsize=6.7)

handles = [
    Line2D([], [], color="#999", ls="-.", lw=.8),
    Line2D([], [], color=orange, ls="--", lw=1.2),
    Line2D([], [], color=blue, lw=1.7, marker="o", ms=2.7),
    Line2D([], [], color="black", marker="*", ls="none", ms=9),
] + [Line2D([], [], color=col, ls=ls, lw=1.05, marker=mk, ms=3.8,
            mfc="white", mec=col, mew=.7) for key, mk, col, ls, lab in styles] + [
    Line2D([], [], color="#333", marker="P", ls="none", ms=6, mfc="white")]
labels = ["Best single fixed configuration", "Best fixed mixture",
          "Our router envelope", "Fixed reference (263)"] + [
          lab for key, mk, col, ls, lab in styles] + ["Oracle (355)"]
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(.5, -.005), handlelength=2, columnspacing=1.2,
           labelspacing=.5)
fig.subplots_adjust(left=.075, right=.99, top=.90, bottom=.29)
pos, tailpos = full.get_position(), tail.get_position()
break_x = (pos.x1+tailpos.x0)/2
# One clear double slash on each boundary marks the scale discontinuity.
for height in [pos.y0, pos.y1]:
    for offset in [-.0048, .0048]:
        fig.add_artist(Line2D([break_x+offset-.0035, break_x+offset+.0035],
                              [height-.008, height+.008],
                              transform=fig.transFigure, color="#222",
                              lw=1.15, zorder=12))
fig.text(break_x, .237, "Axis break", ha="center", va="top", fontsize=6.6,
         bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
fig.text((tailpos.x0+tailpos.x1)/2, .865, "Higher costs", ha="center", fontsize=6.2,
         bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
fig.text((pos.x0+tailpos.x1)/2, .926, "(a) Complete cost range", ha="center", fontsize=9)
fig.text((pos.x0+tailpos.x1)/2, .192, "Mean cost (PFLOPs per bug)", ha="center", fontsize=8)
zoom.set_xlabel("")
zoompos = zoom.get_position()
fig.text((zoompos.x0+zoompos.x1)/2, .192, "Mean cost (PFLOPs per bug)", ha="center", fontsize=8)
for ext in ["pdf", "png"]:
    fig.savefig(P / f"fig3-operating-curve.{ext}", bbox_inches="tight",
                pad_inches=.04)
plt.close(fig)
print("Figure 3 generated from unchanged saved settings; Figures 4 and 5 preserved.")
