"""Draw the training and new-bug routing schematic."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


HERE = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(11.8, 5.0))
fig.patch.set_facecolor("white")
ax.set_xlim(0, 12.1)
ax.set_ylim(0, 5.0)
ax.axis("off")


def box(x, y, w, h, title, body, face, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.12",
                                linewidth=1.15, edgecolor=edge, facecolor=face))
    ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top",
            fontsize=11.2, weight="bold", color="#17252b")
    ax.text(x + w / 2, y + h / 2 - 0.15, body, ha="center", va="center",
            fontsize=9.2, linespacing=1.35, color="#17252b")


def arrow(x1, y1, x2, y2, dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=13, linewidth=1.3, color="#46545b",
                                linestyle="--" if dashed else "-"))


ax.text(0.28, 4.73, "TRAINING", fontsize=12.2, weight="bold", color="#006f78")
top = [
    (0.30, "1  Repair systems", "3 scaffolds × 3 models", "#e8f4f7", "#5699aa"),
    (3.15, "2  Budget replay", "L1, L2, L3\nany passing candidate\nfull prefix cost", "#e9f6e7", "#6ba06b"),
    (6.00, "3  Bug features", "issue + base-commit code\n16 scalars + 64 semantic", "#e8f4f7", "#5699aa"),
    (8.85, "4  Fit predictors", "ordered MIRT + MLP\nExtraTrees cost model", "#f0ecf8", "#8b79ac"),
]
for x, title, body, face, edge in top:
    box(x, 2.86, 2.65, 1.48, title, body, face, edge)
for x in (2.95, 5.80, 8.65):
    arrow(x + 0.02, 3.60, x + 0.20, 3.60)

ax.text(0.28, 2.43, "INFERENCE ON A NEW BUG", fontsize=12.2,
        weight="bold", color="#006f78")
bottom = [
    (0.30, "New bug", "issue + source at\nbase commit", "#f4f7f8", "#80909a"),
    (2.68, "Features", "same 80 inputs\nfeature charge", "#e8f4f7", "#5699aa"),
    (5.06, "Forecasts", "27 success probabilities\n27 execution costs", "#f0ecf8", "#8b79ac"),
    (7.44, "Routing rule", "max(p − λc)\ndecline if below cutoff", "#fff1e5", "#c98d55"),
    (9.82, "Decision", "run one configuration\nor decline", "#e9f6e7", "#6ba06b"),
]
for x, title, body, face, edge in bottom:
    box(x, 0.59, 2.14, 1.35, title, body, face, edge)
for x in (2.44, 4.82, 7.20, 9.58):
    arrow(x + 0.02, 1.26, x + 0.20, 1.26)
ax.text(11.94, 0.24, "Verify candidates after an attempt", ha="right",
        fontsize=8.4, color="#46545b")

fig.savefig(HERE / "fig1-architecture.pdf", bbox_inches="tight", pad_inches=0.12,
            metadata={"Title": "", "Author": "", "Creator": "", "Producer": ""})
fig.savefig(HERE / "fig1-architecture.png", dpi=220, bbox_inches="tight", pad_inches=0.12)
plt.close(fig)
