"""Render the saved permutation statistics with two labeled feature groups."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent

def make_figure():
    data = json.loads((P / "evidence/paper_numbers.json").read_text())["null"]["margin"]
    values = sorted(data["null"])
    assert len(values) == 19 and max(values) == data["null_max"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "savefig.bbox": None})
    fig, ax = plt.subplots(figsize=(3.7, 2.0), dpi=200)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.94, bottom=0.32)
    ax.set_xlim(0, 22)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([1, 0], ["Original\nfeatures", "Shuffled\nfeatures\n(19 runs)"])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Maximum repair margin over the\nfeature-free frontier (additional repairs)", labelpad=4)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#666666")
    ax.grid(False)
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.6, zorder=0)
    fig.canvas.draw()

    # Preserve every horizontal value; offsets within one row prevent overlap.
    diameter = 6.5 * fig.dpi / 72
    occupied, yvalues = [], []
    for value in values:
        for offset in [0, 0.14, -0.14, 0.28, -0.28, 0.42, -0.42]:
            pos = ax.transData.transform((value, offset))
            if all(np.linalg.norm(pos - old) >= diameter for old in occupied):
                occupied.append(pos)
                yvalues.append(offset)
                break
        else:
            raise RuntimeError("Permutation markers overlap")
    ax.scatter(values, yvalues, s=23, facecolors="#e3e3e3", edgecolors="#585858",
               linewidths=0.75, zorder=3)
    ax.scatter([data["observed"]], [1], s=62, marker="D", color="#235986", zorder=4)
    ax.annotate(f"Observed: {data['observed']:.2f}", (data["observed"], 1),
                xytext=(-4, 10), textcoords="offset points", ha="right", va="bottom",
                color="#235986", fontsize=8, fontweight="bold")
    ax.annotate(f"Largest shuffled: {data['null_max']:.2f}", (data["null_max"], 0),
                xytext=(6, 13), textcoords="offset points", ha="left", va="bottom",
                fontsize=7.2, arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65})
    ax.text(0.98, 0.03, r"$p=0.050$", transform=ax.transAxes, ha="right", fontsize=8)
    for extension in ["png", "pdf"]:
        fig.savefig(P / f"fig5-permutation-null.{extension}", dpi=350)
    plt.close(fig)
    (P / "evidence/permutation_presentation_audit.json").write_text(json.dumps({
        "source": "paper_numbers.json: null.margin",
        "n_shuffled_runs": len(values),
        "horizontal_values": values,
        "observed": data["observed"], "largest_shuffled": data["null_max"],
        "p": data["p"], "vertical_offsets": "Only prevent overlap within the shuffled group",
    }, indent=2) + "\n")

if __name__ == "__main__":
    make_figure()
    print("Figure 5 generated from all 19 unchanged permutation statistics.")
