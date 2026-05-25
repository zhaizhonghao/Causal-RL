"""
Regenerate Figure 5 with colorblind-friendly palette and larger seed markers.
Reads existing revision_results.json data.
"""

import json
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.titlesize": 11,
    "figure.titleweight": "bold",
    "font.family": "sans-serif",
})
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PAPER_FIG_DIR = Path(__file__).resolve().parents[2] / "paper" / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-friendly palette (Wong, Nature Methods 2011)
COLORS = {
    "L1 degraded":     "#D55E00",  # vermillion
    "Random do":       "#999999",  # grey
    "Q-learning L2-8": "#56B4E9",  # sky blue
    "UCB-Q L2-8":      "#0072B2",  # blue
    "UCB-VI L3-8":     "#F0E442",  # yellow
    "UCB-Q L2-27":     "#009E73",  # bluish green
}

DEGRADATION_LABELS = {
    "stuck_max":       "Stuck max [1,1,1]",
    "partial_sat":     "Partial sat. [1,-1,1]",
    "state_bias":      "State-dependent bias",
}


def main():
    data = json.loads(open(OUTPUT_DIR / "revision_results.json").read())
    raw = data["raw"]
    summary = data["summary"]

    degradation_names = ["stuck_max", "partial_sat", "state_bias"]
    noise_levels = sorted(set(item["noise"] for item in raw))
    methods_main = ["L1 degraded", "Random do", "Q-learning L2-8", "UCB-Q L2-8", "UCB-VI L3-8"]

    fig, axes = plt.subplots(len(degradation_names), len(noise_levels),
                             figsize=(8, 6.5), sharey=True)

    for i, deg_name in enumerate(degradation_names):
        for j, noise_std in enumerate(noise_levels):
            ax = axes[i, j] if len(degradation_names) > 1 and len(noise_levels) > 1 else axes[j]
            rows = [
                r for r in summary
                if r["degradation"] == deg_name
                and r["noise"] == noise_std
                and r["method"] in methods_main
            ]
            rows = sorted(rows, key=lambda r: methods_main.index(r["method"]))
            x = np.arange(len(rows))

            ax.bar(
                x,
                [r["mean"] for r in rows],
                yerr=[r["ci95"] for r in rows],
                color=[COLORS[r["method"]] for r in rows],
                alpha=0.82,
                capsize=4,
                edgecolor="white",
                linewidth=0.5,
            )
            for k, r in enumerate(rows):
                vals = [
                    item["eval_mean"]
                    for item in raw
                    if item["degradation"] == deg_name
                    and item["noise"] == noise_std
                    and item["method"] == r["method"]
                ]
                # Larger seed markers
                ax.scatter(np.full(len(vals), k), vals, s=28, color="black",
                          alpha=0.65, zorder=3, linewidths=0.5, edgecolors="white")

            ax.set_title(f"{DEGRADATION_LABELS[deg_name]}, $\\sigma_\\eta={noise_std}$")
            ax.set_xticks(x)
            ax.set_xticklabels([r["method"].replace(" ", "\n") for r in rows])
            ax.grid(axis="y", alpha=0.25)
            if j == 0:
                ax.set_ylabel("Mean return across seeds")

    fig.suptitle("Matched-action validation: 8-action comparison across degraded controllers",
                 y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for out_dir in [OUTPUT_DIR, PAPER_FIG_DIR]:
        for ext in ["pdf", "png"]:
            path = out_dir / f"fig5_revision_validation.{ext}"
            fig.savefig(path, bbox_inches="tight")
            print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
