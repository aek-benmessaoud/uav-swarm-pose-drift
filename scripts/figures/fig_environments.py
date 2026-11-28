"""Figure 10: final coverage and time to 90 % in the other environments.

Input: results/followup/environments/all.csv.

Usage:
    python scripts/figures/fig_environments.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"

ENVS = [("obs20", "20% obstacles\nN = 6"), ("obs20_n12", "20% obstacles\nN = 12"),
        ("maze", "indoor floor plan\nN = 6")]
POLICIES = [("Chao-U@bias", "Chao-U", "#257de0"),
            ("Chao-U@pending", "pending-only", "#f2a600"),
            ("Frontier-Revisit", "Frontier-Revisit", "#00b894"),
            ("Frontier", "nearest-frontier", "#f47230")]


def main():
    E = pd.read_csv(ROOT / "results" / "followup" / "environments" / "all.csv")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rng = np.random.default_rng(1)
    for k, (col, ylabel) in enumerate([("final_coverage_true", "Final true coverage (%)"),
                                       ("steps_90", "Steps to 90% true coverage")]):
        ax = axs[k]
        for i, (e, _) in enumerate(ENVS):
            for j, (p, _, c) in enumerate(POLICIES):
                v = E[(E.env == e) & (E.policy == p)][col].dropna()
                v = (v[v < 20000] if col == "steps_90" else v).values
                x = i + (j - 1.5) * 0.2
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=6,
                           color=c, alpha=0.45, lw=0)
                ax.plot([x - 0.08, x + 0.08], [np.median(v)] * 2, color=c, lw=2.2)
        ax.set_xticks(range(3))
        ax.set_xticklabels([e[1] for e in ENVS], fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axs[0].axhline(99, color="#9c9c9c", lw=0.8, ls=":")
    fig.legend(handles=[Line2D([], [], color=c, lw=2.2, label=l)
                        for _, l, c in POLICIES],
               loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.mkdir(exist_ok=True)
    (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / "fig10_envs.pdf")
    fig.savefig(OUT / "png" / "fig10_envs.png", dpi=160)
    print("wrote figures/fig10_envs.pdf")


if __name__ == "__main__":
    main()
