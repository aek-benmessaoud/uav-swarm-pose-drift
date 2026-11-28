"""Figure 8: coverage-accuracy trade-off with and without the position fix.

Small markers: median per EKF condition (dense, sparse, dead); large markers:
median over the 90 runs of the three conditions pooled. Open markers: no position fix; filled
markers: calibrated scan-to-map fix. Arrows join the two for each policy.

Input: results/followup/frontier_revisit_fix/all.csv (epsilon = 1 %, seeds
0-29).

Usage:
    python scripts/figures/fig_pareto.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"

POLICIES = [("Chao-U", "#257de0", "o", (0.0, -0.22)),
            ("Frontier-Revisit", "#00b894", "s", (0.0, 0.28)),
            ("Frontier", "#f47230", "^", (0.0, 0.32))]


def main():
    A = pd.read_csv(ROOT / "results" / "followup" / "frontier_revisit_fix" / "all.csv")
    per_cond = (A.groupby(["pol", "mm", "cond"])
                .agg(rmse=("rmse_xy_m_final", "median"),
                     cov=("final_coverage_true", "median")).reset_index())
    overall = (A.groupby(["pol", "mm"])
               .agg(rmse=("rmse_xy_m_final", "median"),
                    cov=("final_coverage_true", "median")))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for pol, colour, marker, offset in POLICIES:
        for mm in (False, True):
            pts = per_cond[(per_cond.pol == pol) & (per_cond.mm == mm)]
            ax.scatter(pts.rmse, pts["cov"], s=22, marker=marker, alpha=0.55,
                       facecolors=colour if mm else "none", edgecolors=colour,
                       lw=0.9)
        start = overall.loc[(pol, False)]
        end = overall.loc[(pol, True)]
        ax.scatter(start.rmse, start["cov"], s=110, marker=marker,
                   facecolors="white", edgecolors=colour, lw=2.4, zorder=3)
        ax.scatter(end.rmse, end["cov"], s=80, marker=marker, color=colour,
                   zorder=3)
        ax.annotate("", xy=(end.rmse, end["cov"]),
                    xytext=(start.rmse, start["cov"]),
                    arrowprops=dict(arrowstyle="->", color=colour, lw=1.8,
                                    shrinkA=6, shrinkB=6))
        ax.text(start.rmse + offset[0], start["cov"] + offset[1], pol,
                ha="center", va="center", fontsize=8.5, color="#333")
    ax.set_xlim(3.5, 9.5)
    ax.set_ylim(95.2, 100.0)
    ax.set_xlabel("Final position RMSE (m), lower is better")
    ax.set_ylabel("Final true coverage (%)")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="#555",
                              mew=1.6, ms=8, label="no position fix"),
                       Line2D([], [], marker="o", ls="", color="#555", ms=6,
                              label="scan-to-map fix")],
              frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / "fig8_pareto.pdf")
    fig.savefig(OUT / "png" / "fig8_pareto.png", dpi=160)
    print("wrote figures/fig8_pareto.pdf")


if __name__ == "__main__":
    main()
