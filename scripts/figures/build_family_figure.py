"""Revisit-persistent family table and figure 7.

Reads the raw campaign CSVs only. Writes:
    results/figure_cache/family_table.csv   values behind the table
    figures/fig7_family.pdf                 ratio to Frontier + P(reach 99 %)

Usage:
    python scripts/figures/build_family_figure.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bf", HERE / "build_figures.py")
bf = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(bf)

POLICIES = ("Chao-U@bias", "Chao-U@pending", "Least-Visited Greedy")
LABEL = {"Chao-U@bias": "Chao-U", "Chao-U@pending": "pending-only",
         "Least-Visited Greedy": "greedy"}
COLOUR = {"Chao-U@bias": "#1b3b8b", "Chao-U@pending": "#2e8b57",
          "Least-Visited Greedy": "#8e44ad"}
MARKER = {"dense": "o", "sparse": "s", "dead": "^"}
EPSILONS = ("0.5%", "1%", "3%")

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def cell(epsilon: str, condition: str, policy: str) -> dict | None:
    path = bf.cell_raw(epsilon, condition, policy)
    if path is None:
        return None
    frame = bf.read_raw(path)
    t90 = bf.t90_of(frame)
    return {
        "t90_median": float(np.median(t90)) if len(t90) else np.nan,
        "p99": bf.reach99(frame),
        "n": len(frame),
        "n_censored_90": int((frame["steps_90"] >= bf.MAX_STEPS).sum()),
        "source": str(path.parent.name),
    }


def main() -> int:
    rows = []
    for epsilon in EPSILONS:
        for condition in bf.EKF:
            frontier = cell(epsilon, condition, "Frontier")
            if frontier is None:
                continue
            rows.append({
                "epsilon": epsilon, "condition": condition, "policy": "Frontier",
                "t90_median": frontier["t90_median"], "ratio_vs_frontier": 1.0,
                "p99": frontier["p99"], "n": frontier["n"],
                "n_censored_90": frontier["n_censored_90"],
                "source": frontier["source"],
            })
            for policy in POLICIES:
                result = cell(epsilon, condition, policy)
                if result is None:
                    continue
                rows.append({
                    "epsilon": epsilon, "condition": condition,
                    "policy": policy,
                    "t90_median": result["t90_median"],
                    "ratio_vs_frontier": result["t90_median"] / frontier["t90_median"],
                    "p99": result["p99"], "n": result["n"],
                    "n_censored_90": result["n_censored_90"],
                    "source": result["source"],
                })
    table = pd.DataFrame(rows)
    table.to_csv(bf.CACHE.parent / "family_table.csv", index=False, float_format="%.6g")

    # ---- figure: 2 rows (ratio, P99) x 3 columns (epsilon)
    fig, axes = plt.subplots(2, 3, figsize=(6.85, 3.9), sharex="col")
    offsets = {"dense": -0.18, "sparse": 0.0, "dead": 0.18}
    for column, epsilon in enumerate(EPSILONS):
        sub = table[(table.epsilon == epsilon) & (table.policy != "Frontier")]
        for row, (field, ref, label) in enumerate((
                ("ratio_vs_frontier", 1.0, "$t_{90}$ / Frontier"),
                ("p99", 0.0, "$P$(reach 99\\%)"))):
            ax = axes[row, column]
            for policy in POLICIES:
                point = sub[sub.policy == policy]
                for condition in bf.EKF:
                    one = point[point.condition == condition]
                    if one.empty:
                        continue
                    ax.scatter(one["t90_median"].size * 0 + POLICIES.index(policy)
                               + offsets[condition],
                               one[field].to_numpy()[0], s=26,
                               color=COLOUR[policy], marker=MARKER[condition],
                               edgecolor="white", linewidth=0.4, zorder=3)
            ax.axhline(ref, color="0.35", lw=0.8, ls=(0, (3, 3)))
            ax.set_xticks(range(len(POLICIES)))
            ax.set_xticklabels([LABEL[p] for p in POLICIES])
            ax.grid(alpha=0.25, linewidth=0.4, axis="y")
            if column == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"$\\varepsilon={epsilon.replace('%', chr(92) + '%')}$")
    axes[0, 0].set_ylim(0.80, 1.16)
    for column in range(3):
        axes[1, column].set_ylim(-0.04, 1.04)
    axes[0, 0].text(0.02, 0.92, "below 1 = faster than Frontier",
                    transform=axes[0, 0].transAxes, fontsize=6, color="0.35")
    handles = [plt.Line2D([], [], color=COLOUR[p], marker="o", lw=0, ms=4,
                          label=LABEL[p]) for p in POLICIES]
    handles += [plt.Line2D([], [], color="0.3", marker=MARKER[c], lw=0, ms=4,
                           label=c) for c in bf.EKF]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, -0.04), handletextpad=0.3,
               columnspacing=1.0)
    fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0.06, 1, 1))
    out_dir = bf.OUT
    out_dir.mkdir(exist_ok=True)
    bf.PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig7_family.pdf")
    fig.savefig(bf.PREVIEW / "fig7_family.png", dpi=150)
    plt.close(fig)

    print(table.to_string(index=False))
    print("\nwrote fig7_family.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
