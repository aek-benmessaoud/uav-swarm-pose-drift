"""Compare the Frontier-TrueKnown oracle with Frontier on the same seeds.

Reads results/diagnostics/<dest>/raw_<cond>__<method>.csv and the Frontier
references (seeds 0-29: main_B for dense/dead, controls_sparse for sparse;
seeds 30-59: p30_*), then writes:

    results/diagnostics/<dest>/compare_with_baseline.csv
    results/diagnostics/<dest>/REPORT.md

Usage:
    python analysis/oracle_trueknown.py --dest oracle_trueknown_0_29
    python analysis/oracle_trueknown.py --dest oracle_trueknown_30_59
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results" / "localization" / "campaign"
MAX_STEPS = 10_000.0
COV_TOL = 1e-9
CONDITIONS = ("dense", "sparse", "dead")


def read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in ("run", "steps_90", "steps_95", "steps_99",
                   "final_coverage_true", "final_coverage_belief",
                   "rmse_xy_m_final"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["seed"] = frame["run"].astype(int)
    return frame


def frontier_path(condition: str, block: str) -> Path:
    """Frontier reference on the same seed block as the oracle batch."""
    if block == "30-59":
        return CAMPAIGN / f"p30_{condition}" / (
            f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
            f"@range5m__Frontier.csv"
        )
    directory = "controls_sparse" if condition == "sparse" else "main_B"
    return CAMPAIGN / directory / (
        f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
        f"@range5m__Frontier.csv"
    )


def stats(frame: pd.DataFrame) -> dict:
    steps = frame["steps_90"].to_numpy(float)
    steps = steps[steps < MAX_STEPS]
    cov = frame["final_coverage_true"].to_numpy(float)
    belief = frame["final_coverage_belief"].to_numpy(float)
    return {
        "n": len(frame),
        "t90_median": float(np.median(steps)) if len(steps) else float("nan"),
        "n_censored_90": int((frame["steps_90"] >= MAX_STEPS).sum()),
        "reach_99": int((cov >= 99 - COV_TOL).sum()),
        "p99": float((cov >= 99 - COV_TOL).mean()),
        "cov_median": float(np.median(cov)),
        "belief_median": float(np.median(belief)),
        "gap_pp": float(np.median(belief - cov)),
        "rmse_median": float(np.median(frame["rmse_xy_m_final"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="Frontier-TrueKnown")
    parser.add_argument("--dest", default="oracle_trueknown_30_59")
    args = parser.parse_args()

    dest = ROOT / "results" / "diagnostics" / args.dest
    rows = []
    for condition in CONDITIONS:
        oracle = read(dest / f"raw_comm_limited@ekf_{condition}@eps1pct_V2"
                             f"@filter-ci@range5m__{args.method}.csv")
        block = "30-59" if int(oracle["seed"].min()) >= 30 else "0-29"
        frontier = read(frontier_path(condition, block))
        merged = oracle.merge(frontier, on="seed", suffixes=("_o", "_f"))

        o = stats(oracle)
        f = stats(frontier)
        rows.append({"condition": condition, "policy": "Frontier", **f})
        rows.append({"condition": condition, "policy": args.method, **o})

        # paired tests on the intersection of seeds
        o99 = (merged["final_coverage_true_o"] >= 99 - COV_TOL)
        f99 = (merged["final_coverage_true_f"] >= 99 - COV_TOL)
        b = int((o99 & ~f99).sum())
        c = int((~o99 & f99).sum())
        p_mcnemar = (float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
                     if b + c else 1.0)
        both = (merged["steps_90_o"] < MAX_STEPS) & (merged["steps_90_f"] < MAX_STEPS)
        sub = merged[both]
        p_wilcox = (float(wilcoxon(sub["steps_90_o"], sub["steps_90_f"],
                                   zero_method="wilcox",
                                   alternative="two-sided").pvalue)
                    if len(sub) >= 2 else float("nan"))
        rows[-1].update({
            "b_oracle_only_99": b, "c_frontier_only_99": c,
            "mcnemar_p_vs_frontier": p_mcnemar,
            "n_pairs_t90": int(both.sum()),
            "wilcoxon_p_t90_vs_frontier": p_wilcox,
            "t90_ratio_vs_frontier": (o["t90_median"] / f["t90_median"]
                                      if f["t90_median"] else float("nan")),
        })

    table = pd.DataFrame(rows)
    table.to_csv(dest / "compare_with_baseline.csv", index=False,
                 float_format="%.6g")
    print(table.to_string(index=False))

    # interpretation against the pre-registered fork
    oracle_rows = table[table.policy == args.method]
    reached = oracle_rows["reach_99"].tolist()
    median_reached = float(np.median(reached))
    if median_reached >= 15:
        verdict = ("belief-completeness is the cause: with the true map extent, "
                   "the policy finishes the grid")
    elif median_reached <= 3:
        verdict = ("position drift is the binding constraint: even with the true "
                   "map extent, the policy does not finish")
    else:
        verdict = ("both contribute: the true map extent helps, but does not "
                   "close the gap")

    lines = [
        f"# {args.method} - oracle ablation report",
        "",
        "Design: same policy, same BFS, same fallback, same EKF. The only change",
        "is that the target set knows the true traversable extent while the",
        "visit counts stay the agent's belief.",
        "",
        "| condition | policy | n | t90 med | cens. | reach 99 | cov med | belief med | gap pp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['condition']} | {row['policy']} | {int(row['n'])} | "
            f"{row['t90_median']:.1f} | {int(row['n_censored_90'])} | "
            f"{int(row['reach_99'])}/{int(row['n'])} | "
            f"{row['cov_median']:.2f} | {row['belief_median']:.2f} | "
            f"{row['gap_pp']:+.2f} |"
        )
    lines += [
        "",
        "Paired comparisons vs Frontier (same seeds):",
        "",
        "| condition | b (oracle only 99) | c (frontier only 99) | McNemar p | "
        "t90 ratio | Wilcoxon p (t90) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in oracle_rows.iterrows():
        lines.append(
            f"| {row['condition']} | {int(row['b_oracle_only_99'])} | "
            f"{int(row['c_frontier_only_99'])} | "
            f"{row['mcnemar_p_vs_frontier']:.3g} | "
            f"{row['t90_ratio_vs_frontier']:.3f} | "
            f"{row['wilcoxon_p_t90_vs_frontier']:.3g} |"
        )
    lines += ["", f"**Verdict**: {verdict}.", ""]
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nverdict:", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
