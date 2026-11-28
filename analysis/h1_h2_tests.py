"""H1/H2 tests from per-seed AUC and drift-regret tables.

H1: AUC(Chao-U) > AUC(Frontier), 3 conditions x 2 horizons = 6 tests.
H2: regret(Frontier) > regret(Chao-U), 3 conditions = 3 tests.

Both use two-sided paired Wilcoxon signed-rank tests, Cliff's delta with a
paired-bootstrap 95% CI, and Holm correction within each hypothesis family.
The H1 and H2 families are corrected separately.

The same script can reproduce the original bias_cap tables and can be applied
to the bias extension; policy names are explicit CLI arguments.

Usage:
  python analysis/h1_h2_tests.py \
      --auc results/metrics/auc_coverage.csv \
      --regret results/metrics/drift_regret.csv \
      --out results/metrics/h1_h2_tests.csv \
      --chao-policy "Chao-U@bias_cap"
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.paired_stats import paired_details

CONDITIONS = ["dense", "sparse", "dead"]
H1_HORIZONS = [6000, 10000]
H2_HORIZON = 10000
HEADER = [
    "hypothesis", "condition", "horizon_T", "n_pairs", "wilcoxon_p",
    "holm_p", "direction", "median_chao", "median_frontier", "median_diff",
    "cliff_delta", "cliff_ci_low", "cliff_ci_high",
]


def load_table(path: Path, value_column: str,
               chao_policy: str, frontier_policy: str):
    table = {}
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            policy = row["policy"]
            if policy not in (chao_policy, frontier_policy):
                continue
            condition = row["condition"]
            horizon = int(row["T"]) if "T" in row else H2_HORIZON
            seed = int(row["seed"])
            key = (policy, condition, horizon, seed)
            if key in table:
                raise ValueError(f"duplicate row: {key}")
            table[key] = float(row[value_column])
    return table


def values_for(table, policy, condition, horizon, seeds):
    missing = [
        seed for seed in seeds
        if (policy, condition, horizon, seed) not in table
    ]
    if missing:
        raise ValueError(
            f"missing {policy}/{condition}/T={horizon}: {missing[:5]}"
        )
    return np.asarray(
        [table[(policy, condition, horizon, seed)] for seed in seeds],
        dtype=float,
    )


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment, monotone in the sorted p-value order."""
    n = len(p_values)
    order = sorted(range(n), key=lambda index: p_values[index])
    adjusted = [0.0] * n
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (n - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def direction(chao_median: float, frontier_median: float) -> str:
    difference = chao_median - frontier_median
    if abs(difference) < 1e-15:
        return "tie"
    return "chao_u_higher" if difference > 0 else "chao_u_lower"


def make_row(hypothesis, condition, horizon, chao, frontier,
             n_boot, bootstrap_seed):
    details = paired_details(
        chao, frontier, n_boot=n_boot, seed=bootstrap_seed
    )
    chao_median = float(np.median(chao))
    frontier_median = float(np.median(frontier))
    return {
        "hypothesis": hypothesis,
        "condition": condition,
        "horizon_T": horizon,
        "n_pairs": len(chao),
        "wilcoxon_p": details["p"],
        "direction": direction(chao_median, frontier_median),
        "median_chao": chao_median,
        "median_frontier": frontier_median,
        "median_diff": chao_median - frontier_median,
        "cliff_delta": details["delta"],
        "cliff_ci_low": details["delta_low"],
        "cliff_ci_high": details["delta_high"],
        "n_eff": details["n_eff"],
        "n_zero": details["n_zero"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auc", required=True)
    parser.add_argument("--regret", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--chao-policy", default="Chao-U@bias")
    parser.add_argument("--frontier-policy", default="Frontier")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261025)
    args = parser.parse_args()

    auc_path = Path(args.auc)
    regret_path = Path(args.regret)
    out_path = Path(args.out)
    auc = load_table(auc_path, "auc", args.chao_policy,
                     args.frontier_policy)
    regret = load_table(regret_path, "regret", args.chao_policy,
                        args.frontier_policy)

    seeds = sorted({
        seed for (policy, condition, horizon, seed) in auc
        if policy == args.chao_policy and condition == CONDITIONS[0]
        and horizon == H1_HORIZONS[0]
    })
    if not seeds:
        raise ValueError("no H1 seeds found")
    expected_seeds = list(range(seeds[0], seeds[-1] + 1))
    if seeds != expected_seeds:
        raise ValueError(f"non-contiguous seeds: {seeds}")
    for condition in CONDITIONS:
        for horizon in H1_HORIZONS:
            for policy in (args.chao_policy, args.frontier_policy):
                values_for(auc, policy, condition, horizon, seeds)
    for condition in CONDITIONS:
        for policy in (args.chao_policy, args.frontier_policy):
            values_for(regret, policy, condition, H2_HORIZON, seeds)

    h1_rows = []
    for condition in CONDITIONS:
        for horizon in H1_HORIZONS:
            chao = values_for(
                auc, args.chao_policy, condition, horizon, seeds
            )
            frontier = values_for(
                auc, args.frontier_policy, condition, horizon, seeds
            )
            h1_rows.append(make_row(
                "H1", condition, horizon, chao, frontier,
                args.bootstrap, args.bootstrap_seed,
            ))
    h1_adjusted = holm([row["wilcoxon_p"] for row in h1_rows])
    for row, p_holm in zip(h1_rows, h1_adjusted):
        row["holm_p"] = float(p_holm)

    h2_rows = []
    for condition in CONDITIONS:
        chao = values_for(
            regret, args.chao_policy, condition, H2_HORIZON, seeds
        )
        frontier = values_for(
            regret, args.frontier_policy, condition, H2_HORIZON, seeds
        )
        h2_rows.append(make_row(
            "H2", condition, H2_HORIZON, chao, frontier,
            args.bootstrap, args.bootstrap_seed,
        ))
    h2_adjusted = holm([row["wilcoxon_p"] for row in h2_rows])
    for row, p_holm in zip(h2_rows, h2_adjusted):
        row["holm_p"] = float(p_holm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER)
        writer.writeheader()
        for row in h1_rows + h2_rows:
            writer.writerow({
                key: (str(row[key]) if isinstance(row[key], (float, int))
                      else row[key])
                for key in HEADER
            })

    print(f"Wrote {out_path}")
    for row in h1_rows + h2_rows:
        print(
            f"{row['hypothesis']} {row['condition']:<6} T={row['horizon_T']} "
            f"p={row['wilcoxon_p']:.6g} p_Holm={row['holm_p']:.6g} "
            f"median_chao={row['median_chao']:.6f} "
            f"median_frontier={row['median_frontier']:.6f} "
            f"diff={row['median_diff']:+.6f} "
            f"delta={row['cliff_delta']:+.4f} "
            f"[{row['cliff_ci_low']:+.4f}, {row['cliff_ci_high']:+.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
