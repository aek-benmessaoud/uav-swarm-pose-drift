"""H4a/H4b Jaccard tests on the final belief and true visit maps.

H4a: J(Chao-U) > 0.5
H4b: J(Chao-U) > J(Frontier)

Both use two-sided Wilcoxon signed-rank tests. H4a is one-sample against the
0.5 threshold; H4b is paired by seed. The six p-values (2 hypotheses x 3 EKF
conditions) receive a single Holm correction, following the H4 rule in
docs/analysis_plan.md.

The H4 rule was pre-registered for Chao-U@bias_cap. This script accepts any
Jaccard CSV and policy names, so the same rule is applied descriptively to
the Chao-U@bias batch (experiments/run_jaccard_maps.py).

Usage:
  python analysis/h4_jaccard_tests.py \
      --jaccard results/metrics/jaccard_final_b6_bias.csv \
      --out results/metrics/h4_bias_tests.csv \
      --chao-policy "Chao-U@bias" \
      --frontier-policy Frontier
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

CONDITIONS = ["dense", "sparse", "dead"]
HEADER = [
    "hypothesis", "condition", "n_pairs", "n_zero", "n_eff",
    "wilcoxon_p", "holm_p", "direction", "median_chao", "median_frontier",
    "median_diff", "cliff_delta", "cliff_ci_low", "cliff_ci_high",
]


def load_jaccard(path: Path, chao_policy: str,
                 frontier_policy: str) -> dict[str, dict[str, dict[int, float]]]:
    values: dict[str, dict[str, dict[int, float]]] = {
        policy: {condition: {} for condition in CONDITIONS}
        for policy in (chao_policy, frontier_policy)
    }
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            policy = row["policy"]
            condition = row["condition"]
            if policy not in values:
                continue
            if condition not in values[policy]:
                raise ValueError(f"unexpected condition: {condition}")
            seed = int(row["seed"])
            value = float(row["jaccard"])
            if seed in values[policy][condition]:
                raise ValueError(
                    f"duplicate row: {policy}/{condition}/seed {seed}"
                )
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(
                    f"invalid Jaccard: {policy}/{condition}/seed {seed}={value}"
                )
            values[policy][condition][seed] = value
    for policy in values:
        for condition in CONDITIONS:
            seeds = sorted(values[policy][condition])
            if seeds != list(range(30)):
                raise ValueError(
                    f"{policy}/{condition}: expected seeds 0-29, got {seeds}"
                )
    chao_seeds = {condition: set(values[chao_policy][condition])
                  for condition in CONDITIONS}
    frontier_seeds = {condition: set(values[frontier_policy][condition])
                      for condition in CONDITIONS}
    if chao_seeds != frontier_seeds:
        raise ValueError("Chao-U and Frontier seed sets differ")
    return values


def wilcoxon_p(chao: np.ndarray, frontier: np.ndarray | float) -> float:
    try:
        if np.isscalar(frontier):
            return float(stats.wilcoxon(
                chao - float(frontier), zero_method="wilcox"
            ).pvalue)
        return float(stats.wilcoxon(
            chao, np.asarray(frontier), zero_method="wilcox"
        ).pvalue)
    except ValueError:
        return 1.0


def cliff_delta(chao: np.ndarray, frontier: np.ndarray | float) -> float:
    if np.isscalar(frontier):
        threshold = float(frontier)
        return float(
            (np.sum(chao > threshold) - np.sum(chao < threshold)) / chao.size
        )
    frontier = np.asarray(frontier)
    return float(
        (np.sum(chao[:, None] > frontier[None, :])
         - np.sum(chao[:, None] < frontier[None, :]))
        / (chao.size * frontier.size)
    )


def cliff_ci(chao: np.ndarray, frontier: np.ndarray | float,
             n_boot: int, seed: int) -> tuple[float, float, float]:
    delta = cliff_delta(chao, frontier)
    if n_boot <= 0:
        return delta, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        pick = rng.integers(0, len(chao), len(chao))
        if np.isscalar(frontier):
            samples[index] = cliff_delta(chao[pick], frontier)
        else:
            samples[index] = cliff_delta(chao[pick], np.asarray(frontier)[pick])
    return delta, float(np.percentile(samples, 2.5)), float(
        np.percentile(samples, 97.5)
    )


def holm(p_values: list[float]) -> list[float]:
    n = len(p_values)
    order = sorted(range(n), key=lambda index: p_values[index])
    adjusted = [0.0] * n
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (n - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def direction(chao_median: float, reference: float) -> str:
    difference = chao_median - reference
    if abs(difference) < 1e-15:
        return "tie"
    return "chao_u_higher" if difference > 0 else "chao_u_lower"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jaccard",
        default="results/metrics/jaccard_final_b6_bias.csv",
        help="per-seed Jaccard CSV",
    )
    parser.add_argument(
        "--out",
        default="results/metrics/h4_bias_tests.csv",
        help="output CSV",
    )
    parser.add_argument("--chao-policy", default="Chao-U@bias")
    parser.add_argument("--frontier-policy", default="Frontier")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261025)
    args = parser.parse_args()

    jaccard_path = Path(args.jaccard)
    if not jaccard_path.is_absolute():
        jaccard_path = Path.cwd() / jaccard_path
    values = load_jaccard(
        jaccard_path, args.chao_policy, args.frontier_policy
    )

    rows = []
    raw_ps = []
    for hypothesis in ("H4a", "H4b"):
        for condition in CONDITIONS:
            chao = np.asarray([
                values[args.chao_policy][condition][seed]
                for seed in range(30)
            ], dtype=float)
            frontier_values = np.asarray([
                values[args.frontier_policy][condition][seed]
                for seed in range(30)
            ], dtype=float)
            if hypothesis == "H4a":
                reference: float | np.ndarray = args.threshold
            else:
                reference = frontier_values
            difference = (
                chao - float(reference) if np.isscalar(reference)
                else chao - np.asarray(reference)
            )
            n_zero = int(np.sum(np.abs(difference) < 1e-12))
            n_eff = int(len(difference) - n_zero)
            p_value = wilcoxon_p(chao, reference)
            delta, ci_low, ci_high = cliff_ci(
                chao, reference, args.bootstrap, args.bootstrap_seed
            )
            chao_median = float(np.median(chao))
            if np.isscalar(reference):
                reference_median = float(reference)
            else:
                reference_median = float(np.median(reference))
            rows.append({
                "hypothesis": hypothesis,
                "condition": condition,
                "n_pairs": len(chao),
                "n_zero": n_zero,
                "n_eff": n_eff,
                "wilcoxon_p": p_value,
                "direction": direction(chao_median, reference_median),
                "median_chao": chao_median,
                "median_frontier": reference_median,
                "median_diff": chao_median - reference_median,
                "cliff_delta": delta,
                "cliff_ci_low": ci_low,
                "cliff_ci_high": ci_high,
            })
            raw_ps.append(p_value)

    adjusted = holm(raw_ps)
    for row, p_holm in zip(rows, adjusted):
        row["holm_p"] = p_holm

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (f"{row[key]:.17g}" if isinstance(row[key], float)
                      else row[key])
                for key in HEADER
            })

    print(f"Wrote {out_path}")
    for row in rows:
        print(
            f"{row['hypothesis']} {row['condition']:<6} "
            f"p={row['wilcoxon_p']:.6g} p_Holm={row['holm_p']:.6g} "
            f"median={row['median_chao']:.6f} "
            f"diff={row['median_diff']:+.6f} "
            f"delta={row['cliff_delta']:+.4f} "
            f"[{row['cliff_ci_low']:+.4f}, {row['cliff_ci_high']:+.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
