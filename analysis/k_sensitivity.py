"""K sensitivity of Chao-U@bias.

Inputs
------
results/k_sensitivity/raw/K<K>/raw_...@K<K>__Chao-U@bias.csv   4 K x 3 conditions, seeds 30-59
results/localization/campaign/p30_<cond>/...__Chao-U@bias.csv    K=0.5, seeds 30-59
results/localization/campaign/controls_<cond>/...__Chao-U@bias.csv  K=0.5, seeds 0-29

Outputs (results/k_sensitivity/)
--------------------------------
k_sensitivity_summary.csv        4 K + 2 references x 3 conditions
k_sensitivity_per_run.csv        one row per run
k_sensitivity_plateau.csv        is [0.25, 1.0] a plateau around K=0.5?
k_sensitivity_tests_vs_K0.5.csv  paired Wilcoxon vs K=0.5, Holm over the family
k_sensitivity_completeness.csv   P(reach 99 %) per K, block and condition

The K-sweep runs are the cells of batch "k_sweep" in scripts/campaign/cells.py.

Usage:
    python analysis/k_sensitivity.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "results" / "k_sensitivity"
SWEEP = TARGET / "raw"
CAMPAIGN = ROOT / "results" / "localization" / "campaign"

K_VALUES = (0.1, 0.25, 1.0, 2.0)
CONDITIONS = ("dense", "sparse", "dead")
MAX_STEPS = 10_000.0
COV_TOL = 1e-9


def sweep_path(k: float, condition: str) -> Path:
    return SWEEP / f"K{k:g}" / (
        f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
        f"@range5m@K{k:g}__Chao-U@bias.csv"
    )


def reference_path(block: str, condition: str) -> Path:
    if block == "sens_30_59":
        directory = f"p30_{condition}"
    else:
        directory = f"controls_{condition}"
    return CAMPAIGN / directory / (
        f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
        f"@range5m__Chao-U@bias.csv"
    )


def load(path: Path, k: float, block: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in ("run", "steps_90", "steps_95", "steps_99",
                   "final_coverage_true", "anees_mean"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["seed"] = frame["run"].astype(int)
    keep = pd.DataFrame({
        "K": k,
        "condition": frame.get("loc_condition").astype(str).str.replace(
            "loc_ekf_", "", regex=False),
        "seed": frame["seed"],
        "steps_90": frame["steps_90"],
        "steps_95": frame["steps_95"],
        "steps_99": frame["steps_99"],
        "final_coverage_true": frame["final_coverage_true"],
        "anees_mean": frame["anees_mean"],
        "censored": (frame["steps_90"] >= MAX_STEPS).astype(int),
        "wall_time_s": pd.to_numeric(frame.get("wall_time_s"), errors="coerce"),
        "seeds_block": block,
    })
    return keep


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, condition, block), cell in frame.groupby(
            ["K", "condition", "seeds_block"], sort=True):
        t90 = cell.loc[cell["steps_90"] < MAX_STEPS, "steps_90"]
        rows.append({
            "K": k,
            "condition": condition,
            "seeds_block": block,
            "n_runs": int(len(cell)),
            "t90_median": float(t90.median()) if len(t90) else np.nan,
            "t90_q25": float(t90.quantile(0.25)) if len(t90) else np.nan,
            "t90_q75": float(t90.quantile(0.75)) if len(t90) else np.nan,
            "final_coverage_median": float(cell["final_coverage_true"].median()),
            "anees_mean": float(cell["anees_mean"].mean()),
            "censored_count": int(cell["censored"].sum()),
            "status": "measured" if block == "sens_30_59" else "reference",
        })
    return pd.DataFrame(rows)


def holm(p_values: list[float]) -> list[float]:
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    out = [0.0] * n
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (n - rank))
        running = max(running, value)
        out[index] = running
    return out


def plateau_block(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median t90 per K, the plateau test, and paired Wilcoxon vs K=0.5."""
    base = frame[(frame["seeds_block"] == "sens_30_59")
                 & (frame["steps_90"] < MAX_STEPS)]
    per_k = base.pivot_table(index="condition", columns="K",
                             values="steps_90", aggfunc="median")
    rows, tests = [], []
    for condition in CONDITIONS:
        medians = {k: float(per_k.loc[condition, k]) for k in
                   sorted(set(base["K"]))}
        inside = [medians[k] for k in (0.25, 0.5, 1.0) if k in medians]
        centre = medians[0.5]
        spread = (max(inside) - min(inside)) / centre * 100.0
        outer = max(abs(medians[k] - centre) / centre * 100.0
                    for k in (0.1, 2.0) if k in medians)
        rows.append({
            "condition": condition,
            **{f"t90_median_K{k:g}": medians.get(k) for k in
               (0.1, 0.25, 0.5, 1.0, 2.0)},
            "plateau_spread_pct": spread,
            "outer_dev_pct": outer,
            "plateau_verdict": (
                "plateau_inside_wider_outside"
                if spread <= 5.0 and outer >= 5.0
                else "flat_everywhere" if spread <= 5.0 and outer < 5.0
                else "no_plateau"
            ),
        })
        for k in K_VALUES:
            a = base[(base["condition"] == condition) & (base["K"] == k)]
            b = base[(base["condition"] == condition) & (base["K"] == 0.5)]
            merged = a.merge(b, on="seed", suffixes=("_k", "_ref"))
            if len(merged) < 2:
                p = np.nan
            elif (merged["steps_90_k"] == merged["steps_90_ref"]).all():
                p = 1.0
            else:
                p = float(wilcoxon(merged["steps_90_k"],
                                   merged["steps_90_ref"],
                                   zero_method="wilcox",
                                   alternative="two-sided").pvalue)
            tests.append({
                "condition": condition, "K": k,
                "n_pairs": len(merged),
                "median_ratio_vs_K0.5": (
                    float(merged["steps_90_k"].median()
                          / merged["steps_90_ref"].median())
                    if len(merged) else np.nan
                ),
                "wilcoxon_p": p,
            })
    table = pd.DataFrame(tests)
    table["holm_p"] = holm(table["wilcoxon_p"].fillna(1.0).tolist())
    return pd.DataFrame(rows), table


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    frames = []
    for k in K_VALUES:
        for condition in CONDITIONS:
            path = sweep_path(k, condition)
            if not path.exists():
                print(f"MISSING {path.name}")
                continue
            frame = load(path, k, "sens_30_59")
            if len(frame) != 30:
                print(f"INCOMPLETE {path.name}: {len(frame)}/30")
            frames.append(frame)
    for block in ("sens_30_59", "main_0_29"):
        for condition in CONDITIONS:
            frames.append(load(reference_path(block, condition), 0.5, block))

    per_run = pd.concat(frames, ignore_index=True)
    per_run = per_run.sort_values(
        ["seeds_block", "K", "condition", "seed"]).reset_index(drop=True)
    per_run.to_csv(TARGET / "k_sensitivity_per_run.csv", index=False)

    summary = summarise(per_run)
    order = {"main_0_29": 0, "sens_30_59": 1}
    summary["_o"] = summary["seeds_block"].map(order)
    summary = summary.sort_values(
        ["_o", "condition", "K"]).drop(columns="_o").reset_index(drop=True)
    summary.to_csv(TARGET / "k_sensitivity_summary.csv", index=False,
                   float_format="%.10g")

    plateau, tests = plateau_block(per_run)
    plateau.to_csv(TARGET / "k_sensitivity_plateau.csv", index=False,
                   float_format="%.10g")
    tests.to_csv(TARGET / "k_sensitivity_tests_vs_K0.5.csv", index=False,
                 float_format="%.10g")

    completeness = (
        per_run.assign(reach99=(per_run["final_coverage_true"] >= 99 - COV_TOL)
                       .astype(int))
        .groupby(["seeds_block", "K", "condition"], as_index=False)
        .agg(n_runs=("reach99", "size"), n_reach_99=("reach99", "sum"))
    )
    completeness["p_reach_99"] = (
        completeness["n_reach_99"] / completeness["n_runs"]
    )
    completeness.to_csv(TARGET / "k_sensitivity_completeness.csv", index=False,
                        float_format="%.10g")


    print(summary.to_string(index=False))
    print()
    print(plateau.to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print()
    print(completeness.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
