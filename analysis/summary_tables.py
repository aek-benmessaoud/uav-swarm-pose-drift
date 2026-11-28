"""Summary tables for Chao-U@bias versus Frontier (seed blocks 0-29, 30-59, pooled).

Reads the per-run campaign CSVs only; no simulation is run. Writes to
results/summary/:

    sources.csv                       source CSV and SHA256 of every cell
    perfect_localization.csv          perfect-localization control
    ekf_conditions.csv                t90/t95/t99, P(reach 99 %), final coverage
    speed_ratios.csv                  paired t90 ratios with bootstrap bound
    coverage_ceilings.csv             P(reach theta) for theta = 90..99
    mcnemar_reach99.csv               exact McNemar on reaching 99 %
    naive_fusion_dense.csv            naive range fusion, dense, per run
    anees_by_epsilon.csv              ANEES and NEES tails per cell
    frontier_utility_vs_frontier.csv  information-gain frontier vs Frontier
    summary.json, MANIFEST.txt

A cell that cannot be computed is written as NA. A threshold is reached when
the recorded step is strictly below MAX_STEPS (10 000); P(reach 99 %) is
computed from final_coverage_true.

Usage:
    python analysis/summary_tables.py
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary"
CAMPAIGN = ROOT / "results" / "localization" / "campaign"

MAX_STEPS = 10_000.0
COV_TOL = 1e-9
BOOT_SEED = 20261025
BOOT_N = 10_000

POLICY_CHAO = "Chao-U@bias"
POLICY_FRONTIER = "Frontier"
CONDITIONS_EKF = ("dense", "sparse", "dead")
BLOCKS = ("0-29", "30-59", "pooled")

EKFTAG = {
    "dense": "ekf_dense@eps1pct_V2@filter-ci@range5m",
    "sparse": "ekf_sparse@eps1pct_V2@filter-ci@range5m",
    "dead": "ekf_dead@eps1pct_V2@filter-ci@range5m",
    "perfect": "loc_perfect",
}

# (policy, condition) -> {block: (directory, source_note)}
SOURCE = {
    (POLICY_CHAO, "perfect"): {
        "0-29": ("controls_perfect", "controls_perfect"),
        "30-59": ("p30_perfect", "p30_perfect"),
    },
    (POLICY_FRONTIER, "perfect"): {
        "0-29": ("controls_perfect", "controls_perfect"),
        "30-59": ("p30_perfect", "p30_perfect"),
    },
    (POLICY_CHAO, "dense"): {
        "0-29": ("controls_dense", "controls_dense"),
        "30-59": ("p30_dense", "p30_dense"),
    },
    (POLICY_FRONTIER, "dense"): {
        "0-29": ("main_B", "main_B (controls_dense has no Frontier)"),
        "30-59": ("p30_dense", "p30_dense"),
    },
    (POLICY_CHAO, "sparse"): {
        "0-29": ("controls_sparse", "controls_sparse"),
        "30-59": ("p30_sparse", "p30_sparse"),
    },
    (POLICY_FRONTIER, "sparse"): {
        "0-29": ("controls_sparse", "controls_sparse"),
        "30-59": ("p30_sparse", "p30_sparse"),
    },
    (POLICY_CHAO, "dead"): {
        "0-29": ("controls_dead", "controls_dead"),
        "30-59": ("p30_dead", "p30_dead"),
    },
    (POLICY_FRONTIER, "dead"): {
        "0-29": ("main_B", "main_B (controls_dead has no Frontier)"),
        "30-59": ("p30_dead", "p30_dead"),
    },
}

REQUIRED = (
    "run",
    "steps_90",
    "steps_95",
    "steps_99",
    "final_coverage_true",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_path(directory: str, condition: str, policy: str) -> Path:
    return CAMPAIGN / directory / f"raw_comm_limited@{EKFTAG[condition]}__{policy}.csv"


def load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise KeyError(f"{path.name}: missing columns {missing}")
    for column in frame.columns:
        if column in {"run", "env_seed"} or column.startswith("steps_"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["run"] = frame["run"].astype(int)
    return frame


def frame_for(policy: str, condition: str, block: str) -> pd.DataFrame:
    if block == "pooled":
        frames = [
            load(raw_path(SOURCE[(policy, condition)][part][0], condition, policy))
            for part in ("0-29", "30-59")
        ]
        frame = pd.concat(frames, ignore_index=True)
    else:
        frame = load(raw_path(SOURCE[(policy, condition)][block][0], condition, policy))
    if frame["run"].duplicated().any():
        raise ValueError(f"duplicate seeds in {policy}/{condition}/{block}")
    return frame.sort_values("run").reset_index(drop=True)


def median_or_nan(values: pd.Series) -> float:
    values = values.dropna()
    return float(values.median()) if len(values) else float("nan")


def quantile_or_nan(values: pd.Series, q: float) -> float:
    values = values.dropna()
    return float(values.quantile(q)) if len(values) else float("nan")


def uncensored(frame: pd.DataFrame, threshold: int) -> pd.Series:
    return frame[f"steps_{threshold}"].where(frame[f"steps_{threshold}"] < MAX_STEPS)


def reach_fraction(frame: pd.DataFrame, threshold: int) -> float:
    coverage = pd.to_numeric(frame["final_coverage_true"], errors="coerce")
    if coverage.notna().sum() == 0:
        return float("nan")
    return float((coverage >= threshold - COV_TOL).sum()) / len(frame)


def bootstrap_median_upper(values: np.ndarray, level: float = 0.95) -> float:
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size == 0:
        return float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.choice(values, size=(BOOT_N, values.size), replace=True)
    medians = np.median(draws, axis=1)
    return float(np.quantile(medians, level))


# --------------------------------------------------------------------------
# source map
# --------------------------------------------------------------------------
def block_a0() -> pd.DataFrame:
    rows = []
    for policy in (POLICY_CHAO, POLICY_FRONTIER):
        for condition in ("perfect",) + CONDITIONS_EKF:
            for block in ("0-29", "30-59"):
                directory, note = SOURCE[(policy, condition)][block]
                path = raw_path(directory, condition, policy)
                frame = load(path)
                rows.append(
                    {
                        "policy": policy,
                        "condition": condition,
                        "epsilon": "perfect" if condition == "perfect" else "1%",
                        "block": block,
                        "n_rows": len(frame),
                        "seed_min": int(frame["run"].min()),
                        "seed_max": int(frame["run"].max()),
                        "source_dir": directory,
                        "source_file": str(path.relative_to(ROOT)),
                        "source_note": note,
                        "sha256": sha256(path),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# perfect control
# --------------------------------------------------------------------------
def block_a1() -> pd.DataFrame:
    rows = []
    for block in BLOCKS:
        for policy in (POLICY_CHAO, POLICY_FRONTIER):
            frame = frame_for(policy, "perfect", block)
            coverage = pd.to_numeric(frame["final_coverage_true"], errors="coerce")
            rows.append(
                {
                    "block": block,
                    "policy": policy,
                    "n": len(frame),
                    "t90_median": median_or_nan(uncensored(frame, 90)),
                    "t95_median": median_or_nan(uncensored(frame, 95)),
                    "t99_median": median_or_nan(uncensored(frame, 99)),
                    "n_censored_90": int((frame["steps_90"] >= MAX_STEPS).sum()),
                    "n_censored_95": int((frame["steps_95"] >= MAX_STEPS).sum()),
                    "n_censored_99": int((frame["steps_99"] >= MAX_STEPS).sum()),
                    "final_coverage_median": float(coverage.median()),
                    "final_coverage_min": float(coverage.min()),
                    "final_coverage_max": float(coverage.max()),
                    "p_reach_99": reach_fraction(frame, 99),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# EKF conditions, epsilon = 1%
# --------------------------------------------------------------------------
def block_a2() -> pd.DataFrame:
    rows = []
    for block in BLOCKS:
        for condition in CONDITIONS_EKF:
            for policy in (POLICY_CHAO, POLICY_FRONTIER):
                frame = frame_for(policy, condition, block)
                coverage = pd.to_numeric(frame["final_coverage_true"], errors="coerce")
                rows.append(
                    {
                        "block": block,
                        "condition": condition,
                        "epsilon": "1%",
                        "policy": policy,
                        "n": len(frame),
                        "t90_median": median_or_nan(uncensored(frame, 90)),
                        "t95_median": median_or_nan(uncensored(frame, 95)),
                        "t99_median": median_or_nan(uncensored(frame, 99)),
                        "n_censored_90": int((frame["steps_90"] >= MAX_STEPS).sum()),
                        "n_censored_95": int((frame["steps_95"] >= MAX_STEPS).sum()),
                        "n_censored_99": int((frame["steps_99"] >= MAX_STEPS).sum()),
                        "p_reach_99": reach_fraction(frame, 99),
                        "n_reach_99": int(
                            (coverage >= 99 - COV_TOL).sum()
                        ),
                        "final_coverage_median": float(coverage.median()),
                        "final_coverage_min": float(coverage.min()),
                        "final_coverage_max": float(coverage.max()),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# ratio t90(EKF) / t90(perfect), paired by seed inside each block
# --------------------------------------------------------------------------
def block_a3() -> pd.DataFrame:
    rows = []
    for block in BLOCKS:
        for policy in (POLICY_CHAO, POLICY_FRONTIER):
            perfect = frame_for(policy, "perfect", block)[["run", "steps_90"]]
            perfect = perfect.rename(columns={"steps_90": "t90_perfect"})
            for condition in CONDITIONS_EKF:
                ekf = frame_for(policy, condition, block)[["run", "steps_90"]]
                ekf = ekf.rename(columns={"steps_90": "t90_ekf"})
                joined = perfect.merge(ekf, on="run", how="inner")
                if len(joined) == 0:
                    continue
                ratio = (joined["t90_ekf"] / joined["t90_perfect"]).replace(
                    [np.inf, -np.inf], np.nan
                )
                upper = bootstrap_median_upper(ratio.to_numpy())
                rows.append(
                    {
                        "block": block,
                        "policy": policy,
                        "condition": condition,
                        "epsilon": "1%",
                        "n_pairs": len(joined),
                        "median_t90_ekf": float(joined["t90_ekf"].median()),
                        "median_t90_perfect": float(joined["t90_perfect"].median()),
                        "median_ratio": float(ratio.median()),
                        "ratio_q25": quantile_or_nan(ratio, 0.25),
                        "ratio_q75": quantile_or_nan(ratio, 0.75),
                        "ratio_boot_ub95": upper,
                        "passes_1p5_noninferiority": bool(
                            np.isfinite(upper) and upper <= 1.5
                        ),
                        "n_censored_ekf_90": int((joined["t90_ekf"] >= MAX_STEPS).sum()),
                        "n_censored_perfect_90": int(
                            (joined["t90_perfect"] >= MAX_STEPS).sum()
                        ),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# threshold ceilings
# --------------------------------------------------------------------------
def block_a4() -> pd.DataFrame:
    rows = []
    for block in BLOCKS:
        for condition in ("perfect",) + CONDITIONS_EKF:
            for policy in (POLICY_CHAO, POLICY_FRONTIER):
                frame = frame_for(policy, condition, block)
                p_reach = {
                    theta: reach_fraction(frame, theta) for theta in range(90, 100)
                }
                full = [theta for theta, p in p_reach.items() if p >= 1.0 - 1e-12]
                failing = [theta for theta, p in p_reach.items() if p < 1.0 - 1e-12]
                theta_full = max(full) if full else float("nan")
                theta_fail = min(failing) if failing else float("nan")
                window = (
                    f"[{theta_full:g},{theta_fail:g}]"
                    if np.isfinite(theta_full) and np.isfinite(theta_fail)
                    else (f"[{theta_full:g},>99]" if np.isfinite(theta_full) else "NA")
                )
                rows.append(
                    {
                        "block": block,
                        "condition": condition,
                        "epsilon": "perfect" if condition == "perfect" else "1%",
                        "policy": policy,
                        "n": len(frame),
                        "theta_full_ceiling": theta_full,
                        "theta_first_fail": theta_fail,
                        "ceiling_window": window,
                        "p_reach_90": p_reach[90],
                        "p_reach_95": p_reach[95],
                        "p_reach_99": p_reach[99],
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# McNemar on 99% reach
# --------------------------------------------------------------------------
def block_a6() -> pd.DataFrame:
    rows = []
    for block in BLOCKS:
        for condition in CONDITIONS_EKF:
            chao = frame_for(POLICY_CHAO, condition, block)
            frontier = frame_for(POLICY_FRONTIER, condition, block)
            joined = chao[["run", "final_coverage_true"]].merge(
                frontier[["run", "final_coverage_true"]],
                on="run",
                suffixes=("_chao", "_frontier"),
                how="inner",
            )
            chao_ok = joined["final_coverage_true_chao"] >= 99 - COV_TOL
            frontier_ok = joined["final_coverage_true_frontier"] >= 99 - COV_TOL
            b = int((chao_ok & ~frontier_ok).sum())
            c = int((~chao_ok & frontier_ok).sum())
            n_pairs = len(joined)
            p = (
                float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
                if b + c > 0
                else 1.0
            )
            rows.append(
                {
                    "block": block,
                    "condition": condition,
                    "epsilon": "1%",
                    "n_pairs": n_pairs,
                    "n_chao_reach_99": int(chao_ok.sum()),
                    "n_frontier_reach_99": int(frontier_ok.sum()),
                    "b_chao_only": b,
                    "c_frontier_only": c,
                    "concordant_both": int((chao_ok & frontier_ok).sum()),
                    "concordant_neither": int((~chao_ok & ~frontier_ok).sum()),
                    "mcnemar_exact_p": p,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# naive fusion
# --------------------------------------------------------------------------
def block_b() -> tuple[pd.DataFrame, dict]:
    naive_raw = (
        ROOT
        / "results/localization/filter_ablation/naive_dense"
        / "raw_comm_limited@ekf_dense@eps1pct_V2@filter-naive@range5m__Chao-U@bias.csv"
    )
    frame = load(naive_raw)
    ablation = pd.DataFrame(
        {
            "run_id": frame["run"].astype(int),
            "seed": frame["run"].astype(int),
            "t90": pd.to_numeric(frame["steps_90"], errors="coerce"),
            "final_coverage_true": pd.to_numeric(
                frame["final_coverage_true"], errors="coerce"
            ),
            "anees_mean": pd.to_numeric(frame["anees_mean"], errors="coerce"),
            "anees_median": pd.to_numeric(frame["anees_median"], errors="coerce"),
            "nees_gt_chi2_99_frac": pd.to_numeric(
                frame["nees_gt_chi2_99_frac"], errors="coerce"
            ),
            "censored": frame["censored"].astype(str).str.lower().eq("true").astype(int),
            "rmse_xy_m_final": pd.to_numeric(
                frame["rmse_xy_m_final"], errors="coerce"
            ),
        }
    ).sort_values("seed").reset_index(drop=True)

    config_columns = [
        "loc_error_epsilon",
        "map_obstacle_rule",
        "range_measurement_range_m",
        "loc_condition",
        "chao_version",
        "sigma_p_m",
        "sigma_psi_rad",
    ]
    fingerprint = {
        column: sorted({str(v) for v in frame[column].astype(str)})
        for column in config_columns
        if column in frame.columns
    }
    summary = {
        "source_file": str(naive_raw.relative_to(ROOT)),
        "sha256": sha256(naive_raw),
        "n_rows": int(len(frame)),
        "n_distinct_seeds": int(frame["run"].nunique()),
        "seed_min": int(frame["run"].min()),
        "seed_max": int(frame["run"].max()),
        "n_censored": int(ablation["censored"].sum()),
        "n_reaching_90": int((ablation["final_coverage_true"] >= 90 - COV_TOL).sum()),
        "anees_median_of_run_medians": float(ablation["anees_median"].median()),
        "anees_median_min": float(ablation["anees_median"].min()),
        "anees_median_max": float(ablation["anees_median"].max()),
        "anees_mean_median_of_run_means": float(ablation["anees_mean"].median()),
        "final_coverage_min": float(ablation["final_coverage_true"].min()),
        "final_coverage_median": float(ablation["final_coverage_true"].median()),
        "final_coverage_max": float(ablation["final_coverage_true"].max()),
        "censored_runs": [
            {
                "run": int(row.run_id),
                "final_coverage_true": float(row.final_coverage_true),
            }
            for row in ablation[ablation["censored"] == 1].itertuples()
        ],
        "config_fingerprint": fingerprint,
        "config_homogeneous": all(len(v) == 1 for v in fingerprint.values()),
    }
    return ablation, summary


# --------------------------------------------------------------------------
# ANEES at epsilon = 0.5% and 3%
# --------------------------------------------------------------------------
def block_d() -> tuple[pd.DataFrame, list[str]]:
    rows = []
    missing = []
    for epsilon, directory, tag in (
        ("0.5%", "sensitivity_0p5", "eps0.5pct"),
        ("3%", "sensitivity_3", "eps3pct"),
    ):
        for condition in CONDITIONS_EKF:
            for policy in (POLICY_CHAO, POLICY_FRONTIER):
                name = (
                    f"raw_comm_limited@ekf_{condition}@{tag}_V2@filter-ci"
                    f"@range5m__{policy}.csv"
                )
                path = CAMPAIGN / directory / name
                if not path.exists():
                    missing.append(str(path.relative_to(ROOT)))
                    continue
                frame = load(path)
                anees_mean = pd.to_numeric(frame["anees_mean"], errors="coerce")
                anees_median = pd.to_numeric(frame["anees_median"], errors="coerce")
                exceed = pd.to_numeric(
                    frame["nees_gt_chi2_99_frac"], errors="coerce"
                )
                rows.append(
                    {
                        "policy": policy,
                        "condition": condition,
                        "epsilon": epsilon,
                        "n_runs": len(frame),
                        "anees_mean": float(anees_mean.mean()),
                        "anees_median": float(anees_median.median()),
                        "nees_gt_chi2_99_frac_mean": float(exceed.mean()),
                        "nees_gt_chi2_99_frac_median": float(exceed.median()),
                        "n_missing_anees": int(anees_mean.isna().sum()),
                        "source_file": str(path.relative_to(ROOT)),
                    }
                )
    return pd.DataFrame(rows), missing


# --------------------------------------------------------------------------
# Frontier-Utility vs Frontier
# --------------------------------------------------------------------------
def block_e() -> tuple[pd.DataFrame, dict]:
    frontier_ref = {
        ("dense", "1%"): CAMPAIGN / "main_B" / (
            "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Frontier.csv"
        ),
        ("sparse", "1%"): CAMPAIGN / "controls_sparse" / (
            "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Frontier.csv"
        ),
        ("dead", "1%"): CAMPAIGN / "main_B" / (
            "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Frontier.csv"
        ),
        ("dense", "3%"): CAMPAIGN / "sensitivity_3" / (
            "raw_comm_limited@ekf_dense@eps3pct_V2@filter-ci@range5m__Frontier.csv"
        ),
        ("sparse", "3%"): CAMPAIGN / "sensitivity_3" / (
            "raw_comm_limited@ekf_sparse@eps3pct_V2@filter-ci@range5m__Frontier.csv"
        ),
        ("dead", "3%"): CAMPAIGN / "sensitivity_3" / (
            "raw_comm_limited@ekf_dead@eps3pct_V2@filter-ci@range5m__Frontier.csv"
        ),
    }
    utility_dir = {
        ("dense", "1%"): "ekf_dense/raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci__Frontier-Utility.csv",
        ("sparse", "1%"): "ekf_sparse/raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci__Frontier-Utility.csv",
        ("dead", "1%"): "ekf_dead/raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci__Frontier-Utility.csv",
        ("dense", "3%"): "ekf_dense/raw_comm_limited@ekf_dense@eps3pct_V2@filter-ci__Frontier-Utility.csv",
        ("sparse", "3%"): "ekf_sparse/raw_comm_limited@ekf_sparse@eps3pct_V2@filter-ci__Frontier-Utility.csv",
        ("dead", "3%"): "ekf_dead/raw_comm_limited@ekf_dead@eps3pct_V2@filter-ci__Frontier-Utility.csv",
    }
    rows = []
    detail = {}
    for (condition, epsilon), frontier_path in frontier_ref.items():
        utility_path = ROOT / "results" / "localization" / "frontier_utility" / utility_dir[(condition, epsilon)]
        frontier = load(frontier_path)[["run", "steps_90", "final_coverage_true"]]
        utility = load(utility_path)[["run", "steps_90", "final_coverage_true"]]
        joined = frontier.merge(
            utility, on="run", suffixes=("_frontier", "_utility"), how="inner"
        ).sort_values("run")
        both_uncensored = (
            (joined["steps_90_frontier"] < MAX_STEPS)
            & (joined["steps_90_utility"] < MAX_STEPS)
        )
        subset = joined.loc[both_uncensored]
        if len(subset) >= 2 and not (subset["steps_90_frontier"] == subset["steps_90_utility"]).all():
            p_value = float(
                wilcoxon(
                    subset["steps_90_utility"],
                    subset["steps_90_frontier"],
                    zero_method="wilcox",
                    alternative="two-sided",
                ).pvalue
            )
        else:
            p_value = float("nan")
        med_frontier = float(joined["steps_90_frontier"].median())
        med_utility = float(joined["steps_90_utility"].median())
        delta_pct = (med_utility - med_frontier) / med_frontier * 100.0
        rows.append(
            {
                "condition": condition,
                "epsilon": epsilon,
                "median_t90_frontier": med_frontier,
                "median_t90_frontier_utility": med_utility,
                "delta_pct": delta_pct,
                "direction": (
                    "faster" if delta_pct < -1e-9 else ("slower" if delta_pct > 1e-9 else "equal")
                ),
                "wilcoxon_p": p_value,
                "n_pairs": len(joined),
                "n_pairs_uncensored": int(both_uncensored.sum()),
                "n_censored_frontier_90": int(
                    (joined["steps_90_frontier"] >= MAX_STEPS).sum()
                ),
                "n_censored_utility_90": int(
                    (joined["steps_90_utility"] >= MAX_STEPS).sum()
                ),
                "frontier_source": str(frontier_path.relative_to(ROOT)),
                "utility_source": str(utility_path.relative_to(ROOT)),
            }
        )
        detail[f"{condition}@{epsilon}"] = {
            "median_frontier": med_frontier,
            "median_utility": med_utility,
            "delta_pct": delta_pct,
            "wilcoxon_p": p_value,
            "n_pairs": len(joined),
        }
    return pd.DataFrame(rows), detail


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, pd.DataFrame] = {}
    outputs["sources.csv"] = block_a0()
    outputs["perfect_localization.csv"] = block_a1()
    outputs["ekf_conditions.csv"] = block_a2()
    outputs["speed_ratios.csv"] = block_a3()
    outputs["coverage_ceilings.csv"] = block_a4()
    outputs["mcnemar_reach99.csv"] = block_a6()
    naive_ablation, naive_summary = block_b()
    outputs["naive_fusion_dense.csv"] = naive_ablation
    anees, anees_missing = block_d()
    outputs["anees_by_epsilon.csv"] = anees
    reconciliation, reconciliation_detail = block_e()
    outputs["frontier_utility_vs_frontier.csv"] = reconciliation

    for name, frame in outputs.items():
        frame.to_csv(OUT / name, index=False, float_format="%.12g")

    # Sanity: the 0-29 block must reproduce coverage_99_bias.csv.
    reference = pd.read_csv(ROOT / "results/metrics/coverage_99_bias.csv")
    sanity = []
    a2 = outputs["ekf_conditions.csv"]
    for condition in CONDITIONS_EKF:
        for policy, expected_policy in ((POLICY_CHAO, "Chao-U@bias"), (POLICY_FRONTIER, "Frontier")):
            row = a2[(a2.block == "0-29") & (a2.condition == condition) & (a2.policy == policy)].iloc[0]
            ref = reference[(reference.condition == condition) & (reference.policy == expected_policy)].iloc[0]
            ok = int(row["n_reach_99"]) == int(ref["n_reached_99"])
            sanity.append(
                {
                    "check": f"n_reach_99 {policy} {condition} 0-29",
                    "computed": int(row["n_reach_99"]),
                    "reference": int(ref["n_reached_99"]),
                    "status": "PASS" if ok else "FAIL",
                }
            )

    summary = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "python": __import__("sys").version,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "naive_summary": naive_summary,
        "anees_missing": anees_missing,
        "reconciliation": reconciliation_detail,
        "sanity": sanity,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    notes = {
        "ekf_conditions.csv": "per-block n = 30/30/60; P99 checked against coverage_99_bias.csv",
        "perfect_localization.csv": "3 blocks; perfect has no censoring",
        "speed_ratios.csv": "paired by seed inside each block; bootstrap upper bound (95%, 10k)",
        "coverage_ceilings.csv": "theta 90..99; ceiling = last theta with p_reach == 1.0",
        "mcnemar_reach99.csv": "exact McNemar (binomial, two-sided)",
        "naive_fusion_dense.csv": "30/30 rows; censored = final coverage < 90%",
        "anees_by_epsilon.csv": "aggregated from the anees_* columns",
        "frontier_utility_vs_frontier.csv": "Frontier reference rows joined from the campaign",
        "sources.csv": "source map with per-cell sha256",
    }
    lines = [
        "Summary tables - Chao-U@bias vs Frontier",
        "=" * 60,
        "",
        f"Generated: {summary['generated_utc']}",
        f"Python: {summary['python']}",
        f"pandas {summary['pandas']} / scipy {summary['scipy']}",
        "",
        f"{'file':<38}{'rows':>5}  sha256                                                            note",
    ]
    for name, frame in outputs.items():
        digest = sha256(OUT / name)
        lines.append(f"{name:<38}{len(frame):>5}  {digest}  {notes.get(name, '')}")
    lines += ["", "Sanity checks:"]
    for item in sanity:
        lines.append(
            f"  {item['check']}: computed={item['computed']} reference={item['reference']} -> {item['status']}"
        )
    (OUT / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    failures = [item for item in sanity if item["status"] != "PASS"]
    print(f"written: {len(outputs)} CSVs -> {OUT}")
    for item in sanity:
        print(f"  {item['check']}: {item['computed']} vs {item['reference']} -> {item['status']}")
    print(f"naive: n={naive_summary['n_rows']} censored={naive_summary['n_censored']} "
          f"reach90={naive_summary['n_reaching_90']} "
          f"anees_med_med={naive_summary['anees_median_of_run_medians']:.3f}")
    for key, value in reconciliation_detail.items():
        print(f"  {key}: frontier={value['median_frontier']:.1f} "
              f"utility={value['median_utility']:.1f} "
              f"delta={value['delta_pct']:+.2f}% p={value['wilcoxon_p']:.3g}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
