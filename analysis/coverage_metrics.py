"""Compute H1 AUC and H2 drift-regret metrics from the per-step traces.

The metric definitions follow docs/analysis_plan.md:

- H1: AUC of coverage_true on [0, T], with C(0)=0, trapezoidal integration,
  divided by T. T in {6000, 10000}.
- H2: (1/T) * integral_0^T [C_perfect(t) - C_drift(t)] dt with T=10000.
  A perfect run that stops at 100% is extended as C_perfect=100 to T.

The source tables below make the bias extension explicit. They also include a
`bias_cap_main_B` block so the exact same code can reproduce the original
bias_cap metrics from main_B and validate against the existing CSVs.

Usage:
  python analysis/coverage_metrics.py \
      --campaign bias_core \
      --auc-out results/metrics/auc_coverage_bias.csv \
      --regret-out results/metrics/drift_regret_bias.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_ROOT = ROOT / "results" / "localization" / "campaign"
CONDITIONS = ["dense", "sparse", "dead"]
H1_HORIZONS = [6000, 10000]
H2_HORIZON = 10000

BIAS_CORE = {
    "seed_start": 0,
    "seed_end": 29,
    "policies": {
        "Chao-U@bias": {
            "perfect": ("controls_perfect",
                        "raw_comm_limited@loc_perfect__Chao-U@bias"),
            "dense": ("controls_dense",
                      "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
            "sparse": ("controls_sparse",
                       "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
            "dead": ("controls_dead",
                     "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
        },
        "Frontier": {
            "perfect": ("controls_perfect",
                        "raw_comm_limited@loc_perfect__Frontier"),
            "dense": ("main_B",
                      "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Frontier"),
            "sparse": ("controls_sparse",
                       "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Frontier"),
            "dead": ("main_B",
                     "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Frontier"),
        },
    },
}

BIAS_P30 = {
    "seed_start": 30,
    "seed_end": 59,
    "policies": {
        "Chao-U@bias": {
            "perfect": ("p30_perfect",
                        "raw_comm_limited@loc_perfect__Chao-U@bias"),
            "dense": ("p30_dense",
                      "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
            "sparse": ("p30_sparse",
                       "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
            "dead": ("p30_dead",
                     "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
        },
        "Frontier": {
            "perfect": ("p30_perfect",
                        "raw_comm_limited@loc_perfect__Frontier"),
            "dense": ("p30_dense",
                      "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Frontier"),
            "sparse": ("p30_sparse",
                       "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Frontier"),
            "dead": ("p30_dead",
                     "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Frontier"),
        },
    },
}

BIAS_CAP_MAIN_B = {
    "seed_start": 0,
    "seed_end": 29,
    "policies": {
        "Chao-U@bias_cap": {
            "perfect": ("main_B",
                        "raw_comm_limited@loc_perfect__Chao-U@bias_cap"),
            "dense": ("main_B",
                      "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias_cap"),
            "sparse": ("main_B",
                       "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias_cap"),
            "dead": ("main_B",
                     "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias_cap"),
        },
        "Frontier": {
            "perfect": ("main_B",
                        "raw_comm_limited@loc_perfect__Frontier"),
            "dense": ("main_B",
                      "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Frontier"),
            "sparse": ("main_B",
                       "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Frontier"),
            "dead": ("main_B",
                     "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Frontier"),
        },
    },
}

CAMPAIGNS = {
    "bias_core": BIAS_CORE,
    "bias_p30": BIAS_P30,
    "bias_cap_main_B": BIAS_CAP_MAIN_B,
}


def trace_path(campaign_dir: str, trace_name: str, seed: int) -> Path:
    return CAMPAIGN_ROOT / campaign_dir / "traces" / trace_name / (
        f"run_{seed:02d}.csv"
    )


def read_coverage(path: Path, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, usecols=["macro_step", "coverage_true"])
    if frame.empty:
        raise ValueError(f"empty trace: {path}")
    if frame[["macro_step", "coverage_true"]].isna().any().any():
        raise ValueError(f"NaN in trace: {path}")
    frame["macro_step"] = frame["macro_step"].astype(int)
    grouped = frame.groupby("macro_step", sort=True)["coverage_true"].agg(
        ["first", "nunique"]
    )
    if int(grouped["nunique"].max()) != 1:
        raise ValueError(
            f"coverage_true varies across agents in {path}"
        )
    steps = grouped.index.to_numpy(dtype=float)
    coverage = grouped["first"].to_numpy(dtype=float)
    if steps[0] != 1.0:
        raise ValueError(f"{path}: first macro_step is {steps[0]}, not 1")
    if not np.all(np.diff(steps) == 1.0):
        raise ValueError(f"{path}: macro_step is not contiguous")
    if not np.all(np.isfinite(coverage)):
        raise ValueError(f"{path}: non-finite coverage")
    if coverage.min() < 0.0 or coverage.max() > 100.0:
        raise ValueError(f"{path}: coverage outside [0, 100]")
    return steps, coverage


def auc_coverage(steps: np.ndarray, coverage: np.ndarray, horizon: int) -> float:
    if steps[-1] < horizon:
        raise ValueError(
            f"trace ends at {steps[-1]} before H1 horizon {horizon}"
        )
    mask = steps <= horizon
    x = np.concatenate(([0.0], steps[mask]))
    y = np.concatenate(([0.0], coverage[mask]))
    return float(np.trapezoid(y, x) / horizon)


def drift_regret(perfect_steps: np.ndarray, perfect_coverage: np.ndarray,
                 drift_steps: np.ndarray, drift_coverage: np.ndarray,
                 horizon: int = H2_HORIZON) -> float:
    if drift_steps[-1] < horizon:
        raise ValueError(
            f"drift trace ends at {drift_steps[-1]} before {horizon}"
        )
    if perfect_steps[-1] < horizon:
        if perfect_coverage[-1] < 100.0 - 1e-9:
            raise ValueError(
                f"perfect trace stops early at {perfect_coverage[-1]}, "
                "not 100%"
            )
        px = np.concatenate(([0.0], perfect_steps, [float(horizon)]))
        py = np.concatenate(([0.0], perfect_coverage, [100.0]))
    else:
        mask = perfect_steps <= horizon
        px = np.concatenate(([0.0], perfect_steps[mask]))
        py = np.concatenate(([0.0], perfect_coverage[mask]))
    mask_d = drift_steps <= horizon
    dx = np.concatenate(([0.0], drift_steps[mask_d]))
    dy = np.concatenate(([0.0], drift_coverage[mask_d]))
    x = np.unique(np.concatenate((px, dx)))
    yp = np.interp(x, px, py)
    yd = np.interp(x, dx, dy)
    return float(np.trapezoid(yp - yd, x) / horizon)


def write_auc(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["policy", "condition", "T", "seed", "auc"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row, "auc": f"{row['auc']:.10f}",
            })


def write_regret(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["policy", "condition", "seed", "regret"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row, "regret": f"{row['regret']:.11f}",
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign", choices=sorted(CAMPAIGNS), required=True
    )
    parser.add_argument("--auc-out", required=True)
    parser.add_argument("--regret-out", required=True)
    args = parser.parse_args()

    spec = CAMPAIGNS[args.campaign]
    seeds = list(range(spec["seed_start"], spec["seed_end"] + 1))
    policies = list(spec["policies"])
    if len(policies) != 2:
        raise ValueError("expected exactly two policies")

    series: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for policy in policies:
        for condition in ["perfect"] + CONDITIONS:
            campaign_dir, trace_name = spec["policies"][policy][condition]
            for seed in seeds:
                path = trace_path(campaign_dir, trace_name, seed)
                series[(policy, condition, seed)] = read_coverage(
                    path, seed
                )
        print(f"read {policy}: {(len(CONDITIONS) + 1) * len(seeds)} traces")

    auc_rows = []
    for policy in policies:
        for condition in CONDITIONS:
            for horizon in H1_HORIZONS:
                for seed in seeds:
                    steps, coverage = series[(policy, condition, seed)]
                    auc_rows.append({
                        "policy": policy,
                        "condition": condition,
                        "T": horizon,
                        "seed": seed,
                        "auc": auc_coverage(steps, coverage, horizon),
                    })

    regret_rows = []
    for policy in policies:
        for condition in CONDITIONS:
            for seed in seeds:
                p_steps, p_cov = series[(policy, "perfect", seed)]
                d_steps, d_cov = series[(policy, condition, seed)]
                regret_rows.append({
                    "policy": policy,
                    "condition": condition,
                    "seed": seed,
                    "regret": drift_regret(
                        p_steps, p_cov, d_steps, d_cov
                    ),
                })

    write_auc(Path(args.auc_out), auc_rows)
    write_regret(Path(args.regret_out), regret_rows)
    print(
        f"Wrote {len(auc_rows)} AUC rows -> {args.auc_out}\n"
        f"Wrote {len(regret_rows)} regret rows -> {args.regret_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
