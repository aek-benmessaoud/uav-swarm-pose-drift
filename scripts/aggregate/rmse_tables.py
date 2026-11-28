"""Per-step fleet RMSE tables of the main campaign, computed from the traces.

Writes:
    results/localization/rmse_series/rmse_xy_by_step.csv          median/IQR per step
    results/localization/rmse_series/rmse_series_per_run.csv.gz   fleet RMSE per run and step
    results/localization/campaign/aggregated/rmse_at_t90_t95_per_run.csv

Requires the per-step traces of results/localization/campaign/main_B/ (not
shipped; regenerate them with scripts/campaign/run_cells.py --batch main).
Fleet RMSE at a step = sqrt(mean over agents of err_xy^2).

Usage:
    python scripts/aggregate/rmse_tables.py
"""

import csv
import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "results" / "localization" / "campaign" / "main_B" / "traces"
SERIES = ROOT / "results" / "localization" / "rmse_series"
AGG = ROOT / "results" / "localization" / "campaign" / "aggregated"
CONDITIONS = [("dense", "ekf_dense"), ("sparse", "ekf_sparse"), ("dead", "ekf_dead")]
METHODS = [("Frontier", "Frontier"), ("Chao-U", "Chao-U@bias_cap")]


def trace_dir(loc, tag):
    return TRACES / f"raw_comm_limited@{loc}@eps1pct_V2@filter-ci@range5m__{tag}"


def fleet_rmse_by_step(run_file):
    step_errs = {}
    with open(run_file, newline="") as stream:
        for row in csv.DictReader(stream):
            step_errs.setdefault(int(row["macro_step"]), []).append(float(row["err_xy_m"]))
    return {st: math.sqrt(sum(e * e for e in errs) / len(errs))
            for st, errs in step_errs.items()}


def main():
    SERIES.mkdir(parents=True, exist_ok=True)
    per_step = {}
    with gzip.open(SERIES / "rmse_series_per_run.csv.gz", "wt", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(["seed", "condition", "method", "step", "rmse_xy_m"])
        for cond, loc in CONDITIONS:
            for meth, tag in METHODS:
                for run in range(30):
                    run_file = trace_dir(loc, tag) / f"run_{run:02d}.csv"
                    if not run_file.exists():
                        continue
                    series = fleet_rmse_by_step(run_file)
                    for st in sorted(series):
                        w.writerow([run * 1000, cond, meth, st, series[st]])
                        per_step.setdefault((cond, meth, st), []).append(series[st])
    with open(SERIES / "rmse_xy_by_step.csv", "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["condition", "method", "step", "t_phys_s", "n_runs",
                    "distance_median_m", "distance_q1_m", "distance_q3_m",
                    "rmse_median_m", "rmse_q1_m", "rmse_q3_m", "rmse_iqr_m"])
        for (cond, meth, st), values in sorted(per_step.items()):
            values = sorted(values)
            med = float(np.median(values))
            q1 = float(np.quantile(values, 0.25))
            q3 = float(np.quantile(values, 0.75))
            dist = float(st)  # one macro-step = 1 m
            w.writerow([cond, meth, st, round(st * 0.2, 1), len(values), dist,
                        dist, dist, med, q1, q3, q3 - q1])

    main_b = pd.read_csv(AGG / "main_B.csv")
    rows = []
    for _, r in main_b.iterrows():
        rec = {"run_id": int(r.run), "seed": int(r.env_seed), "condition": r.condition,
               "method": r.method, "t_90": r.steps_90, "t_95": r.steps_95,
               "rmse_at_t90": float("nan"), "rmse_at_t95": float("nan")}
        tag = "Frontier" if r.method == "Frontier" else "Chao-U@bias_cap"
        run_file = trace_dir("ekf_" + r.condition, tag) / f"run_{int(r.run):02d}.csv"
        if r.condition != "perfect" and run_file.exists():
            d = pd.read_csv(run_file)
            for key, t in (("rmse_at_t90", r.steps_90), ("rmse_at_t95", r.steps_95)):
                if pd.notna(t):
                    g = d[d.macro_step == int(min(t, 10000))]
                    if len(g):
                        rec[key] = float((g.err_xy_m ** 2).mean() ** 0.5)
        rows.append(rec)
    pd.DataFrame(rows).to_csv(AGG / "rmse_at_t90_t95_per_run.csv", index=False)
    print("wrote", SERIES, "and", AGG / "rmse_at_t90_t95_per_run.csv")


if __name__ == "__main__":
    main()
