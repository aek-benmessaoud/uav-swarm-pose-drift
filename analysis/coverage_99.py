"""Count runs reaching 99% true coverage at epsilon=1% (bias core, seeds 0-29).

Definition is the one used by `analysis/threshold_crossover.py`:

    reached_99 = final_coverage_true >= 99.0 - 1e-9

The bias core matrix uses `Chao-U@bias` from the `controls_*` folders and
`Frontier` from `main_B` (dense/dead) and `controls_sparse` (sparse).  This is
the same source mapping as `analysis/coverage_metrics.py`.

No simulations are run; this reads the existing raw campaign CSVs only.

Usage:
  python analysis/coverage_99.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_ROOT = ROOT / "results" / "localization" / "campaign"
OUT_DIR = ROOT / "results" / "metrics"
THRESHOLD = 99.0
TOL = 1e-9
CONDITIONS = ["dense", "sparse", "dead"]

BIAS_CORE = {
    "Chao-U@bias": {
        "dense": ("controls_dense",
                  "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
        "sparse": ("controls_sparse",
                   "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
        "dead": ("controls_dead",
                 "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias"),
    },
    "Frontier": {
        "dense": ("main_B",
                  "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Frontier"),
        "sparse": ("controls_sparse",
                   "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Frontier"),
        "dead": ("main_B",
                 "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Frontier"),
    },
}

BIAS_CAP_VALIDATION = {
    "dense": ("main_B",
              "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias_cap"),
    "sparse": ("main_B",
               "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias_cap"),
    "dead": ("main_B",
             "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias_cap"),
}


def load_runs(folder: str, stem: str) -> list[dict[str, str]]:
    path = CAMPAIGN_ROOT / folder / f"{stem}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    runs = sorted(int(row["run"]) for row in rows)
    if runs != list(range(30)):
        raise ValueError(f"{path}: expected runs 0-29, found {runs}")
    if any(row["chao_version"] not in ("bias", "bias_cap", "") for row in rows):
        raise ValueError(f"{path}: unexpected chao_version")
    return sorted(rows, key=lambda row: int(row["run"]))


def reached(row: dict[str, str]) -> bool:
    return float(row["final_coverage_true"]) >= THRESHOLD - TOL


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    per_run_rows = []

    for policy, conditions in BIAS_CORE.items():
        for condition in CONDITIONS:
            folder, stem = conditions[condition]
            rows = load_runs(folder, stem)
            n_reached = sum(reached(row) for row in rows)
            summary_rows.append({
                "condition": condition,
                "policy": policy,
                "n_reached_99": n_reached,
                "n_total": len(rows),
                "threshold_pct": "99.0",
                "definition": "final_coverage_true >= 99.0 - 1e-9",
                "source": f"{folder}/{stem}.csv",
            })
            for row in rows:
                per_run_rows.append({
                    "condition": condition,
                    "policy": policy,
                    "seed": int(row["run"]),
                    "final_coverage_true": row["final_coverage_true"],
                    "reached_99": int(reached(row)),
                    "source": f"{folder}/{stem}.csv",
                })

    # Same rule applied to the original bias_cap table should reproduce
    # 16/17/19 and thus validate the implementation.
    validation = []
    for condition in CONDITIONS:
        folder, stem = BIAS_CAP_VALIDATION[condition]
        rows = load_runs(folder, stem)
        validation.append(sum(reached(row) for row in rows))

    with (OUT_DIR / "coverage_99_bias.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "condition", "policy", "n_reached_99", "n_total",
            "threshold_pct", "definition", "source",
        ])
        writer.writeheader()
        writer.writerows(summary_rows)

    with (OUT_DIR / "coverage_99_bias_per_run.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "condition", "policy", "seed", "final_coverage_true",
            "reached_99", "source",
        ])
        writer.writeheader()
        writer.writerows(per_run_rows)

    print("condition,policy,n_reached_99/n_total")
    for row in summary_rows:
        print(f"{row['condition']},{row['policy']},"
              f"{row['n_reached_99']}/{row['n_total']}")
    print("bias_cap validation (expected 16/17/19):", "/".join(map(str, validation)))


if __name__ == "__main__":
    main()
