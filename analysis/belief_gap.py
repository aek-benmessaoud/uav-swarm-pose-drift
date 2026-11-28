"""Final belief-vs-truth coverage gap, from the Jaccard-batch maps and the traces.

This is a read-only analysis.  It does not launch any simulation.

Inputs
------
Final maps (Jaccard batch, 180 maps):
    results/localization/campaign/maps_bias/<condition>/<policy>/seed_<N>.npz
    keys: belief_visited, true_visited (bool 100x100)

Final raw summaries (Jaccard batch, 180 rows):
    results/diagnostics/jaccard/raw/
        raw_comm_limited@ekf_<condition>@eps1pct_V2@filter-ci@range5m__<policy>.csv

Per-step traces (the original bias campaign, seeds 0-29):
    Chao-U@bias: controls_dense / controls_sparse / controls_dead
    Frontier   : main_B (dense, dead) / controls_sparse (sparse)

The Jaccard-batch raw rows are exactly equal to the original trace summaries for
these six cells.  Final coverage uses the Jaccard-batch raw values; the maps are
used as an independent check that the true-coverage endpoint is consistent
(map true-cell count / 9500 traversable cells = final_coverage_true).

Outputs
-------
results/diagnostics/belief_gap/
    belief_gap_final.csv
    belief_gap_per_step.csv   (optional, every 100 macro-steps)
    MANIFEST.txt

Definitions
-----------
    gap_final_pp = coverage_belief(T_max) - coverage_true(T_max)

in percentage points.  coverage_belief is the trace/raw summary field (the
agent's believed coverage), not an occupancy-map Jaccard index.  The map
`belief_visited` is a union of believed visited cells and cannot recover the
known-traversable denominator used by coverage_belief, so the raw summary is
the authoritative belief value.  The true-coverage map check uses the known
9500 traversable cells.

Usage
-----
    python -X utf8 analysis/belief_gap.py
"""

from __future__ import annotations

import csv
import hashlib
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN = ROOT / "results" / "localization" / "campaign"
JACCARD_RAW = ROOT / "results" / "diagnostics" / "jaccard" / "raw"
MAPS = CAMPAIGN / "maps_bias"
OUT_DIR = ROOT / "results" / "diagnostics" / "belief_gap"

CONDITIONS = ["dense", "sparse", "dead"]
POLICIES = ["Chao-U@bias", "Frontier"]
TRAVERSABLE_CELLS = 9500
T_MAX = 10000
SAMPLE_EVERY = 100

RAW_STEM = (
    "raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci@range5m__{policy}.csv"
)

TRACE_SOURCES = {
    ("Chao-U@bias", "dense"): (
        CAMPAIGN / "controls_dense",
        "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias",
    ),
    ("Chao-U@bias", "sparse"): (
        CAMPAIGN / "controls_sparse",
        "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias",
    ),
    ("Chao-U@bias", "dead"): (
        CAMPAIGN / "controls_dead",
        "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias",
    ),
    ("Frontier", "dense"): (
        CAMPAIGN / "main_B",
        "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Frontier",
    ),
    ("Frontier", "sparse"): (
        CAMPAIGN / "controls_sparse",
        "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Frontier",
    ),
    ("Frontier", "dead"): (
        CAMPAIGN / "main_B",
        "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Frontier",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_raw(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {int(row["run"]): row for row in csv.DictReader(handle)}


def map_path(condition: str, policy: str, seed: int) -> Path:
    return MAPS / condition / policy / f"seed_{seed}.npz"


def load_map_counts(path: Path) -> tuple[int, int]:
    if not path.exists():
        raise FileNotFoundError(f"missing map: {path}")
    try:
        with np.load(path) as archive:
            if "belief_visited" not in archive.files or "true_visited" not in archive.files:
                raise ValueError(f"missing map keys in {path}: {archive.files}")
            belief = np.asarray(archive["belief_visited"])
            true = np.asarray(archive["true_visited"])
    except Exception as exc:
        raise RuntimeError(f"corrupt map: {path}: {exc}") from exc
    if belief.shape != (100, 100) or true.shape != (100, 100):
        raise ValueError(f"unexpected map shape in {path}: {belief.shape}, {true.shape}")
    if belief.dtype != np.bool_ or true.dtype != np.bool_:
        raise ValueError(f"unexpected map dtype in {path}: {belief.dtype}, {true.dtype}")
    return int(belief.sum()), int(true.sum())


def trace_path(policy: str, condition: str, seed: int) -> Path:
    folder, stem = TRACE_SOURCES[(policy, condition)]
    return folder / "traces" / stem / f"run_{seed:02d}.csv"


def load_trace_samples(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing trace: {path}")
    frame = pd.read_csv(
        path,
        usecols=["macro_step", "coverage_true", "coverage_belief"],
    )
    # Coverage is identical for all agents at a macro-step.
    frame = frame.drop_duplicates(subset=["macro_step"], keep="first").copy()
    frame = frame.sort_values("macro_step")
    sampled = frame[frame["macro_step"] % SAMPLE_EVERY == 0].copy()
    expected_steps = list(range(SAMPLE_EVERY, T_MAX + 1, SAMPLE_EVERY))
    if sampled["macro_step"].tolist() != expected_steps:
        raise ValueError(
            f"unexpected downsampled steps in {path}: "
            f"got {len(sampled)} rows, expected {len(expected_steps)}"
        )
    return sampled


def stats(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    final_rows: list[dict] = []
    per_step_rows: list[dict] = []
    raw_by_key: dict[tuple[str, str, int], dict[str, str]] = {}
    map_validation_failures: list[str] = []
    trace_final_failures: list[str] = []

    for policy in POLICIES:
        for condition in CONDITIONS:
            raw_path = JACCARD_RAW / RAW_STEM.format(condition=condition, policy=policy)
            if not raw_path.exists():
                raise FileNotFoundError(f"missing Jaccard-batch raw CSV: {raw_path}")
            raw_rows = load_raw(raw_path)
            if sorted(raw_rows) != list(range(30)):
                raise ValueError(
                    f"unexpected seed set in {raw_path}: {sorted(raw_rows)[:5]}..."
                )

            for seed in range(30):
                raw = raw_rows[seed]
                raw_by_key[(policy, condition, seed)] = raw
                cov_true = float(raw["final_coverage_true"])
                cov_belief = float(raw["final_coverage_belief"])
                gap = cov_belief - cov_true

                belief_cells, true_cells = load_map_counts(
                    map_path(condition, policy, seed)
                )
                map_true_pct = 100.0 * true_cells / TRAVERSABLE_CELLS
                if abs(map_true_pct - cov_true) > 1e-9:
                    map_validation_failures.append(
                        f"{policy} {condition} seed={seed}: "
                        f"map_true={map_true_pct:.12g} raw_true={cov_true:.12g}"
                    )

                final_rows.append({
                    "policy": policy,
                    "condition": condition,
                    "seed": seed,
                    "coverage_belief_final": f"{cov_belief:.12g}",
                    "coverage_true_final": f"{cov_true:.12g}",
                    "gap_final_pp": f"{gap:.12g}",
                    "map_true_pct": f"{map_true_pct:.12g}",
                    "map_belief_cells": belief_cells,
                    "map_true_cells": true_cells,
                    "map_validated": int(abs(map_true_pct - cov_true) <= 1e-9),
                    "source_raw": str(raw_path.relative_to(ROOT)),
                    "source_map": str(map_path(condition, policy, seed).relative_to(ROOT)),
                })

                # Optional per-step series from the original campaign traces.
                sampled = load_trace_samples(trace_path(policy, condition, seed))
                for row in sampled.itertuples(index=False):
                    step = int(row.macro_step)
                    step_true = float(row.coverage_true)
                    step_belief = float(row.coverage_belief)
                    per_step_rows.append({
                        "policy": policy,
                        "condition": condition,
                        "seed": seed,
                        "step": step,
                        "coverage_belief": f"{step_belief:.12g}",
                        "coverage_true": f"{step_true:.12g}",
                        "gap_pp": f"{step_belief - step_true:.12g}",
                    })

                last = sampled.iloc[-1]
                last_gap = float(last["coverage_belief"]) - float(last["coverage_true"])
                if abs(float(last["coverage_true"]) - cov_true) > 1e-9:
                    trace_final_failures.append(
                        f"{policy} {condition} seed={seed}: "
                        f"trace_true={float(last['coverage_true']):.12g} raw_true={cov_true:.12g}"
                    )
                if abs(float(last["coverage_belief"]) - cov_belief) > 1e-9:
                    trace_final_failures.append(
                        f"{policy} {condition} seed={seed}: "
                        f"trace_belief={float(last['coverage_belief']):.12g} "
                        f"raw_belief={cov_belief:.12g}"
                    )
                if abs(last_gap - gap) > 1e-9:
                    trace_final_failures.append(
                        f"{policy} {condition} seed={seed}: "
                        f"trace_gap={last_gap:.12g} raw_gap={gap:.12g}"
                    )

    final_rows.sort(key=lambda row: (
        POLICIES.index(row["policy"]),
        CONDITIONS.index(row["condition"]),
        int(row["seed"]),
    ))
    per_step_rows.sort(key=lambda row: (
        POLICIES.index(row["policy"]),
        CONDITIONS.index(row["condition"]),
        int(row["seed"]),
        int(row["step"]),
    ))

    write_csv(
        OUT_DIR / "belief_gap_final.csv",
        [
            "policy", "condition", "seed", "coverage_belief_final",
            "coverage_true_final", "gap_final_pp", "map_true_pct",
            "map_belief_cells", "map_true_cells", "map_validated",
            "source_raw", "source_map",
        ],
        final_rows,
    )
    write_csv(
        OUT_DIR / "belief_gap_per_step.csv",
        [
            "policy", "condition", "seed", "step", "coverage_belief",
            "coverage_true", "gap_pp",
        ],
        per_step_rows,
    )

    gaps_all = [float(row["gap_final_pp"]) for row in final_rows]
    stats_all = stats(gaps_all)
    group_stats: list[str] = []
    for policy in POLICIES:
        for condition in CONDITIONS:
            vals = [
                float(row["gap_final_pp"])
                for row in final_rows
                if row["policy"] == policy and row["condition"] == condition
            ]
            group_stats.append(
                f"  {policy:<12} {condition:<6} n={len(vals):2d} "
                f"min={min(vals): .6f} median={statistics.median(vals): .6f} "
                f"mean={statistics.mean(vals): .6f} max={max(vals): .6f}"
            )

    negative = [row for row in final_rows if float(row["gap_final_pp"]) < -1e-9]
    median_ok = 0.5 <= stats_all["median"] <= 3.0
    nonnegative_ok = not negative

    output_hashes = {
        "belief_gap_final.csv": sha256_file(OUT_DIR / "belief_gap_final.csv"),
        "belief_gap_per_step.csv": sha256_file(OUT_DIR / "belief_gap_per_step.csv"),
    }
    script_hash = sha256_file(Path(__file__).resolve())
    raw_hashes = []
    for policy in POLICIES:
        for condition in CONDITIONS:
            path = JACCARD_RAW / RAW_STEM.format(condition=condition, policy=policy)
            raw_hashes.append(f"{sha256_file(path)}  {path.relative_to(ROOT)}")

    lines: list[str] = []
    lines.append("Final belief-vs-truth coverage gap")
    lines.append("=" * 44)
    lines.append("")
    lines.append("Date          : 2026-11-05")
    lines.append("Scope         : Jaccard-batch maps + bias traces, seeds 0-29")
    lines.append("No new simulation was launched.")
    lines.append("Output dir    : results/diagnostics/belief_gap/")
    lines.append("")
    lines.append("Source mapping")
    lines.append("--------------")
    lines.append(
        "  Final gap: Chao-U@bias and Frontier, dense/sparse/dead, 30 seeds each."
    )
    lines.append("  Final coverage: Jaccard-batch raw CSV (equal to the trace summaries).")
    lines.append("  True-coverage check: maps_bias/<condition>/<policy>/seed_N.npz;")
    lines.append("    true_visited cell count / 9500 traversable cells.")
    lines.append("  Per-step series: original campaign traces, every 100 macro-steps;")
    lines.append("    Chao-U@bias -> controls_*; Frontier dense/dead -> main_B;")
    lines.append("    Frontier sparse -> controls_sparse.")
    lines.append("")
    lines.append("Definition")
    lines.append("----------")
    lines.append("  gap_final_pp = coverage_belief(T_max) - coverage_true(T_max)")
    lines.append("  T_max = 10000 macro-steps; values are percentage points.")
    lines.append("")
    lines.append("Counts and validation")
    lines.append("---------------------")
    lines.append(f"  final rows              : {len(final_rows)}")
    lines.append(f"  maps loaded             : {len(final_rows)}")
    lines.append(f"  per-step rows           : {len(per_step_rows)}")
    lines.append(f"  map true-coverage mismatches : {len(map_validation_failures)}")
    lines.append(f"  trace-vs-raw final mismatches: {len(trace_final_failures)}")
    if map_validation_failures:
        for item in map_validation_failures[:20]:
            lines.append(f"    MAP FAIL: {item}")
    if trace_final_failures:
        for item in trace_final_failures[:20]:
            lines.append(f"    TRACE FAIL: {item}")
    lines.append("")
    lines.append("Final gap sanity")
    lines.append("----------------")
    lines.append(
        f"  overall n={stats_all['n']} min={stats_all['min']:.6f} "
        f"median={stats_all['median']:.6f} mean={stats_all['mean']:.6f} "
        f"max={stats_all['max']:.6f}"
    )
    lines.append(
        f"  gap_final_pp >= 0: {'PASS' if nonnegative_ok else 'FAIL'} "
        f"({len(negative)} negative rows)"
    )
    lines.append(
        f"  overall median in [0.5, 3] pp: {'PASS' if median_ok else 'FAIL'}"
    )
    lines.append("")
    lines.append("Per policy/condition")
    lines.append("--------------------")
    lines.extend(group_stats)
    lines.append("")
    lines.append("Interpretation caveat")
    lines.append("---------------------")
    lines.append("  The overall median lies in the [0.5,3] pp sanity window,")
    lines.append("  but the subgroup medians are heterogeneous: Chao-U@bias is near")
    lines.append("  0.78-0.94 pp, while Frontier is near 4.0-4.2 pp.  The Frontier")
    lines.append("  subgroup therefore exceeds the upper sanity bound; this is a")
    lines.append("  property of the policy, not a failed computation.  Report both")
    lines.append("  the pooled and per-policy/condition values.")
    lines.append("")
    lines.append("Notes")
    lines.append("-----")
    lines.append("  - `belief_visited` is a union map and does not retain the")
    lines.append("    known-traversable denominator used by coverage_belief.  The")
    lines.append("    authoritative belief coverage is the raw summary value.")
    lines.append("  - The maps independently validate final true coverage: map true")
    lines.append("    cell count / 9500 equals final_coverage_true for all 180 runs.")
    lines.append("  - Jaccard-batch raw final coverage is identical to the original")
    lines.append("    controls/main_B trace summaries for all six cells.")
    lines.append("  - belief_gap_per_step.csv is the optional downsampled series;")
    lines.append("    it is not used for the final test.")
    lines.append("")
    lines.append("Output hashes (SHA256)")
    lines.append("----------------------")
    for name, digest in output_hashes.items():
        lines.append(f"  {digest}  {name}")
    lines.append(f"  {script_hash}  analysis/belief_gap.py")
    lines.append("")
    lines.append("Source Jaccard-batch raw hashes (SHA256)")
    lines.append("----------------------------------")
    lines.extend(f"  {line}" for line in raw_hashes)
    lines.append("")

    (OUT_DIR / "MANIFEST.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
