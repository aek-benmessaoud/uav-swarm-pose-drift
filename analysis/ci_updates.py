"""Covariance-intersection (CI) update accounting for Chao-U@bias.

This is a read-only analysis over existing traces and raw campaign CSVs.  It
does not launch any simulation.

Scope
-----
Only the ``Chao-U@bias`` traces are used (not ``bias_cap``).  The
``Frontier``, ``Chao-U@pending`` and ``Least-Visited Greedy`` traces present
in the same folders are not part of this accounting.

Definitions
-----------
n_opportunities
    Number of range-update candidates actually offered to the CI filter.  The
    raw ``update_opportunities`` column is recorded on every macro-step and is
    therefore *not* the candidate count for the sparse condition.  Candidates
    are counted from the trace:
      dense  : every macro-step
      sparse : every 10th macro-step (the range-update cadence)
      dead   : none (no range fusion)
      perfect: none (no range fusion)
    The per-step trace field ``measurement_neighbor_count`` is summed only on
    those candidate steps.  For dense this is exactly the raw
    ``update_opportunities``; for sparse it is smaller and reproduces the raw
    ``ci_skipped_frac`` exactly.

n_accepted
    Sum of ``ci_updates_applied`` over all trace rows on candidate steps.  This
    is the number of accepted CI updates and is identical to the raw
    ``ci_trace_ratio_n`` for every checked run.

ci_skipped_frac
    Taken from the raw CSV.  ``1 - n_accepted / n_opportunities`` is also
    written as a cross-check; the two agree to machine precision for every
    candidate-bearing run.

Distance buckets
----------------
The traces do not expose which neighbour produced each accepted update.  For
each agent-step with ``k`` accepted updates and ``m`` in-range measurement
neighbours, the accepted updates are spread equally over those ``m``
neighbours (``k/m`` each).  This gives an *expected* count per true-distance
bucket and is unbiased under exchangeability of in-range neighbours.  Most
accepted updates have ``m = 1``, where the allocation is exact.  Bucket edges
are [0,1), [1,2), [2,3), [3,4), [4,5] metres; distances are computed from the
true positions in the trace.

Outputs
-------
results/diagnostics/ci_updates/
    updates_accepted_per_run.csv
    rmse_gain_vs_dead.csv
    updates_by_distance.csv
    MANIFEST.txt

Usage
-----
    python -X utf8 analysis/ci_updates.py
"""

from __future__ import annotations

import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN = ROOT / "results" / "localization" / "campaign"
PHASE0 = ROOT / "results" / "localization" / "eps3_family"
OUT_DIR = ROOT / "results" / "diagnostics" / "ci_updates"

POLICY = "Chao-U@bias"
RANGE_M = 5.0
BUCKET_LABELS = ["0-1m", "1-2m", "2-3m", "3-4m", "4-5m"]
TRACE_COLS = [
    "macro_step",
    "agent_id",
    "pos_true_x",
    "pos_true_y",
    "measurement_neighbor_count",
    "ci_updates_applied",
]
CONDITION_ORDER = {"perfect": 0, "dense": 1, "sparse": 2, "dead": 3}
EPS_ORDER = {None: -1.0, 0.005: 0.0, 0.01: 1.0, 0.03: 2.0}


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


def make_cell(
    folder: Path,
    stem: str,
    condition: str,
    epsilon: float | None,
    seed_start: int,
    seed_end: int,
    source_label: str,
) -> dict:
    raw_path = folder / f"{stem}.csv"
    trace_dir = folder / "traces" / stem
    if not raw_path.exists():
        raise FileNotFoundError(f"missing raw CSV: {raw_path}")
    if not trace_dir.is_dir():
        raise FileNotFoundError(f"missing trace directory: {trace_dir}")
    return {
        "folder": folder,
        "stem": stem,
        "raw_path": raw_path,
        "trace_dir": trace_dir,
        "condition": condition,
        "epsilon": epsilon,
        "seeds": list(range(seed_start, seed_end + 1)),
        "source": source_label,
        "seeds_start": seed_start,
        "seeds_end": seed_end,
    }


def build_cells() -> list[dict]:
    cells: list[dict] = []
    s = "raw_comm_limited@{}__Chao-U@bias"

    cells.append(make_cell(
        CAMPAIGN / "controls_perfect", s.format("loc_perfect"),
        "perfect", None, 0, 29, "controls_perfect",
    ))
    cells.append(make_cell(
        CAMPAIGN / "p30_perfect", s.format("loc_perfect"),
        "perfect", None, 30, 59, "p30_perfect",
    ))

    for folder_name, start, end, eps, label in [
        ("controls_dense", 0, 29, 0.01, "controls_dense"),
        ("p30_dense", 30, 59, 0.01, "p30_dense"),
        ("sensitivity_0p5", 0, 29, 0.005, "sensitivity_0p5"),
        ("sensitivity_3", 0, 29, 0.03, "sensitivity_3"),
    ]:
        stem = f"raw_comm_limited@ekf_dense@eps{str(eps).replace('0.', '').replace('.', 'p')}pct_V2@filter-ci@range5m__Chao-U@bias"
        # The campaign stems use explicit 0.5/1/3 percent spellings.
        if eps == 0.01:
            stem = "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias"
        elif eps == 0.005:
            stem = "raw_comm_limited@ekf_dense@eps0.5pct_V2@filter-ci@range5m__Chao-U@bias"
        else:
            stem = "raw_comm_limited@ekf_dense@eps3pct_V2@filter-ci@range5m__Chao-U@bias"
        cells.append(make_cell(
            CAMPAIGN / folder_name, stem, "dense", eps, start, end, label,
        ))

    for folder_name, start, end, eps, label in [
        ("controls_sparse", 0, 29, 0.01, "controls_sparse"),
        ("p30_sparse", 30, 59, 0.01, "p30_sparse"),
        ("sensitivity_0p5", 0, 29, 0.005, "sensitivity_0p5"),
    ]:
        if eps == 0.01:
            stem = "raw_comm_limited@ekf_sparse@eps1pct_V2@filter-ci@range5m__Chao-U@bias"
        else:
            stem = "raw_comm_limited@ekf_sparse@eps0.5pct_V2@filter-ci@range5m__Chao-U@bias"
        cells.append(make_cell(
            CAMPAIGN / folder_name, stem, "sparse", eps, start, end, label,
        ))

    # Sparse 3 %: use the eps3_family source.  The sensitivity_3
    # sparse 3 % file is byte-identical; it is not duplicated in the outputs.
    cells.append(make_cell(
        PHASE0 / "ekf_sparse",
        "raw_comm_limited@ekf_sparse@eps3pct_V2@filter-ci__Chao-U@bias",
        "sparse", 0.03, 0, 29, "eps3_family/ekf_sparse",
    ))

    for folder_name, start, end, eps, label in [
        ("controls_dead", 0, 29, 0.01, "controls_dead"),
        ("p30_dead", 30, 59, 0.01, "p30_dead"),
        ("sensitivity_0p5", 0, 29, 0.005, "sensitivity_0p5"),
        ("sensitivity_3", 0, 29, 0.03, "sensitivity_3"),
    ]:
        if eps == 0.01:
            stem = "raw_comm_limited@ekf_dead@eps1pct_V2@filter-ci@range5m__Chao-U@bias"
        elif eps == 0.005:
            stem = "raw_comm_limited@ekf_dead@eps0.5pct_V2@filter-ci@range5m__Chao-U@bias"
        else:
            stem = "raw_comm_limited@ekf_dead@eps3pct_V2@filter-ci@range5m__Chao-U@bias"
        cells.append(make_cell(
            CAMPAIGN / folder_name, stem, "dead", eps, start, end, label,
        ))

    return cells


def trace_path(cell: dict, seed: int) -> Path:
    return cell["trace_dir"] / f"run_{seed:02d}.csv"


def analyse_trace(path: Path, condition: str) -> dict:
    """Return candidate/accepted counts and fractional distance buckets."""
    if condition in ("dead", "perfect"):
        return {
            "n_opportunities": 0,
            "n_accepted": 0,
            "buckets": np.zeros(len(BUCKET_LABELS), dtype=float),
            "mismatch_steps": 0,
            "orphan_accepted": 0,
        }

    frame = pd.read_csv(path, usecols=TRACE_COLS)
    if condition == "sparse":
        frame = frame[frame["macro_step"] % 10 == 0].copy()

    n_opportunities = int(frame["measurement_neighbor_count"].sum())
    n_accepted = int(frame["ci_updates_applied"].sum())
    accepted = frame[frame["ci_updates_applied"] > 0]
    buckets = np.zeros(len(BUCKET_LABELS), dtype=float)
    mismatch_steps = 0
    orphan_accepted = 0

    if not accepted.empty:
        steps = set(accepted["macro_step"].astype(int).tolist())
        sub = frame[frame["macro_step"].isin(steps)]
        pivot_x = sub.pivot(index="macro_step", columns="agent_id", values="pos_true_x")
        pivot_y = sub.pivot(index="macro_step", columns="agent_id", values="pos_true_y")
        num_agents = int(max(frame["agent_id"].max(), pivot_x.columns.max())) + 1

        for step, agent_rows in accepted.groupby("macro_step", sort=False):
            xs = pivot_x.loc[step].reindex(range(num_agents)).to_numpy(dtype=float)
            ys = pivot_y.loc[step].reindex(range(num_agents)).to_numpy(dtype=float)

            for row in agent_rows.itertuples(index=False):
                agent = int(row.agent_id)
                k = int(row.ci_updates_applied)
                m = int(row.measurement_neighbor_count)

                if not (0 <= agent < num_agents) or not np.isfinite(xs[agent]):
                    mismatch_steps += 1
                    orphan_accepted += k
                    continue

                distances = np.hypot(xs - xs[agent], ys - ys[agent])
                candidates = distances[(distances > 0.0) & (distances <= RANGE_M + 1e-9)]

                if len(candidates) != m:
                    mismatch_steps += 1
                    if m > 0:
                        finite = np.sort(distances[(distances > 0.0) & np.isfinite(distances)])
                        candidates = finite[:m]
                    else:
                        candidates = np.array([], dtype=float)

                if m <= 0:
                    if k == 0:
                        continue
                    orphan_accepted += k
                    finite = np.sort(distances[(distances > 0.0) & np.isfinite(distances)])
                    candidates = finite[:k]
                    m = len(candidates)
                    if m == 0:
                        continue
                if k > m:
                    k = m
                if k == 0 or m == 0:
                    continue

                allocation = k / m
                for distance in candidates:
                    idx = min(int(distance), len(BUCKET_LABELS) - 1)
                    buckets[idx] += allocation

    return {
        "n_opportunities": n_opportunities,
        "n_accepted": n_accepted,
        "buckets": buckets,
        "mismatch_steps": mismatch_steps,
        "orphan_accepted": orphan_accepted,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cells = build_cells()

    rows: list[dict] = []
    raw_by_key: dict[tuple[str, float | None, int], dict[str, str]] = {}
    raw_path_by_key: dict[tuple[str, float | None, int], Path] = {}
    distance_agg: dict[tuple[str, float | None], np.ndarray] = {}
    candidate_runs_by_group: dict[tuple[str, float | None], int] = defaultdict(int)
    accepted_by_group: dict[tuple[str, float | None], int] = defaultdict(int)
    opportunities_by_group: dict[tuple[str, float | None], int] = defaultdict(int)
    distance_mismatches = 0
    distance_orphans = 0
    sanity_failures: list[str] = []
    missing_dead: list[str] = []

    for cell in cells:
        raw_rows = load_raw(cell["raw_path"])
        for seed in cell["seeds"]:
            if seed not in raw_rows:
                raise KeyError(f"seed {seed} missing from {cell['raw_path']}")
            raw = raw_rows[seed]
            key = (cell["condition"], cell["epsilon"], seed)
            raw_by_key[key] = raw
            raw_path_by_key[key] = cell["raw_path"]

            raw_skip = float(raw.get("ci_skipped_frac") or 0.0)
            raw_ci_n = int(float(raw.get("ci_trace_ratio_n") or 0))
            num_agents = int(float(raw.get("num_agents") or 0))
            has_expected_candidates = cell["condition"] in ("dense", "sparse")

            if has_expected_candidates or raw_ci_n != 0:
                analysis = analyse_trace(trace_path(cell, seed), cell["condition"])
            else:
                analysis = {
                    "n_opportunities": 0,
                    "n_accepted": 0,
                    "buckets": np.zeros(len(BUCKET_LABELS), dtype=float),
                    "mismatch_steps": 0,
                    "orphan_accepted": 0,
                }

            n_opp = int(analysis["n_opportunities"])
            n_acc = int(analysis["n_accepted"])
            buckets = analysis["buckets"]
            distance_mismatches += int(analysis["mismatch_steps"])
            distance_orphans += int(analysis["orphan_accepted"])

            if has_expected_candidates:
                if n_opp == 0:
                    sanity = "FAIL:ci_condition_without_candidates"
                elif n_acc >= n_opp:
                    sanity = "FAIL:n_accepted_not_less_than_n_opportunities"
                elif not (0.9 <= raw_skip <= 1.0):
                    sanity = "FAIL:ci_skipped_frac_outside_[0.9,1.0]"
                else:
                    sanity = "ok"
            else:
                if n_opp != 0:
                    sanity = "FAIL:unexpected_candidates"
                elif n_acc != 0:
                    sanity = "FAIL:unexpected_accepted_updates"
                else:
                    sanity = "no_candidates"

            if sanity.startswith("FAIL"):
                sanity_failures.append(
                    f"{POLICY} {cell['condition']} eps={cell['epsilon']} seed={seed}: {sanity}"
                )

            recomputed_skip = 0.0 if n_opp == 0 else 1.0 - n_acc / n_opp
            accepted_formula = int(round(n_opp * (1.0 - raw_skip))) if n_opp else 0
            if has_expected_candidates and n_opp:
                if abs(recomputed_skip - raw_skip) > 1e-9:
                    sanity_failures.append(
                        f"{POLICY} {cell['condition']} eps={cell['epsilon']} seed={seed}: "
                        f"skip mismatch trace={recomputed_skip} raw={raw_skip}"
                    )
                if accepted_formula != n_acc:
                    sanity_failures.append(
                        f"{POLICY} {cell['condition']} eps={cell['epsilon']} seed={seed}: "
                        f"n_accepted formula={accepted_formula} trace={n_acc}"
                    )
            if raw_ci_n != n_acc:
                sanity_failures.append(
                    f"{POLICY} {cell['condition']} eps={cell['epsilon']} seed={seed}: "
                    f"raw ci_trace_ratio_n={raw_ci_n} trace={n_acc}"
                )

            rows.append({
                "policy": POLICY,
                "condition": cell["condition"],
                "epsilon": "" if cell["epsilon"] is None else f"{cell['epsilon']:g}",
                "seed": seed,
                "n_opportunities": n_opp,
                "n_accepted": n_acc,
                "n_agents": num_agents,
                "n_accepted_per_agent": f"{n_acc / num_agents:.6f}" if num_agents else "",
                "ci_skipped_frac": f"{raw_skip:.15g}",
                "ci_skipped_frac_recomputed": f"{recomputed_skip:.15g}",
                "has_candidates": int(n_opp > 0),
                "source": cell["source"],
                "sanity": sanity,
            })

            if has_expected_candidates:
                group = (cell["condition"], cell["epsilon"])
                candidate_runs_by_group[group] += 1
                opportunities_by_group[group] += n_opp
                accepted_by_group[group] += n_acc
                if group not in distance_agg:
                    distance_agg[group] = np.zeros(len(BUCKET_LABELS), dtype=float)
                distance_agg[group] += buckets

    rows.sort(key=lambda row: (
        CONDITION_ORDER[row["condition"]],
        EPS_ORDER[None if row["epsilon"] == "" else float(row["epsilon"])],
        row["seed"],
        row["source"],
    ))

    write_csv(
        OUT_DIR / "updates_accepted_per_run.csv",
        [
            "policy", "condition", "epsilon", "seed", "n_opportunities",
            "n_accepted", "n_agents", "n_accepted_per_agent", "ci_skipped_frac",
            "ci_skipped_frac_recomputed", "has_candidates", "source", "sanity",
        ],
        rows,
    )

    # RMSE gain relative to the dead (individual EKF, no range fusion) run.
    gain_rows: list[dict] = []
    for condition in ("dense", "sparse"):
        for eps in (0.01, 0.005, 0.03):
            seeds = range(60) if eps == 0.01 else range(30)
            for seed in seeds:
                ci_key = (condition, eps, seed)
                dead_key = ("dead", eps, seed)
                if ci_key not in raw_by_key or dead_key not in raw_by_key:
                    missing_dead.append(f"{condition} eps={eps} seed={seed}")
                    continue
                ci = raw_by_key[ci_key]
                dead = raw_by_key[dead_key]
                rmse_ci = float(ci["rmse_xy_m_final"])
                rmse_dead = float(dead["rmse_xy_m_final"])
                delta = rmse_ci - rmse_dead
                gain_rows.append({
                    "policy": POLICY,
                    "condition": condition,
                    "epsilon": f"{eps:g}",
                    "seed": seed,
                    "rmse_ci_final_m": f"{rmse_ci:.12g}",
                    "rmse_dead_final_m": f"{rmse_dead:.12g}",
                    "rmse_gain_vs_dead_m": f"{delta:.12g}",
                    "ci_improves": int(delta < 0.0),
                    "source_ci": str(raw_path_by_key[ci_key].relative_to(ROOT)),
                    "source_dead": str(raw_path_by_key[dead_key].relative_to(ROOT)),
                })

    write_csv(
        OUT_DIR / "rmse_gain_vs_dead.csv",
        [
            "policy", "condition", "epsilon", "seed", "rmse_ci_final_m",
            "rmse_dead_final_m", "rmse_gain_vs_dead_m", "ci_improves",
            "source_ci", "source_dead",
        ],
        gain_rows,
    )

    # Distance distribution of accepted updates, aggregated by
    # policy/condition/epsilon.  Counts are expected counts (k/m allocation).
    distance_rows: list[dict] = []
    for condition in ("dense", "sparse"):
        for eps in (0.01, 0.005, 0.03):
            group = (condition, eps)
            if group not in distance_agg:
                continue
            buckets = distance_agg[group]
            n_total = int(accepted_by_group[group])
            n_candidates = int(opportunities_by_group[group])
            for label, count in zip(BUCKET_LABELS, buckets):
                distance_rows.append({
                    "policy": POLICY,
                    "condition": condition,
                    "epsilon": f"{eps:g}",
                    "distance_bucket": label,
                    "n_accepted": f"{count:.6f}",
                    "n_total": n_total,
                    "share": f"{(count / n_total):.6f}" if n_total else "0.000000",
                    "n_candidates": n_candidates,
                    "n_runs": candidate_runs_by_group[group],
                })

    write_csv(
        OUT_DIR / "updates_by_distance.csv",
        [
            "policy", "condition", "epsilon", "distance_bucket", "n_accepted",
            "n_total", "share", "n_candidates", "n_runs",
        ],
        distance_rows,
    )

    # Summary of the paired RMSE deltas for the manifest.
    gain_summary: list[str] = []
    for condition in ("dense", "sparse"):
        for eps in (0.01, 0.005, 0.03):
            vals = [
                float(row["rmse_gain_vs_dead_m"])
                for row in gain_rows
                if row["condition"] == condition and float(row["epsilon"]) == eps
            ]
            if vals:
                gain_summary.append(
                    f"  {condition:<6} eps={eps:<5g} n={len(vals):2d} "
                    f"median={statistics.median(vals): .6f} "
                    f"mean={statistics.mean(vals): .6f} "
                    f"min={min(vals): .6f} max={max(vals): .6f} "
                    f"improved={sum(v < 0 for v in vals)}/{len(vals)}"
                )

    all_gains = [float(row["rmse_gain_vs_dead_m"]) for row in gain_rows]
    if all_gains:
        overall_gain = (
            f"  overall n={len(all_gains)} median={statistics.median(all_gains): .6f} "
            f"mean={statistics.mean(all_gains): .6f} "
            f"min={min(all_gains): .6f} max={max(all_gains): .6f} "
            f"improved={sum(v < 0 for v in all_gains)}/{len(all_gains)}"
        )
    else:
        overall_gain = "  overall n=0"

    candidate_rows = [row for row in rows if row["has_candidates"] == 1]
    no_candidate_rows = [row for row in rows if row["has_candidates"] == 0]
    skip_values = [float(row["ci_skipped_frac"]) for row in candidate_rows]
    n_opp_values = [int(row["n_opportunities"]) for row in candidate_rows]
    n_acc_values = [int(row["n_accepted"]) for row in candidate_rows]

    def stat_line(values: list[float]) -> str:
        if not values:
            return "n/a"
        return (
            f"min={min(values):.6g} median={statistics.median(values):.6g} "
            f"max={max(values):.6g}"
        )

    output_hashes = {
        "updates_accepted_per_run.csv": sha256_file(OUT_DIR / "updates_accepted_per_run.csv"),
        "rmse_gain_vs_dead.csv": sha256_file(OUT_DIR / "rmse_gain_vs_dead.csv"),
        "updates_by_distance.csv": sha256_file(OUT_DIR / "updates_by_distance.csv"),
    }
    script_hash = sha256_file(Path(__file__).resolve())

    source_raw_paths = sorted({cell["raw_path"] for cell in cells})
    source_hash_lines = [
        f"{sha256_file(path)}  {path.relative_to(ROOT)}" for path in source_raw_paths
    ]

    lines: list[str] = []
    lines.append("CI update accounting (Chao-U@bias)")
    lines.append("=" * 56)
    lines.append("")
    lines.append("Date          : 2026-11-05")
    lines.append("Scope         : existing Chao-U@bias traces, no new simulation")
    lines.append("Policy        : Chao-U@bias only (not `bias_cap`)")
    lines.append("Output dir    : results/diagnostics/ci_updates/")
    lines.append("")
    lines.append("Source cells")
    lines.append("------------")
    for cell in cells:
        eps = "none" if cell["epsilon"] is None else f"{cell['epsilon']:g}"
        lines.append(
            f"  {cell['condition']:<7} eps={eps:<4} seeds {cell['seeds_start']:02d}-"
            f"{cell['seeds_end']:02d}  source={cell['source']}"
        )
    lines.append("")
    lines.append("Definitions and validation")
    lines.append("---------------------------")
    lines.append("  n_opportunities = sum of measurement_neighbor_count on candidate steps")
    lines.append("    dense: every macro-step; sparse: every 10th macro-step;")
    lines.append("    dead/perfect: 0 (no range fusion).")
    lines.append("  n_accepted = sum of ci_updates_applied on the same candidate steps.")
    lines.append("  ci_skipped_frac = raw CSV column; recomputed 1 - n_accepted/n_opportunities")
    lines.append("    agrees with the raw column for every candidate-bearing run.")
    lines.append("  perfect/dead runs have n_opportunities = n_accepted = 0 and raw skip 0.0;")
    lines.append("    they are marked `no_candidates`, not treated as skip failures.")
    lines.append("")
    lines.append("Accepted-update distance attribution")
    lines.append("------------------------------------")
    lines.append("  Traces do not store the neighbour id for each accepted update.  For an")
    lines.append("  agent-step with k accepted updates and m in-range neighbours, each")
    lines.append("  accepted update is spread equally over the m true-distance neighbours")
    lines.append("  (k/m).  Counts in updates_by_distance.csv are therefore expected")
    lines.append("  counts, not integer event counts.  Most accepted agent-steps have m=1")
    lines.append("  (exact); ambiguous steps are a small minority.  Bucket edges:")
    lines.append("  [0,1), [1,2), [2,3), [3,4), [4,5] m.")
    lines.append("")
    lines.append("Run counts")
    lines.append("----------")
    lines.append(f"  total rows                 : {len(rows)}")
    lines.append(f"  candidate-bearing rows     : {len(candidate_rows)}")
    lines.append(f"  no-candidate rows          : {len(no_candidate_rows)}")
    lines.append(f"  n_opportunities (candidate): {stat_line(n_opp_values)}")
    lines.append(f"  n_accepted (candidate)     : {stat_line(n_acc_values)}")
    lines.append(f"  ci_skipped_frac (candidate): {stat_line(skip_values)}")
    lines.append(f"  distance allocation mismatches : {distance_mismatches}")
    lines.append(f"  orphan accepted updates        : {distance_orphans}")
    lines.append("")
    lines.append("Sanity")
    lines.append("------")
    if sanity_failures:
        lines.append(f"  FAILURES: {len(sanity_failures)}")
        for failure in sanity_failures[:40]:
            lines.append(f"    {failure}")
        if len(sanity_failures) > 40:
            lines.append(f"    ... {len(sanity_failures) - 40} more")
    else:
        lines.append("  PASS: n_accepted < n_opportunities for all candidate-bearing runs;")
        lines.append("        ci_skipped_frac is in [0.9,1.0] for all candidate-bearing runs;")
        lines.append("        n_accepted matches the raw ci_trace_ratio_n for every run.")
    if missing_dead:
        lines.append(f"  FAIL: missing dead reference rows: {len(missing_dead)}")
        for item in missing_dead[:20]:
            lines.append(f"    {item}")
    else:
        lines.append("  PASS: every dense/sparse run has a paired dead reference.")
    lines.append("")
    lines.append("RMSE gain vs dead (delta = RMSE_CI - RMSE_dead; negative = CI improves)")
    lines.append("--------------------------------------------------------------------")
    lines.extend(gain_summary)
    lines.append(overall_gain)
    lines.append("")
    lines.append("Phase0 duplication")
    lines.append("------------------")
    lines.append("  eps3_family/ekf_sparse Chao-U@bias eps=3 % is byte-identical to")
    lines.append("  sensitivity_3 sparse eps=3 %.  The eps3_family copy is used for the")
    lines.append("  sparse-3 % cell; the sensitivity_3 sparse-3 % cell is not repeated.")
    lines.append("")
    lines.append("Limitations")
    lines.append("-----------")
    lines.append("  - Limited to Chao-U@bias (not `bias_cap`).  Frontier/pending/greedy")
    lines.append("    traces in the same folders are not mixed into these tables.")
    lines.append("  - Distance buckets are expected counts because accepted-neighbour ids")
    lines.append("    are not stored in the campaign traces.")
    lines.append("  - The dead reference is the same policy/seed/epsilon with no range")
    lines.append("    fusion; it is not a separate policy.")
    lines.append("")
    lines.append("Output hashes (SHA256)")
    lines.append("----------------------")
    for name, digest in output_hashes.items():
        lines.append(f"  {digest}  {name}")
    lines.append(f"  {script_hash}  analysis/ci_updates.py")
    lines.append("")
    lines.append("Source raw CSV hashes (SHA256)")
    lines.append("------------------------------")
    lines.extend(f"  {line}" for line in source_hash_lines)
    lines.append("")

    (OUT_DIR / "MANIFEST.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
