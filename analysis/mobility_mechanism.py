"""Equal-time mobility, net displacement, and frontier mechanism.

Read-only analysis over existing per-agent traces.  No simulation is launched.

Primary scope is the ``Chao-U@bias`` policy, paired with ``Frontier`` on the same map/seed.  Both policies are available
for 60 seeds (0-59) in the dense, sparse and dead conditions:

    Chao-U@bias, seeds 00-29 : controls_dense / controls_sparse / controls_dead
    Chao-U@bias, seeds 30-59 : p30_dense / p30_sparse / p30_dead
    Frontier,    seeds 00-29 : main_B (dense, dead), controls_sparse (sparse)
    Frontier,    seeds 30-59 : p30_dense / p30_sparse / p30_dead

Frontier has no bias/bias_cap switch; the Frontier traces in ``main_B`` are
therefore usable even though the Chao companion rows there are ``bias_cap``.

Definitions
-----------
fleet RMSE at a step
    sqrt(mean_i(err_xy_i^2)) over all six agents at that macro-step.

mobile-only RMSE at a step
    Same expression restricted to agents with ``is_mobile == 1``.  If every
    agent is confined the value is undefined (blank/NaN).

own t90
    The run's raw ``steps_90`` threshold step.

Frontier t90
    The paired Frontier run's raw ``steps_90`` for the same condition/seed.
    This is the equal-time reference: both policies are evaluated at the same
    macro-step, not at their own different 90%-coverage times.

T_max
    The run's last executed macro-step (normally 10000; shorter when a run
    reaches 100% coverage and stops early).

net displacement
    Per agent, Euclidean distance between the first logged pose (step 1) and
    the last logged pose.  Step 0 is not stored in the traces, so the first
    1 m of motion is excluded from this endpoint distance.  Path length is the
    final ``distance_cum`` value and does include that first step.

Outputs (results/diagnostics/mobility_mechanism/)
--------------------------------------------------
    p4_run_metrics.csv          one row per condition/policy/seed
    p4_agent_displacement.csv   one row per run/agent (path and net displacement)
    p4_equal_time_summary.csv   fleet and mobile-only RMSE by reference time
    p4_mobility_summary.csv     confinement, mobility, distance, mechanism
    p4_paired_tost.csv          60-seed paired TOST at +/-0.5 m
    p4_validation.csv           replay checks against raw campaign rows
    P4_REPORT.md
    MANIFEST_P4.txt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.paired_stats import paired_tost  # noqa: E402

CAMPAIGN = ROOT / "results" / "localization" / "campaign"
DEFAULT_OUT = ROOT / "results" / "diagnostics" / "mobility_mechanism"

CONDITIONS = ("dense", "sparse", "dead")
POLICIES = ("Chao-U@bias", "Frontier")
T_MAX_DEFAULT = 10000
MARGIN_M = 0.5
ALPHA = 0.05

TRACE_COLUMNS = [
    "macro_step",
    "agent_id",
    "err_xy_m",
    "is_mobile",
    "is_confined",
    "pos_true_x",
    "pos_true_y",
    "distance_cum",
    "frontier_fallback",
    "coverage_true",
    "n_mobile",
]


def _sources() -> list[dict]:
    """Return the six trace source blocks used by this analysis."""
    src = []
    for condition in CONDITIONS:
        src.append({
            "condition": condition,
            "policy": "Chao-U@bias",
            "folder": f"controls_{condition}",
            "seeds": range(0, 30),
        })
        src.append({
            "condition": condition,
            "policy": "Chao-U@bias",
            "folder": f"p30_{condition}",
            "seeds": range(30, 60),
        })
    for condition in CONDITIONS:
        frontier_folder = "controls_sparse" if condition == "sparse" else "main_B"
        src.append({
            "condition": condition,
            "policy": "Frontier",
            "folder": frontier_folder,
            "seeds": range(0, 30),
        })
        src.append({
            "condition": condition,
            "policy": "Frontier",
            "folder": f"p30_{condition}",
            "seeds": range(30, 60),
        })
    return src


def _stem(condition: str, policy: str) -> str:
    return (
        f"raw_comm_limited@ekf_{condition}@eps1pct_V2"
        f"@filter-ci@range5m__{policy}"
    )


def _raw_path(folder: str, condition: str, policy: str) -> Path:
    return CAMPAIGN / folder / f"{_stem(condition, policy)}.csv"


def _trace_path(folder: str, condition: str, policy: str, seed: int) -> Path:
    return (
        CAMPAIGN
        / folder
        / "traces"
        / _stem(condition, policy)
        / f"run_{seed:02d}.csv"
    )


def _load_raw(folder: str, condition: str, policy: str) -> dict[int, dict]:
    path = _raw_path(folder, condition, policy)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["run"]): row for row in csv.DictReader(stream)}


def _as_int(value, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _at_step(steps: np.ndarray, values: np.ndarray, step: int) -> float:
    """Value at ``step``; if absent, the latest preceding step."""
    if steps.size == 0:
        return float("nan")
    index = int(np.searchsorted(steps, step, side="right") - 1)
    if index < 0:
        index = 0
    return float(values[index])


def _mean_or_nan(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _median_or_nan(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def _process_trace(
    path: Path,
    condition: str,
    policy: str,
    seed: int,
    raw: dict,
    frontier_t90: int,
) -> tuple[dict, list[dict]]:
    frame = pd.read_csv(
        path,
        usecols=TRACE_COLUMNS,
        encoding="utf-8-sig",
        engine="c",
    )
    frame["macro_step"] = frame["macro_step"].astype(np.int64)
    frame["agent_id"] = frame["agent_id"].astype(np.int64)
    for column in (
        "err_xy_m", "pos_true_x", "pos_true_y", "distance_cum",
        "coverage_true",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in (
        "is_mobile", "is_confined", "frontier_fallback", "n_mobile",
    ):
        frame[column] = pd.to_numeric(
            frame[column], errors="coerce",
        ).fillna(0).astype(np.int64)

    frame = frame.dropna(subset=["macro_step", "agent_id", "err_xy_m"])
    if frame.empty:
        raise ValueError(f"empty trace: {path}")

    grouped = frame.groupby("macro_step", sort=True)
    steps = grouped.size().index.to_numpy(dtype=np.int64)
    frame["_err2"] = np.square(frame["err_xy_m"].to_numpy(dtype=np.float64))
    grouped = frame.groupby("macro_step", sort=True)

    fleet = np.sqrt(
        grouped["_err2"].mean().reindex(steps).to_numpy(dtype=np.float64)
    )
    mobile_frame = frame[frame["is_mobile"] == 1]
    mobile = (
        np.sqrt(
            mobile_frame.groupby("macro_step")["_err2"]
            .mean()
            .reindex(steps)
        ).to_numpy(dtype=np.float64)
        if not mobile_frame.empty
        else np.full(steps.shape, np.nan)
    )
    n_mobile = (
        grouped["is_mobile"]
        .sum()
        .reindex(steps)
        .to_numpy(dtype=np.float64)
    )
    fallback = (
        grouped["frontier_fallback"]
        .mean()
        .reindex(steps)
        .to_numpy(dtype=np.float64)
    )
    coverage = (
        grouped["coverage_true"]
        .first()
        .reindex(steps)
        .to_numpy(dtype=np.float64)
    )

    raw_t90 = _as_int(raw.get("steps_90"), T_MAX_DEFAULT)
    assert raw_t90 is not None
    trace_hits = np.flatnonzero(coverage >= 90.0)
    # The raw ``steps_90`` field is a threshold index, while the trace records
    # the coverage after each macro-step.  Depending on the source block the
    # two conventions can differ by one step; analysis below always uses the
    # official raw ``steps_90`` and the validation allows that one-step offset.
    trace_t90 = (
        int(steps[trace_hits[0]]) if trace_hits.size else int(steps[-1])
    )
    own_t90 = raw_t90

    final_coverage = float(coverage[-1])
    final_fleet = float(fleet[-1])
    raw_final_coverage = float(raw["final_coverage_true"])
    raw_final_rmse = float(raw["rmse_xy_m_final"])
    raw_steps_executed = _as_int(raw.get("steps_executed"), int(steps[-1]))
    assert raw_steps_executed is not None

    first = frame.groupby("agent_id", sort=True)[
        ["pos_true_x", "pos_true_y", "distance_cum"]
    ].first()
    last = frame.groupby("agent_id", sort=True)[
        ["pos_true_x", "pos_true_y", "distance_cum"]
    ].last()
    path_length = last["distance_cum"].to_numpy(dtype=np.float64)
    net = np.sqrt(
        np.square(last["pos_true_x"].to_numpy(dtype=np.float64)
                 - first["pos_true_x"].to_numpy(dtype=np.float64))
        + np.square(last["pos_true_y"].to_numpy(dtype=np.float64)
                    - first["pos_true_y"].to_numpy(dtype=np.float64))
    )
    ratio = np.divide(
        net,
        path_length,
        out=np.full(net.shape, np.nan, dtype=np.float64),
        where=path_length > 0,
    )

    post_mask = steps >= own_t90
    fallback_post = _mean_or_nan(fallback[post_mask])
    if post_mask.sum() >= 10:
        fb_post = fallback[post_mask]
        rmse_post = fleet[post_mask]
        finite = np.isfinite(fb_post) & np.isfinite(rmse_post)
        if (
            finite.sum() >= 10
            and np.std(fb_post[finite]) > 0
            and np.std(rmse_post[finite]) > 0
        ):
            rho = float(
                stats.spearmanr(fb_post[finite], rmse_post[finite]).statistic
            )
        else:
            rho = float("nan")
    else:
        rho = float("nan")

    confined_frac = float(frame["is_confined"].mean())
    mobile_frac = float(frame["is_mobile"].mean())
    confined_frac_post = (
        float(frame.loc[frame["macro_step"] >= own_t90, "is_confined"].mean())
        if post_mask.any() else float("nan")
    )

    row = {
        "condition": condition,
        "policy": policy,
        "seed": seed,
        "steps_executed": int(steps[-1]),
        "raw_steps_executed": int(raw_steps_executed),
        "t90_raw": int(raw_t90),
        "t90_trace": int(trace_t90),
        "t90_frontier": int(frontier_t90),
        "final_coverage_true": final_coverage,
        "raw_final_coverage_true": raw_final_coverage,
        "final_fleet_rmse": final_fleet,
        "raw_rmse_xy_m_final": raw_final_rmse,
        "fleet_rmse_own_t90": _at_step(steps, fleet, own_t90),
        "mobile_rmse_own_t90": _at_step(steps, mobile, own_t90),
        "fleet_rmse_frontier_t90": _at_step(steps, fleet, frontier_t90),
        "mobile_rmse_frontier_t90": _at_step(steps, mobile, frontier_t90),
        "fleet_rmse_tmax": final_fleet,
        "mobile_rmse_tmax": float(mobile[-1]),
        "n_mobile_own_t90": _at_step(steps, n_mobile, own_t90),
        "n_mobile_frontier_t90": _at_step(steps, n_mobile, frontier_t90),
        "n_mobile_tmax": float(n_mobile[-1]),
        "confined_agent_step_frac": confined_frac,
        "mobile_agent_step_frac": mobile_frac,
        "confined_agent_step_frac_post_t90": confined_frac_post,
        "mean_mobile_agents": float(np.mean(n_mobile)),
        "mean_confined_agents": float(np.mean(6.0 - n_mobile)),
        "mean_agent_path_m": float(np.mean(path_length)),
        "median_agent_path_m": float(np.median(path_length)),
        "mean_agent_net_disp_m": float(np.mean(net)),
        "median_agent_net_disp_m": float(np.median(net)),
        "mean_displacement_ratio": _mean_or_nan(ratio),
        "fallback_frac_total": float(np.mean(fallback)),
        "fallback_frac_post_t90": fallback_post,
        "spearman_fb_rmse_post_t90": rho,
        "n_agent_steps": int(len(frame)),
        "n_steps": int(steps.size),
        "valid_t90": int(abs(int(trace_t90) - int(raw_t90)) <= 1),
        "valid_coverage": int(
            math.isclose(
                final_coverage, raw_final_coverage,
                rel_tol=0.0, abs_tol=1e-9,
            )
        ),
        "valid_final_rmse": int(
            math.isclose(
                final_fleet, raw_final_rmse,
                rel_tol=0.0, abs_tol=1e-6,
            )
        ),
        "valid_steps": int(int(steps[-1]) == int(raw_steps_executed)),
    }

    agent_rows = []
    for agent_id in last.index:
        agent_rows.append({
            "condition": condition,
            "policy": policy,
            "seed": seed,
            "agent_id": int(agent_id),
            "path_length_m": float(last.loc[agent_id, "distance_cum"]),
            "net_displacement_m": float(
                np.hypot(
                    float(last.loc[agent_id, "pos_true_x"])
                    - float(first.loc[agent_id, "pos_true_x"]),
                    float(last.loc[agent_id, "pos_true_y"])
                    - float(first.loc[agent_id, "pos_true_y"]),
                )
            ),
            "final_x_m": float(last.loc[agent_id, "pos_true_x"]),
            "final_y_m": float(last.loc[agent_id, "pos_true_y"]),
        })
    return row, agent_rows


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def _summary_rows(runs: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    equal_rows = []
    mobility_rows = []
    reference_columns = {
        "own_t90": ("fleet_rmse_own_t90", "mobile_rmse_own_t90",
                    "n_mobile_own_t90"),
        "frontier_t90": ("fleet_rmse_frontier_t90",
                         "mobile_rmse_frontier_t90",
                         "n_mobile_frontier_t90"),
        "tmax": ("fleet_rmse_tmax", "mobile_rmse_tmax", "n_mobile_tmax"),
    }
    for condition in CONDITIONS:
        for policy in POLICIES:
            subset = runs[
                (runs["condition"] == condition) & (runs["policy"] == policy)
            ]
            if subset.empty:
                continue
            for reference, (fleet_col, mobile_col, n_col) in (
                reference_columns.items()
            ):
                fleet = subset[fleet_col].to_numpy(dtype=float)
                mobile = subset[mobile_col].to_numpy(dtype=float)
                n_values = subset[n_col].to_numpy(dtype=float)
                finite_fleet = fleet[np.isfinite(fleet)]
                finite_mobile = mobile[np.isfinite(mobile)]
                equal_rows.append({
                    "condition": condition,
                    "policy": policy,
                    "reference_time": reference,
                    "n_runs": int(len(subset)),
                    "n_fleet": int(finite_fleet.size),
                    "fleet_rmse_mean": _mean_or_nan(fleet),
                    "fleet_rmse_median": _median_or_nan(fleet),
                    "fleet_rmse_q25": (
                        float(np.percentile(finite_fleet, 25))
                        if finite_fleet.size else float("nan")
                    ),
                    "fleet_rmse_q75": (
                        float(np.percentile(finite_fleet, 75))
                        if finite_fleet.size else float("nan")
                    ),
                    "n_mobile_rmse": int(finite_mobile.size),
                    "mobile_rmse_mean": _mean_or_nan(mobile),
                    "mobile_rmse_median": _median_or_nan(mobile),
                    "mobile_rmse_q25": (
                        float(np.percentile(finite_mobile, 25))
                        if finite_mobile.size else float("nan")
                    ),
                    "mobile_rmse_q75": (
                        float(np.percentile(finite_mobile, 75))
                        if finite_mobile.size else float("nan")
                    ),
                    "mean_mobile_agents": _mean_or_nan(n_values),
                    "median_mobile_agents": _median_or_nan(n_values),
                })

            def med(column: str) -> float:
                return _median_or_nan(
                    subset[column].to_numpy(dtype=float)
                )

            def mean(column: str) -> float:
                return _mean_or_nan(
                    subset[column].to_numpy(dtype=float)
                )

            mobility_rows.append({
                "condition": condition,
                "policy": policy,
                "n_runs": int(len(subset)),
                "t90_median": med("t90_raw"),
                "t90_mean": mean("t90_raw"),
                "steps_executed_median": med("steps_executed"),
                "final_coverage_median": med("final_coverage_true"),
                "final_fleet_rmse_median": med("final_fleet_rmse"),
                "fleet_rmse_own_t90_median": med("fleet_rmse_own_t90"),
                "fleet_rmse_frontier_t90_median": med(
                    "fleet_rmse_frontier_t90"
                ),
                "fleet_rmse_tmax_median": med("fleet_rmse_tmax"),
                "mobile_rmse_frontier_t90_median": med(
                    "mobile_rmse_frontier_t90"
                ),
                "mobile_rmse_tmax_median": med("mobile_rmse_tmax"),
                "confined_agent_step_frac_mean": mean(
                    "confined_agent_step_frac"
                ),
                "confined_agent_step_frac_median": med(
                    "confined_agent_step_frac"
                ),
                "confined_agent_step_frac_post_t90_median": med(
                    "confined_agent_step_frac_post_t90"
                ),
                "mean_mobile_agents_mean": mean("mean_mobile_agents"),
                "mean_mobile_agents_median": med("mean_mobile_agents"),
                "mean_agent_path_m_mean": mean("mean_agent_path_m"),
                "mean_agent_path_m_median": med("mean_agent_path_m"),
                "mean_agent_net_disp_m_mean": mean(
                    "mean_agent_net_disp_m"
                ),
                "mean_agent_net_disp_m_median": med(
                    "mean_agent_net_disp_m"
                ),
                "mean_displacement_ratio_median": med(
                    "mean_displacement_ratio"
                ),
                "fallback_frac_total_median": med("fallback_frac_total"),
                "fallback_frac_post_t90_median": med(
                    "fallback_frac_post_t90"
                ),
                "spearman_fb_rmse_post_t90_median": med(
                    "spearman_fb_rmse_post_t90"
                ),
                "n_t90_valid": int(
                    subset["valid_t90"].sum()
                ) if "valid_t90" in subset else 0,
            })
    return equal_rows, mobility_rows


def _tost_rows(runs: pd.DataFrame) -> list[dict]:
    rows = []
    for condition in CONDITIONS:
        chao = runs[
            (runs["condition"] == condition)
            & (runs["policy"] == "Chao-U@bias")
        ].set_index("seed")
        frontier = runs[
            (runs["condition"] == condition)
            & (runs["policy"] == "Frontier")
        ].set_index("seed")
        for reference in ("own_t90", "frontier_t90", "tmax"):
            for metric in ("fleet", "mobile"):
                column = f"{metric}_rmse_{reference}"
                if column not in chao or column not in frontier:
                    continue
                paired = pd.DataFrame({
                    "chao": chao[column],
                    "frontier": frontier[column],
                }).dropna()
                if len(paired) < 3:
                    continue
                result = paired_tost(
                    paired["chao"].to_numpy(dtype=float),
                    paired["frontier"].to_numpy(dtype=float),
                    MARGIN_M,
                    alpha=ALPHA,
                )
                if result["equivalent"]:
                    decision = "equivalent"
                elif (
                    result["ci90_low"] > MARGIN_M
                    or result["ci90_high"] < -MARGIN_M
                ):
                    decision = "non_equivalent"
                else:
                    decision = "inconclusive"
                rows.append({
                    "condition": condition,
                    "metric": f"{metric}_rmse",
                    "reference_time": reference,
                    "n_pairs": int(len(paired)),
                    "margin_m": MARGIN_M,
                    "mean_chao": float(paired["chao"].mean()),
                    "mean_frontier": float(paired["frontier"].mean()),
                    "mean_diff_chao_minus_frontier": result["mean_diff"],
                    "ci90_low": result["ci90_low"],
                    "ci90_high": result["ci90_high"],
                    "p_tost": result["p_tost_raw"],
                    "tost_method": result["method"],
                    "decision": decision,
                    "equivalent": int(result["equivalent"]),
                })
    return rows


def _report(
    runs: pd.DataFrame,
    equal_rows: list[dict],
    mobility_rows: list[dict],
    tost_rows: list[dict],
    validation: dict,
    out_dir: Path,
) -> str:
    n_seeds = int(runs["seed"].nunique())
    seed_min = int(runs["seed"].min())
    seed_max = int(runs["seed"].max())
    n_conditions = int(runs["condition"].nunique())
    n_policies = int(runs["policy"].nunique())
    lines = [
        "# Equal-time mobility, net displacement, and frontier mechanism",
        "",
        "Read-only analysis over existing per-agent traces. No new simulation.",
        "",
        "## Scope and sources",
        "",
        "- Policy: `Chao-U@bias` paired with `Frontier` on the same seed/condition.",
        f"- Conditions: dense, sparse, dead; {n_seeds} seeds "
        f"({seed_min}-{seed_max}) each.",
        "- Chao-U@bias: `controls_*` seeds 0-29, `p30_*` seeds 30-59.",
        "- Frontier: `main_B` (dense/dead) and `controls_sparse` (sparse) for "
        "seeds 0-29; `p30_*` for seeds 30-59.",
        "- Frontier has no bias/bias_cap switch, so its `main_B` traces remain "
        "valid for the bias-policy comparison.",
        "",
        "## Replay integrity",
        "",
        f"- Runs processed: **{len(runs)}** "
        f"({n_conditions} conditions x {n_policies} policies x "
        f"{n_seeds} seeds).",
        f"- `t90` trace/raw within 1 step: "
        f"**{int(runs['valid_t90'].sum())}/{len(runs)}**.",
        f"- final true coverage exact: "
        f"**{int(runs['valid_coverage'].sum())}/{len(runs)}**.",
        f"- final fleet RMSE exact (1e-6 m): "
        f"**{int(runs['valid_final_rmse'].sum())}/{len(runs)}**.",
        f"- final step/raw `steps_executed` exact: "
        f"**{int(runs['valid_steps'].sum())}/{len(runs)}**.",
        "",
    ]
    if validation.get("frontier_rmse_check_n"):
        lines.extend([
            "- Independent cross-check of Frontier `own_t90` fleet RMSE against "
            "`aggregated/rmse_at_t90_t95_per_run.csv` (dense/dead, seeds 0-29; "
            "the aggregate is `main_B`-based, while sparse uses "
            "`controls_sparse`): "
            f"**{validation['frontier_rmse_check_ok']}/"
            f"{validation['frontier_rmse_check_n']}** within 1e-6 m.",
            "",
        ])
    if validation.get("mismatches"):
        lines.append(
            f"- WARNING: {len(validation['mismatches'])} replay mismatches; "
            "see `p4_validation.csv`."
        )
        lines.append("")

    lines.extend([
        "## Equal-time RMSE",
        "",
        "`frontier_t90` is the paired Frontier threshold step; both policies are "
        "evaluated at that same macro-step. `own_t90` is each run's own threshold "
        "and is not an equal-time comparison.",
        "",
        "| condition | policy | reference | n | fleet mean | fleet median | "
        "mobile mean | mobile median | mean mobile agents |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in equal_rows:
        if row["reference_time"] not in ("frontier_t90", "tmax"):
            continue
        lines.append(
            f"| {row['condition']} | {row['policy']} | "
            f"{row['reference_time']} | {row['n_runs']} | "
            f"{_fmt(row['fleet_rmse_mean'], 3)} | "
            f"{_fmt(row['fleet_rmse_median'], 3)} | "
            f"{_fmt(row['mobile_rmse_mean'], 3)} | "
            f"{_fmt(row['mobile_rmse_median'], 3)} | "
            f"{_fmt(row['mean_mobile_agents'], 2)} |"
        )

    lines.extend([
        "",
        "## Mobility, confinement, distance, and mechanism",
        "",
        "| condition | policy | t90 med | confined step frac | "
        "mobile agents | path (m) | net disp. (m) | net/path | "
        "fallback total | fallback post-t90 | Spearman fb~RMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in mobility_rows:
        lines.append(
            f"| {row['condition']} | {row['policy']} | "
            f"{_fmt(row['t90_median'], 0)} | "
            f"{_fmt(row['confined_agent_step_frac_mean'], 3)} | "
            f"{_fmt(row['mean_mobile_agents_mean'], 2)} | "
            f"{_fmt(row['mean_agent_path_m_mean'], 1)} | "
            f"{_fmt(row['mean_agent_net_disp_m_mean'], 1)} | "
            f"{_fmt(row['mean_displacement_ratio_median'], 3)} | "
            f"{_fmt(row['fallback_frac_total_median'], 4)} | "
            f"{_fmt(row['fallback_frac_post_t90_median'], 4)} | "
            f"{_fmt(row['spearman_fb_rmse_post_t90_median'], 3)} |"
        )

    lines.extend([
        "",
        f"## {n_seeds}-seed paired TOST (+/-0.5 m)",
        "",
        "Difference is `Chao-U@bias - Frontier`; a negative value means lower "
        "error for Chao-U. `equivalent` means the paired 90% CI lies inside "
        "+/-0.5 m at alpha=0.05.",
        "",
        "| condition | metric | reference | n | mean diff | 90% CI | p | "
        "decision |",
        "|---|---|---|---:|---:|---|---:|---|",
    ])
    for row in tost_rows:
        lines.append(
            f"| {row['condition']} | {row['metric']} | "
            f"{row['reference_time']} | {row['n_pairs']} | "
            f"{row['mean_diff_chao_minus_frontier']:+.3f} | "
            f"[{row['ci90_low']:+.3f}, {row['ci90_high']:+.3f}] | "
            f"{row['p_tost']:.4f} | {row['decision']} |"
        )

    lines.extend([
        "",
        "## Definitions and caveats",
        "",
        "- Fleet RMSE at a step: `sqrt(mean_i(err_xy_i^2))` over all six agents.",
        "- Mobile-only RMSE: same expression using only agents with "
        "`is_mobile=1`; blank when no agent is mobile.",
        "- Net displacement is measured from the first logged pose (step 1); "
        "step 0 is not present in the traces. Path length uses `distance_cum` "
        "and therefore includes the first step.",
        "- `T_max` is the run's last executed step, normally 10000; a run that "
        "reaches 100% coverage earlier stops earlier.",
        "- `frontier_fallback` is a per-agent-step indicator; fallback "
        "fractions are fractions of agent-steps (or of agent-steps after t90).",
        "- Frontier traces for seeds 0-29 come from `main_B` (dense/dead) and "
        "`controls_sparse` (sparse); the `main_B` Chao companion is `bias_cap` "
        "and is not used here.",
        "- The existing `p4v2_*` campaign is `Chao-U@bias_cap` + Frontier; it is "
        "not the primary bias analysis.",
        "",
    ])
    report = "\n".join(lines)
    (out_dir / "P4_REPORT.md").write_text(report + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help="output directory",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="smoke test only: first N seeds per source block",
    )
    args = parser.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    sources = _sources()
    if args.limit is not None:
        for source in sources:
            source["seeds"] = list(source["seeds"])[: args.limit]

    raw_by_key: dict[tuple[str, str, int], dict] = {}
    trace_jobs: list[dict] = []
    for source in sources:
        condition = source["condition"]
        policy = source["policy"]
        folder = source["folder"]
        raw = _load_raw(folder, condition, policy)
        for seed in source["seeds"]:
            if seed not in raw:
                raise KeyError(
                    f"missing raw run {seed} in {folder}/{condition}/{policy}"
                )
            raw_by_key[(condition, policy, seed)] = raw[seed]
            trace_jobs.append({
                "condition": condition,
                "policy": policy,
                "folder": folder,
                "seed": seed,
                "path": _trace_path(
                    folder, condition, policy, seed,
                ),
            })

    frontier_t90: dict[tuple[str, int], int] = {}
    for condition in CONDITIONS:
        for seed in range(60):
            key = (condition, "Frontier", seed)
            if key not in raw_by_key:
                continue
            frontier_t90[(condition, seed)] = _as_int(
                raw_by_key[key].get("steps_90"), T_MAX_DEFAULT,
            ) or T_MAX_DEFAULT

    rows: list[dict] = []
    agent_rows: list[dict] = []
    for index, job in enumerate(trace_jobs, start=1):
        condition = job["condition"]
        policy = job["policy"]
        seed = int(job["seed"])
        path: Path = job["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        row, agents = _process_trace(
            path,
            condition,
            policy,
            seed,
            raw_by_key[(condition, policy, seed)],
            frontier_t90[(condition, seed)],
        )
        rows.append(row)
        agent_rows.extend(agents)
        if index % 30 == 0 or index == len(trace_jobs):
            elapsed = time.time() - started
            rate = elapsed / index
            remaining = rate * (len(trace_jobs) - index)
            print(
                f"  {index}/{len(trace_jobs)} traces  "
                f"elapsed={elapsed / 60:.1f} min  "
                f"eta={remaining / 60:.1f} min",
                flush=True,
            )

    runs = pd.DataFrame(rows)
    agents = pd.DataFrame(agent_rows)
    equal_rows, mobility_rows = _summary_rows(runs)
    tost_rows = _tost_rows(runs)

    run_fields = list(rows[0].keys())
    agent_fields = list(agent_rows[0].keys())
    equal_fields = list(equal_rows[0].keys())
    mobility_fields = list(mobility_rows[0].keys())
    tost_fields = list(tost_rows[0].keys())

    _write_csv(out_dir / "p4_run_metrics.csv", rows, run_fields)
    _write_csv(
        out_dir / "p4_agent_displacement.csv", agent_rows, agent_fields,
    )
    _write_csv(
        out_dir / "p4_equal_time_summary.csv", equal_rows, equal_fields,
    )
    _write_csv(
        out_dir / "p4_mobility_summary.csv", mobility_rows, mobility_fields,
    )
    _write_csv(out_dir / "p4_paired_tost.csv", tost_rows, tost_fields)

    # Validation table: one line per run plus explicit failure reasons.
    validation_rows = []
    mismatches = []
    for row in rows:
        failures = []
        if not row["valid_t90"]:
            failures.append("t90")
        if not row["valid_coverage"]:
            failures.append("coverage")
        if not row["valid_final_rmse"]:
            failures.append("final_rmse")
        if not row["valid_steps"]:
            failures.append("steps_executed")
        validation_rows.append({
            "condition": row["condition"],
            "policy": row["policy"],
            "seed": row["seed"],
            "t90_raw": row["t90_raw"],
            "t90_trace": row["t90_trace"],
            "final_coverage_trace": row["final_coverage_true"],
            "final_coverage_raw": row["raw_final_coverage_true"],
            "final_rmse_trace": row["final_fleet_rmse"],
            "final_rmse_raw": row["raw_rmse_xy_m_final"],
            "steps_trace": row["steps_executed"],
            "steps_raw": row["raw_steps_executed"],
            "failures": ";".join(failures),
        })
        if failures:
            mismatches.append(validation_rows[-1])
    _write_csv(
        out_dir / "p4_validation.csv",
        validation_rows,
        list(validation_rows[0].keys()),
    )

    # Independent check of Frontier own-t90 fleet RMSE against the existing
    # 30-seed aggregate (bias_cap and bias share the Frontier policy).
    frontier_check_n = 0
    frontier_check_ok = 0
    aggregate_path = (
        CAMPAIGN / "aggregated" / "rmse_at_t90_t95_per_run.csv"
    )
    if aggregate_path.is_file():
        aggregate = pd.read_csv(aggregate_path)
        for _, ref in aggregate.iterrows():
            if str(ref["method"]) != "Frontier":
                continue
            condition = str(ref["condition"])
            # The aggregate is main_B-based.  This analysis uses controls_sparse for the
            # sparse Frontier seeds 0-29, so that block is validated against
            # its own raw row instead of this aggregate.
            if condition == "sparse":
                continue
            seed = int(ref["run_id"])
            match = runs[
                (runs["condition"] == condition)
                & (runs["policy"] == "Frontier")
                & (runs["seed"] == seed)
            ]
            if match.empty:
                continue
            frontier_check_n += 1
            value = float(match.iloc[0]["fleet_rmse_own_t90"])
            if math.isclose(
                value, float(ref["rmse_at_t90"]),
                rel_tol=0.0, abs_tol=1e-6,
            ):
                frontier_check_ok += 1

    validation = {
        "mismatches": mismatches,
        "frontier_rmse_check_n": frontier_check_n,
        "frontier_rmse_check_ok": frontier_check_ok,
    }

    _report(
        runs, equal_rows, mobility_rows, tost_rows, validation, out_dir,
    )

    # Hash every output except the manifest itself.
    hash_lines = []
    for path in sorted(out_dir.iterdir()):
        if not path.is_file() or path.name == "MANIFEST_P4.txt":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_lines.append(f"{digest}  {path.name}")
    (out_dir / "MANIFEST_P4.txt").write_text(
        "Equal-time mobility, net displacement, frontier mechanism\n"
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        "Read-only analysis; no new simulation.\n"
        f"Runs: {len(runs)}\n"
        f"Conditions: {', '.join(CONDITIONS)}\n"
        f"Policies: {', '.join(POLICIES)}\n"
        f"Seeds: 0-59\n"
        f"Margin: {MARGIN_M} m; alpha={ALPHA}\n\n"
        "SHA256:\n"
        + "\n".join(hash_lines)
        + "\n",
        encoding="utf-8",
    )

    print(
        f"wrote {len(rows)} run rows and {len(agent_rows)} agent rows to "
        f"{out_dir} in {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    if mismatches:
        print(f"WARNING: {len(mismatches)} validation mismatches", flush=True)
    else:
        print("validation: all replay checks passed", flush=True)


if __name__ == "__main__":
    main()
