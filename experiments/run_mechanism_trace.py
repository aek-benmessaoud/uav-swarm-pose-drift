"""Frontier-mechanism trace: fallbacks after frontier exhaustion vs RMSE.

Replays campaign episodes under the main-campaign configuration (info model
comm_limited, localization variant ci, epsilon 1%, V2 map rule) with per-step
traces. The per-step schema carries the log-only `frontier_fallback` flag
(BFS exhausted -> random valid move) added to explore_action; seeds and RNG
streams are unchanged, so the replays reproduce the campaign trajectories
exactly (verified against main_B aggregates in the analysis step).

Diagnostics only: these replays are not part of the campaign statistics.

Usage:
    python experiments/run_mechanism_trace.py               # runs 0 and 1
    python experiments/run_mechanism_trace.py --runs 0 1 2  # more seeds
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from experiments.run_baseline import _run_one, _append_localization_trace
from utils.seed_manager import env_seed_for_run

CONDITIONS = {
    "dense": "ekf_dense",
    "sparse": "ekf_sparse",
    "dead": "ekf_dead",
}
METHODS = ["Frontier", "Chao-U"]
CHAO_VARIANT = {"Frontier": None, "Chao-U": "bias_cap"}

OUT_DIR = Path("results/mechanism_trace")
SUMMARY_FIELDS = [
    "condition", "method", "run", "env_seed", "steps_90", "final_coverage",
    "rmse_xy_m_final", "fallback_frac_total", "fallback_frac_post_t90",
    "rmse_at_t90", "spearman_fb_rmse_post_t90", "wall_time_s",
]


def step_summary(trace_rows):
    """Per-episode mechanism statistics from per-step per-agent rows."""
    by_step = {}
    for row in trace_rows:
        step = int(row["macro_step"])
        entry = by_step.setdefault(step, {"err": [], "fb": 0, "n": 0,
                                          "cov": float(row["coverage_true"])})
        err = row["err_xy_m"]
        if err not in ("", None):
            entry["err"].append(float(err))
        entry["fb"] += int(row["frontier_fallback"])
        entry["n"] += 1

    steps = sorted(by_step)
    rmse = np.array([
        np.sqrt(np.mean(np.square(by_step[s]["err"])))
        if by_step[s]["err"] else np.nan
        for s in steps
    ])
    fb_frac = np.array([by_step[s]["fb"] / by_step[s]["n"] for s in steps])
    cov = np.array([by_step[s]["cov"] for s in steps])

    t90 = next((s for s, c in zip(steps, cov) if c >= 90.0), None)
    if t90 is None:
        return {"steps_90": None, "fallback_frac_post_t90": None,
                "rmse_at_t90": None, "spearman_fb_rmse_post_t90": None}
    post = np.array(steps) >= t90
    fb_post = fb_frac[post]
    rmse_post = rmse[post]
    finite = np.isfinite(rmse_post)
    if finite.sum() >= 10 and np.std(fb_post[finite]) > 0 \
            and np.std(rmse_post[finite]) > 0:
        from scipy import stats
        rho = stats.spearmanr(fb_post[finite], rmse_post[finite]).statistic
    else:
        rho = None
    return {
        "steps_90": t90,
        "fallback_frac_post_t90": float(np.mean(fb_post)),
        "rmse_at_t90": float(rmse[np.array(steps) == t90][0]),
        "spearman_fb_rmse_post_t90": None if rho is None else float(rho),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "summary.csv"
    done = set()
    if summary_path.exists():
        with open(summary_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["condition"], row["method"], int(row["run"])))

    write_header = not summary_path.exists()
    total = len(CONDITIONS) * len(METHODS) * len(args.runs)
    n = 0
    for cond, loc in CONDITIONS.items():
        for method in METHODS:
            for run_index in args.runs:
                n += 1
                tag = (cond, method, run_index)
                if tag in done:
                    print(f"[{n}/{total}] skip existing {tag}", flush=True)
                    continue
                raw_path = OUT_DIR / f"{loc}__{method.replace('@', '_')}.csv"
                trace_file = (OUT_DIR / "traces"
                              / f"{loc}__{method.replace('@', '_')}"
                              / f"run_{run_index:02d}.csv")
                if trace_file.exists():
                    print(f"[{n}/{total}] trace exists, summary row missing: "
                          f"{tag}; recompute stats", flush=True)
                    continue
                t0 = time.time()
                env_seed = env_seed_for_run(run_index)
                res = _run_one(
                    (method, "comm_limited", run_index, env_seed,
                     CHAO_VARIANT[method], None, 5, 0.05, 6, 0.0, 0.0, loc),
                    loc_error_epsilon=0.01,
                    map_obstacle_rule="V2",
                    localization_variant="ci",
                    return_trace=True,
                )
                _append_localization_trace(str(raw_path), res)
                trace_rows = res["localization_trace"]
                mech = step_summary(trace_rows)
                fallback_total = float(np.mean([
                    int(row["frontier_fallback"]) for row in trace_rows
                ]))
                with open(summary_path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
                    if write_header:
                        writer.writeheader()
                        write_header = False
                    writer.writerow({
                        "condition": cond,
                        "method": method,
                        "run": run_index,
                        "env_seed": env_seed,
                        "steps_90": res["steps_90"],
                        "final_coverage": f"{res['final_coverage_true']:.2f}",
                        "rmse_xy_m_final": f"{res['rmse_xy_m_final']:.3f}",
                        "fallback_frac_total": f"{fallback_total:.4f}",
                        "fallback_frac_post_t90": (
                            "" if mech["fallback_frac_post_t90"] is None
                            else f"{mech['fallback_frac_post_t90']:.4f}"
                        ),
                        "rmse_at_t90": (
                            "" if mech["rmse_at_t90"] is None
                            else f"{mech['rmse_at_t90']:.3f}"
                        ),
                        "spearman_fb_rmse_post_t90": (
                            "" if mech["spearman_fb_rmse_post_t90"] is None
                            else f"{mech['spearman_fb_rmse_post_t90']:.3f}"
                        ),
                        "wall_time_s": f"{time.time() - t0:.1f}",
                    })
                print(f"[{n}/{total}] {tag}: s90={res['steps_90']}, "
                      f"cov={res['final_coverage_true']:.2f}%, "
                      f"fb_post={mech['fallback_frac_post_t90']}, "
                      f"t={time.time() - t0:.0f}s", flush=True)
    print("mechanism trace done")


if __name__ == "__main__":
    main()
