"""Run one campaign cell: a set of methods x paired seeds under one condition.

Every run appends one row to a per-method CSV as soon as it finishes, so an
interrupted cell resumes where it stopped (seeds already present are skipped).
With a localization condition (--loc ekf_* or loc_perfect) a per-step trace is
also written next to the CSV unless --no-traces is given.

The CSV file name encodes every non-default dimension of the cell, e.g.

    raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci@range5m__Chao-U@bias.csv

Dimension values are also stored as CSV columns.

Examples (run from the repository root):

    python experiments/run_baseline.py --methods Frontier --loc ekf_dense \
        --localization-variant ci --loc-error-epsilon 0.01 \
        --range-measurement-range-m 5 --run-start 0 --limit 30 \
        --out-dir results/localization/campaign/main_B
    python experiments/run_baseline.py --methods Chao-U --chao-bias ...

The cells of the paper are listed in scripts/campaign/cells.py.
"""

import argparse
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    GRID_SIZE, NUM_AGENTS, MAX_STEPS, NUM_RUNS, DEFAULT_FOV_RADIUS,
    DEFAULT_OBSTACLE_RATIO, DEFAULT_P_MISS, DEFAULT_SIGMA_LOC,
    ADAPTIVE_K, NUM_WORKERS, LOCALIZATION_ERROR_EPSILON,
    METHOD_FRONTIER, METHOD_CHAO_U, INFO_MODEL,
)
from experiments._runner import (
    run_episode, RAW_CSV_FIELDS, TIMING_FIELDS, LOCALIZATION_FIELDS,
    validate_noise_parameters,
)
from policies.factory import AVAILABLE_METHODS
from utils.paths import raw_csv_path

OUT_DIR = "results/baseline"

# Methods run when neither --method nor --methods is given.
DEFAULT_METHODS = [METHOD_FRONTIER, METHOD_CHAO_U]


def _cell_tag(info_model, fov_radius, obstacle_ratio, num_agents, comm_range):
    """Filename tag encoding all NON-default dimensions of the cell.

    comm_limited R=FOV model: the range defaults to fov (no range part when
    range == fov, so the default cell is "comm_limited" and R=7.5 gives
    "comm_limited@7.5"). Non-default fov / obstacles / agents each get their
    own @part.
    """
    if info_model != "comm_limited":
        return info_model
    parts = [info_model]
    if abs(float(fov_radius) - float(DEFAULT_FOV_RADIUS)) > 1e-9:
        parts.append(f"fov{float(fov_radius):g}")
    if abs(float(obstacle_ratio) - float(DEFAULT_OBSTACLE_RATIO)) > 1e-9:
        parts.append(f"obs{float(obstacle_ratio):g}")
    if num_agents != NUM_AGENTS:
        parts.append(f"agents{num_agents}")
    if (comm_range is not None
            and abs(float(comm_range) - float(fov_radius)) > 1e-9):
        parts.append(f"{float(comm_range):g}")
    return "@".join(parts)


def _csv_path(tag, method, variant=None):
    return raw_csv_path(OUT_DIR, tag, method, variant=variant)


def _load_done(path, expected_fields=None):
    import csv
    done = {}
    if os.path.exists(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if expected_fields is not None and reader.fieldnames is not None:
                if list(reader.fieldnames) != list(expected_fields):
                    raise ValueError(f"schema mismatch in {path}")
            for row in reader:
                done[int(row["run"])]=row
    return done
def _fields(timing):
    return RAW_CSV_FIELDS + (TIMING_FIELDS if timing else [])


def _append_row(path, row, timing=False):
    fields = _fields(timing)
    if row.get("loc_condition"):
        fields += LOCALIZATION_FIELDS
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new_file:
        import csv as _c
        with open(path, "r", newline="", encoding="utf-8") as f:
            fields = next(_c.reader(f), fields)
    with open(path, "a", newline="", encoding="utf-8") as f:
        import csv as _c
        w = _c.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k) for k in fields})


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--info-model", type=str, default=INFO_MODEL)
    ap.add_argument("--comm-range", type=float, default=None,
                    help="comm_limited range in grid cells (default = fov)")
    ap.add_argument("--range-measurement-range-m", type=float, default=None,
                    help="maximum range-measurement distance in metres "
                         "(default = communication range)")
    ap.add_argument("--fov", type=int, default=DEFAULT_FOV_RADIUS,
                    help="FOV radius in cells")
    ap.add_argument("--obstacles", type=float, default=DEFAULT_OBSTACLE_RATIO,
                    help="obstacle ratio")
    ap.add_argument("--agents", type=int, default=NUM_AGENTS,
                    help="number of agents")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--loc", choices=["perfect", "loc_perfect",
                                      "ekf_dense", "ekf_sparse",
                                      "ekf_dead"], default="perfect")
    ap.add_argument(
        "--loc-error-epsilon", type=float,
        choices=[0.005, 0.01, 0.03],
        default=LOCALIZATION_ERROR_EPSILON,
        help="calibrated RMS dead-reckoning error fraction at 100 m",
    )
    ap.add_argument(
        "--map-obstacle-rule", choices=["V1", "V2"], default="V2",
        help="V1 permanent contact-map union; V2 latest timestamp wins",
    )
    ap.add_argument(
        "--localization-variant", choices=["inflation", "ci"],
        default=None,
        help="range-update covariance method: inflation (A) or CI (B)",
    )
    ap.add_argument(
        "--filter", choices=["ci", "naive", "ci_no_skip"],
        default="ci",
        help="range-update covariance filter: ci (skip when trace worsens), "
             "naive (accept every update without CI), ci_no_skip (accept best "
             "CI weight even when trace does not improve)",
    )
    ap.add_argument("--p-miss", type=float, default=DEFAULT_P_MISS,
                    help="per-cell probability of missing an FOV observation")
    ap.add_argument("--sigma-loc", type=float, default=DEFAULT_SIGMA_LOC,
                    help="Gaussian standard deviation for perceived position")
    method_group = ap.add_mutually_exclusive_group()
    method_group.add_argument("--method", type=str, default=None,
                              help="run one executable method")
    method_group.add_argument("--methods", type=str, dest="methods",
                              help="comma-separated subset of executable methods")
    ap.add_argument("--chao-cap", action="store_true")
    ap.add_argument("--chao-bias", action="store_true")
    ap.add_argument("--chao-bias-cap", action="store_true")
    ap.add_argument("--chao-pending", action="store_true")
    ap.add_argument(
        "--adaptive-k", type=float, default=ADAPTIVE_K,
        help="K of the adaptive rule alpha = U_norm/(U_norm+K) for the "
             "U-estimator policies (default: config.ADAPTIVE_K, i.e. 0.5). "
             "When it differs from the default the cell tag gains @K<value>; "
             "the default path is unchanged.",
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="only run first N runs per cell (smoke test)")
    ap.add_argument("--run-start", type=int, default=0,
                    help="first run index (supports pilots using high indices)")
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--no-traces", action="store_true",
                    help="do not write full per-step localization traces "
                         "(per-run NEES/coverage summaries are still saved)")
    ap.add_argument("--save-final-maps", action="store_true",
                    help="save fleet belief/true visited maps as a per-run "
                         "maps/<condition>/<policy>/seed_<N>.npz file")
    ap.add_argument("--maps-dir", type=str,
                    default=os.path.join("results", "localization",
                                         "campaign", "maps"),
                    help="root directory for --save-final-maps output")
    ap.add_argument("--cpu-timing", action="store_true",
                    help="CPU-timing phase: measure policy decision cost "
                         "(serial, results in results/cpu/, base schema + "
                         "policy_cpu_s/ms_per_decision)")
    ap.add_argument("--decision", type=str, default="hyperbolic",
                    choices=["hyperbolic", "threshold"],
                    help="decision strategy for the 3 adaptive U-estimators")
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="tau for --decision threshold (alpha=0 if U_norm<tau)")
    args = ap.parse_args()
    if args.run_start < 0:
        ap.error("--run-start must be non-negative")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be a positive integer")
    if (args.range_measurement_range_m is not None
            and args.range_measurement_range_m < 0.0):
        ap.error("--range-measurement-range-m must be non-negative")
    try:
        validate_noise_parameters(args.p_miss, args.sigma_loc)
    except ValueError as error:
        ap.error(str(error))
    # EKF runs must state the range-update family explicitly: "ci" is the
    # filter of the paper, "inflation" is the negative control A.
    if args.loc in ("ekf_dense", "ekf_sparse", "ekf_dead"):
        if args.localization_variant is None:
            ap.error("--localization-variant {inflation,ci} is required "
                     "for EKF conditions")
    elif args.localization_variant is None:
        args.localization_variant = "inflation"  # unused without EKF
    if args.filter == "ci_no_skip" and args.localization_variant != "ci":
        ap.error(
            "--filter ci_no_skip requires --localization-variant ci"
        )
    if args.save_final_maps and args.loc == "perfect":
        ap.error(
            "--save-final-maps requires --loc ekf_dense/ekf_sparse/"
            "ekf_dead (or loc_perfect)"
        )

    timing = args.cpu_timing
    noisy = args.p_miss != 0.0 or args.sigma_loc != 0.0
    if args.loc == "perfect":
        OUT_DIR = args.out_dir or (
            "results/noise" if noisy else "results/baseline"
        )
    else:
        OUT_DIR = args.out_dir or os.path.join(
            "results", "localization", "runs", args.loc
        )
        if noisy:
            ap.error("--p-miss and --sigma-loc cannot be combined with --loc")
    if timing:
        OUT_DIR = os.path.join(OUT_DIR, "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)
    num_runs = args.limit if args.limit is not None else NUM_RUNS
    run_indices = range(args.run_start, args.run_start + num_runs)
    t0 = time.time()

    info_model = args.info_model
    fov_radius = args.fov
    obstacle_ratio = args.obstacles
    num_agents = args.agents
    comm_range = args.comm_range
    if info_model == "comm_limited":
        # R = FOV model: range defaults to the FOV (sweep-aware).
        comm_range = fov_radius if comm_range is None else comm_range
    else:
        comm_range = None

    if args.chao_cap:
        chao_variant = "cap"
    elif args.chao_bias:
        chao_variant = "bias"
    elif args.chao_bias_cap:
        chao_variant = "bias_cap"
    elif args.chao_pending:
        chao_variant = "pending"
    else:
        chao_variant = None

    available_methods = set(AVAILABLE_METHODS)
    methods = ([args.method] if args.method else
               args.methods.split(",") if args.methods else
               list(DEFAULT_METHODS))
    invalid_methods = [method for method in methods
                       if method not in available_methods]
    if invalid_methods:
        ap.error(f"unknown method(s): {', '.join(invalid_methods)}")
    # The Chao-U variant must be explicit: --chao-bias is the estimator of
    # the paper, --chao-bias-cap the bounded variant of the main campaign.
    if METHOD_CHAO_U in methods and chao_variant is None:
        ap.error("Chao-U requires one of --chao-bias / --chao-bias-cap / "
                 "--chao-pending / --chao-cap")

    tag = _cell_tag(info_model, fov_radius, obstacle_ratio, num_agents,
                    comm_range)
    if args.loc == "loc_perfect":
        tag = f"{tag}@loc_perfect"
    elif args.loc != "perfect":
        tag = f"{tag}@{args.loc}"
        tag = (
            f"{tag}@eps{args.loc_error_epsilon * 100:g}pct"
            f"_{args.map_obstacle_rule}"
        )
        if args.localization_variant != "inflation":
            if args.filter == "ci":
                tag = f"{tag}@filter-ci"
            else:
                tag = f"{tag}@filter-{args.filter}"
        elif args.filter != "ci":
            tag = f"{tag}@filter-{args.filter}"
        if args.range_measurement_range_m is not None:
            tag = f"{tag}@range{args.range_measurement_range_m:g}m"
    if args.decision == "threshold":
        tag = f"{tag}@thr{args.threshold:g}"
    if args.p_miss != 0.0 or args.sigma_loc != 0.0:
        tag = f"{tag}@p{args.p_miss:g}_s{args.sigma_loc:g}"
    if not math.isclose(args.adaptive_k, ADAPTIVE_K, rel_tol=0.0, abs_tol=1e-12):
        if args.adaptive_k <= 0:
            ap.error("--adaptive-k must be positive")
        tag = f"{tag}@K{args.adaptive_k:g}"
    if timing:
        tag = "cpu_" + tag
    workers = 1 if timing else args.workers
    print(f"=== {'cpu-timing' if timing else 'campaign'}: {info_model} "
          f"[{tag}] FOV={fov_radius} obs={obstacle_ratio} agents={num_agents} "
          f"R={comm_range} decision={args.decision} "
          f"tau={args.threshold} ===", flush=True)
    for method in methods:
        variant = chao_variant if method == METHOD_CHAO_U else None
        path = _csv_path(tag, method, variant)
        done = _load_done(path)
        todo = [r for r in run_indices if r not in done]
        if not todo:
            print(f"  {method}: already complete", flush=True)
            continue
        print(f"  {method}: {len(todo)} runs", flush=True)
        _run_parallel([(method, info_model, r, variant,
                        comm_range, fov_radius, obstacle_ratio,
                        num_agents, args.p_miss, args.sigma_loc, args.loc)
                       for r in todo], path, workers, timing,
                      args.decision, (args.threshold if args.decision == "threshold" else None),
                      args.loc_error_epsilon, args.map_obstacle_rule,
                      args.localization_variant,
                      args.range_measurement_range_m,
                      write_traces=not args.no_traces,
                      save_final_maps=args.save_final_maps,
                      maps_dir=args.maps_dir,
                      filter=args.filter,
                      adaptive_k=args.adaptive_k)

    print(f"\n{'cpu-timing' if timing else 'campaign'} done in "
          f"{time.time() - t0:.1f}s -> results in {OUT_DIR}", flush=True)


def _run_parallel(jobs, path, workers, timing=False, decision="hyperbolic",
                  tau=None, loc_error_epsilon=LOCALIZATION_ERROR_EPSILON,
                  map_obstacle_rule="V2",
                  localization_variant="inflation",
                  range_measurement_range_m=None, write_traces=True,
                  save_final_maps=False, maps_dir=None, filter="ci",
                  adaptive_k=ADAPTIVE_K):
    """Run jobs (method, info_model, run, chao_variant, comm_range,
    fov_radius, obstacle_ratio, num_agents, p_miss, sigma_loc, loc) in
    parallel and append each result from the main process as soon as it
    arrives. workers=1 runs inline (serial) so per-decision CPU timings are
    free of process-pool contention."""
    import csv
    from utils.seed_manager import env_seed_for_run

    queued = [
        (m, im, r, env_seed_for_run(r), cv, cr, fv, ob, na, pm, sl, loc)
        for m, im, r, cv, cr, fv, ob, na, pm, sl, loc in jobs
    ]

    n = 0
    if workers == 1:
        for tup in queued:
            res = _run_one(tup, timing, decision, tau,
                           loc_error_epsilon, map_obstacle_rule,
                           localization_variant,
                           range_measurement_range_m,
                           return_trace=write_traces,
                           save_final_maps=save_final_maps,
                           filter=filter,
                           adaptive_k=adaptive_k)
            m, im, r = tup[0], tup[1], tup[2]
            if save_final_maps:
                _save_final_maps(res, maps_dir)
            n += 1
            _append_row(path, res, timing)
            _append_localization_trace(path, res)
            print(f"    [{im} | {m}] run {r}: s90={res['steps_90']}, "
                  f"cov={res['final_coverage']:.1f}%, "
                  f"fus={res.get('fusion_events', 0)}, "
                  f"t={res['wall_time_s']:.1f}s, "
                  f"ms/d={res.get('ms_per_decision')} "
                  f"({n}/{len(jobs)} in this batch)", flush=True)
        return

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, tup, timing, decision, tau,
                          loc_error_epsilon, map_obstacle_rule,
                          localization_variant,
                          range_measurement_range_m,
                          return_trace=write_traces,
                          save_final_maps=save_final_maps,
                          filter=filter,
                          adaptive_k=adaptive_k):
                (tup[0], tup[1], tup[2]) for tup in queued}
        for fut in as_completed(futs):
            m, im, r = futs[fut]
            try:
                res = fut.result()
                if save_final_maps:
                    _save_final_maps(res, maps_dir)
            except Exception as exc:
                print(f"    [{im} | {m}] run {r}: FAILED {exc}", flush=True)
                continue
            n += 1
            _append_row(path, res, timing)
            _append_localization_trace(path, res)
            print(f"    [{im} | {m}] run {r}: s90={res['steps_90']}, "
                  f"cov={res['final_coverage']:.1f}%, "
                  f"fus={res.get('fusion_events', 0)}, "
                  f"t={res['wall_time_s']:.1f}s "
                  f"({n}/{len(jobs)} in this batch)", flush=True)


def _run_one(tup, timing=False, decision="hyperbolic", tau=None,
             loc_error_epsilon=LOCALIZATION_ERROR_EPSILON,
             map_obstacle_rule="V2",
             localization_variant="inflation",
             range_measurement_range_m=None, return_trace=True,
             save_final_maps=False, filter="ci", adaptive_k=ADAPTIVE_K):
    """Module-level picklable worker: one episode."""
    m, im, r, es, cv, cr, fv, ob, na, pm, sl, loc = tup
    return run_episode(m, im, r, es, fov_radius=fv,
                       K=adaptive_k, grid_size=GRID_SIZE, num_agents=na,
                       obstacle_ratio=ob, max_steps=MAX_STEPS,
                       chao_variant=cv, comm_range=cr, timing=timing,
                       decision=decision, tau=tau,
                       p_miss=pm, sigma_loc=sl,
                       loc=loc,
                       localization_variant=localization_variant,
                       loc_error_epsilon=loc_error_epsilon,
                       map_obstacle_rule=map_obstacle_rule,
                       range_measurement_range_m=range_measurement_range_m,
                       return_trace=return_trace,
                       save_final_maps=save_final_maps,
                       filter=filter)


def _condition_for_maps(loc_condition):
    """Map runner loc_condition (loc_ekf_dense) to the map folder name (dense)."""
    value = str(loc_condition or "")
    if value.startswith("loc_ekf_"):
        return value[len("loc_ekf_"):]
    if value.startswith("loc_"):
        return value[len("loc_"):]
    return value or "unknown"


def _policy_for_maps(result):
    method = str(result.get("method", ""))
    if method == "Chao-U":
        return f"Chao-U@{result.get('chao_version') or 'bias_cap'}"
    return method


def _save_final_maps(result, maps_dir):
    """Write one seed_<N>.npz with belief_visited and true_visited bool maps."""
    final_maps = result.get("final_maps")
    if not final_maps:
        raise RuntimeError(
            f"run {result.get('run')} did not return final maps"
        )
    condition = re.sub(
        r"[^\w.@\-]", "_", _condition_for_maps(result.get("loc_condition"))
    )
    policy = re.sub(r"[^\w.@\-]", "_", _policy_for_maps(result))
    seed = int(result["run"])
    directory = os.path.join(maps_dir or "", condition, policy)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"seed_{seed}.npz")
    belief = np.asarray(final_maps["belief_visited"], dtype=np.bool_)
    true = np.asarray(final_maps["true_visited"], dtype=np.bool_)
    if belief.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError(f"belief map shape {belief.shape} != 100x100")
    if true.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError(f"true map shape {true.shape} != 100x100")
    np.savez_compressed(path, belief_visited=belief, true_visited=true)
    return path


def _append_localization_trace(raw_path, result):
    trace = result.get("localization_trace")
    if not trace:
        return
    import csv
    import re

    stem = os.path.splitext(os.path.basename(raw_path))[0]
    safe = re.sub(r"[^\w.@\-]", "_", stem)
    trace_dir = os.path.join(os.path.dirname(raw_path), "traces", safe)
    os.makedirs(trace_dir, exist_ok=True)
    trace_path = os.path.join(
        trace_dir, f"run_{int(result['run']):02d}.csv"
    )
    fields = list(trace[0])
    with open(trace_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(trace)


if __name__ == "__main__":
    main()
