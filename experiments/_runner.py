"""
Single-episode runner and CSV schema.

Each completed run is appended immediately to a per-(method, cell) raw CSV;
on restart, runs already present in the CSV are skipped.
"""

import os
import sys
import time
import csv
import math
import json
import hashlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import (
    ADAPTIVE_K, LOCALIZATION_DT_S,
    LOCALIZATION_ERROR_EPSILON,
)
from env import GridEnv
from metrics import coverage_percent, steps_to_threshold, overlap_ratio, unseen_estimator
from policies.factory import build_policy
from utils.seed_manager import env_seed_for_run, policy_seed_for

RAW_CSV_FIELDS = [
    "method", "info_model", "run", "env_seed",
    "steps_90", "steps_95", "steps_99", "censored", "success_90",
    "overlap", "final_U", "final_coverage", "alpha_mean", "alpha_sat_frac",
    "chao_version", "decision", "fov_radius", "obstacle_ratio", "num_agents",
    "comm_range", "fusion_events", "rendezvous_steps",
    "wall_time_s", "p_miss", "sigma_loc", "map_sha256",
]

# Optional CPU-timing columns (only written when --cpu-timing is active, into a
# separate results dir; campaign CSVs keep the base schema).
TIMING_FIELDS = [
    "policy_cpu_s", "ms_per_decision",
]

LOCALIZATION_FIELDS = [
    "loc_condition", "localization_variant", "map_obstacle_rule",
    "loc_error_epsilon", "range_measurement_range_m",
    "sigma_p_m", "sigma_psi_rad", "steps_executed",
    "t_phys_to_90_s", "t_phys_total_s", "safety_stop_frac",
    "rmse_xy_m", "rmse_xy_m_final", "trace_p_xy_final_m2",
    "anees_mean", "anees_median", "nees_gt_chi2_99_frac",
    "steps_belief_done", "belief_done_censored",
    "final_coverage_true_at_belief_done", "steps_all_confined",
    "rmse_theta_rad", "update_rate", "mean_neighbors",
    "mean_measurement_neighbors",
    "final_coverage_true", "final_coverage_belief",
    "coverage_belief_whole", "ci_skipped_frac",
    "ci_trace_ratio_n", "ci_trace_ratio_mean", "ci_trace_ratio_median",
    "map_misregistration_frac", "confined_agents",
    "update_opportunities", "updates_per_agent_step",
    "sat_frac_chao_true", "edge_targeting_frac",
    "relative_error_inter_agents_m", "cond_p_bar_max",
    # Later additions (appended: older CSVs keep their own header on resume)
    "filter", "threshold_convention",
    "moving_n_final", "moving_n_last100", "moving_agent_step_frac",
    "moving_frac_post_t90", "fallback_frac",
    "decision_time_s", "decision_time_us", "astar_calls", "astar_per_decision",
]


def run_episode(method_name, info_model, run_index, env_seed, fov_radius=5,
                K=ADAPTIVE_K, grid_size=100, num_agents=6,
                obstacle_ratio=0.05, p_miss=0.0, sigma_loc=0.0,
                max_steps=10000, num_workers=None, task_id=None,
                chao_variant=None, comm_range=None, timing=False,
                decision="hyperbolic", tau=None, loc="perfect",
                localization_variant="inflation",
                filter="ci",
                map_obstacle_rule="V2",
                range_measurement_range_m=None,
                loc_error_epsilon=LOCALIZATION_ERROR_EPSILON,
                return_trace=True, save_final_maps=False):
    """Run ONE episode. Returns a result dict (pure function, picklable)."""
    validate_noise_parameters(p_miss, sigma_loc)
    if loc == "loc_perfect":
        if p_miss != 0.0 or sigma_loc != 0.0:
            raise ValueError(
                "p_miss and sigma_loc cannot be combined with loc_perfect"
            )
        from experiments.localization import run_localization_episode

        result = run_localization_episode(
            method_name, info_model, run_index, env_seed,
            loc_condition="loc_perfect", fov_radius=fov_radius,
            K=K, grid_size=grid_size, num_agents=num_agents,
            obstacle_ratio=obstacle_ratio, max_steps=max_steps,
            chao_variant=chao_variant, decision=decision, tau=tau,
            comm_range=comm_range,
            range_measurement_range_m=range_measurement_range_m,
            range_variant=localization_variant,
            filter=filter,
            map_obstacle_rule=map_obstacle_rule,
            init_covariance=np.zeros((3, 3), dtype=np.float64),
            noise_scale=0.0, range_scale=0.0,
            loc_error_epsilon=None,
            return_trace=return_trace,
            return_maps=save_final_maps,
        )
        return _attach_final_maps(result) if save_final_maps else result
    if loc in ("ekf_dense", "ekf_sparse", "ekf_dead"):
        if p_miss != 0.0 or sigma_loc != 0.0:
            raise ValueError(
                "p_miss and sigma_loc cannot be combined with the EKF modes"
            )
        from experiments.localization import run_localization_episode

        result = run_localization_episode(
            method_name, info_model, run_index, env_seed,
            loc_condition=f"loc_{loc}", fov_radius=fov_radius,
            K=K, grid_size=grid_size, num_agents=num_agents,
            obstacle_ratio=obstacle_ratio, max_steps=max_steps,
            chao_variant=chao_variant, decision=decision, tau=tau,
            comm_range=comm_range,
            range_measurement_range_m=range_measurement_range_m,
            range_variant=localization_variant,
            filter=filter,
            map_obstacle_rule=map_obstacle_rule,
            loc_error_epsilon=loc_error_epsilon,
            return_trace=return_trace,
            return_maps=save_final_maps,
        )
        return _attach_final_maps(result) if save_final_maps else result
    if save_final_maps:
        raise ValueError(
            "save_final_maps requires a localization mode "
            "(loc_perfect or ekf_dense/ekf_sparse/ekf_dead)"
        )
    if loc != "perfect":
        raise ValueError(
            "loc must be perfect, loc_perfect, ekf_dense, "
            "ekf_sparse, or ekf_dead"
        )
    env = GridEnv(grid_size=grid_size, num_agents=num_agents,
                  obstacle_ratio=obstacle_ratio, seed=env_seed,
                  info_model=info_model, p_miss=p_miss, sigma_loc=sigma_loc,
                  comm_range=comm_range)
    map_sha256 = hashlib.sha256(
        np.ascontiguousarray(env.obstacle_map, dtype=np.uint8).tobytes()
    ).hexdigest()

    policies = [
        build_policy(method_name,
                     seed=policy_seed_for(env_seed, i),
                     fov_radius=fov_radius, K=K,
                     chao_variant=chao_variant, decision=decision, tau=tau)
        for i in range(num_agents)
    ]

    coverage_history = [coverage_percent(env)]
    alphas = []
    fusion_events = 0
    rendezvous_steps = 0

    policy_cpu = 0.0
    decisions = 0
    t0 = time.time()
    for step in range(1, max_steps + 1):
        if info_model == "comm_limited":
            if env.check_and_merge() > 0:
                rendezvous_steps += 1
        actions = []
        for i in range(num_agents):
            t_p = time.perf_counter()
            act, _, _, a = policies[i].select_action(env, i)
            if timing:
                policy_cpu += time.perf_counter() - t_p
                decisions += 1
            actions.append(act)
            if a is not None:
                alphas.append(float(a))
        env.step(actions)
        cov = coverage_percent(env)
        coverage_history.append(cov)
        if cov >= 100.0:
            break

    fusion_events = env.fusion_events_count
    wall = time.time() - t0

    s90 = steps_to_threshold(coverage_history, 90)
    s95 = steps_to_threshold(coverage_history, 95)
    s99 = steps_to_threshold(coverage_history, 99)
    censored = s90 is None

    alpha_mean = float(np.mean(alphas)) if alphas else None
    alpha_sat_frac = None
    if alphas and method_name == "Chao-U":
        if decision == "threshold":
            alpha_max = 1.0
        else:
            alpha_max = 1.0 / (1.0 + K)
        thr = 0.9 * alpha_max
        alpha_sat_frac = float(np.mean(np.array(alphas) >= thr))

    result = {
        "method": method_name,
        "info_model": info_model,
        "run": run_index,
        "env_seed": env_seed,
        "steps_90": s90,
        "steps_95": s95,
        "steps_99": s99,
        "censored": censored,
        "success_90": 100.0 if not censored else 0.0,
        "overlap": overlap_ratio(env),
        "final_U": unseen_estimator(env),
        "final_coverage": coverage_history[-1],
        "alpha_mean": alpha_mean,
        "alpha_sat_frac": alpha_sat_frac,
        "chao_version": (chao_variant if method_name == "Chao-U" else ""),
        "decision": decision,
        "fov_radius": float(fov_radius),
        "obstacle_ratio": float(obstacle_ratio),
        "num_agents": num_agents,
        "comm_range": comm_range if comm_range is not None else "",
        "p_miss": p_miss,
        "sigma_loc": sigma_loc,
        "map_sha256": map_sha256,
        "fusion_events": fusion_events,
        "rendezvous_steps": rendezvous_steps,
        "wall_time_s": wall,
        "policy_cpu_s": policy_cpu if timing else None,
        "ms_per_decision": (1000.0 * policy_cpu / decisions
                            if timing and decisions else None),
    }
    return result


def _attach_final_maps(result):
    """Attach fleet belief/true visited maps after a localization episode."""
    from experiments import localization as _localization

    maps = getattr(_localization, "_LAST_FINAL_MAPS", None)
    true_visited = getattr(_localization, "_LAST_TRUE_VISITED", None)
    if not maps or true_visited is None:
        raise RuntimeError(
            "localization did not expose final maps; "
            "run_localization_episode(return_maps=True) is required"
        )
    belief_visited = np.logical_or.reduce(
        [np.asarray(values[2]) > 0 for values in maps.values()]
    )
    result["final_maps"] = {
        "belief_visited": np.asarray(belief_visited, dtype=bool),
        "true_visited": np.asarray(true_visited, dtype=bool),
    }
    return result


def validate_noise_parameters(p_miss, sigma_loc):
    """Reject invalid sensing/localisation noise values at every runner entry."""
    if not math.isfinite(float(p_miss)) or not 0.0 <= float(p_miss) <= 1.0:
        raise ValueError("p_miss must be finite and in [0, 1]")
    if not math.isfinite(float(sigma_loc)) or float(sigma_loc) < 0.0:
        raise ValueError("sigma_loc must be finite and non-negative")


def _row_for_csv(res):
    def _num(v, fmt="int"):
        if v is None:
            return ""
        if fmt == "int":
            return int(v) if v == v else ""
        return round(float(v), 6)

    row = {
        "method": res["method"],
        "info_model": res["info_model"],
        "run": res["run"],
        "env_seed": res["env_seed"],
        "steps_90": _num(res["steps_90"]),
        "steps_95": _num(res["steps_95"]),
        "steps_99": _num(res["steps_99"]),
        "censored": 1 if res["censored"] else 0,
        "success_90": round(res["success_90"], 1),
        "overlap": _num(res["overlap"], "f"),
        "final_U": _num(res["final_U"], "f"),
        "final_coverage": _num(res["final_coverage"], "f"),
        "alpha_mean": _num(res["alpha_mean"], "f"),
        "alpha_sat_frac": _num(res["alpha_sat_frac"], "f"),
        "chao_version": res.get("chao_version", "") or "",
        "decision": res.get("decision", "") or "",
        "fov_radius": _num(res.get("fov_radius"), "f"),
        "obstacle_ratio": _num(res.get("obstacle_ratio"), "f"),
        "num_agents": res.get("num_agents", ""),
        "comm_range": str(res.get("comm_range", "") or ""),
        "p_miss": _num(res.get("p_miss", 0.0), "f"),
        "sigma_loc": _num(res.get("sigma_loc", 0.0), "f"),
        "map_sha256": res.get("map_sha256", ""),
        "fusion_events": int(res.get("fusion_events", 0) or 0),
        "rendezvous_steps": int(res.get("rendezvous_steps", 0) or 0),
        "wall_time_s": _num(res["wall_time_s"], "f"),
        "policy_cpu_s": _num(res.get("policy_cpu_s"), "f"),
        "ms_per_decision": _num(res.get("ms_per_decision"), "f"),
    }
    if res.get("loc_condition"):
        for field in LOCALIZATION_FIELDS:
            value = res.get(field)
            if field in ("loc_condition", "localization_variant",
                         "map_obstacle_rule", "filter",
                         "threshold_convention"):
                row[field] = value or ""
            elif field == "belief_done_censored":
                row[field] = int(bool(value)) if value is not None else ""
            elif field in ("steps_executed", "steps_belief_done",
                           "steps_all_confined", "confined_agents",
                           "update_opportunities"):
                row[field] = _num(value)
            else:
                row[field] = _num(value, "f")
    return row


def run_experiment_set(method_name, info_model, num_runs, out_dir, **kwargs):
    """
    Run NUM_RUNS paired episodes for one (method, info_model), writing each
    raw result incrementally to out_dir/raw_{info_model}_{method}.csv.
    Returns the list of results.
    """
    import re
    os.makedirs(out_dir, exist_ok=True)
    safe = re.sub(r"[^\w\-]", "_", method_name)
    csv_path = os.path.join(out_dir, f"raw_{info_model}__{safe}.csv")

    # Load already-completed runs for resume
    done = {}
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done[int(row["run"])] = row

    results = []
    for run in range(num_runs):
        if run in done:
            results.append(done[run])
            continue

        env_seed = env_seed_for_run(run)
        res = run_episode(method_name, info_model, run, env_seed, **kwargs)
        results.append(res)

        # Incremental write
        new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        fieldnames = RAW_CSV_FIELDS
        if not new_file:
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                fieldnames = next(csv.reader(f), RAW_CSV_FIELDS)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if new_file:
                writer.writeheader()
            row = _row_for_csv(res)
            writer.writerow({field: row.get(field) for field in fieldnames})

        print(f"    [{info_model} | {method_name}] run {run + 1}/{num_runs} "
              f"done in {res['wall_time_s']:.1f}s "
              f"(s90={res['steps_90']}, cov={res['final_coverage']:.1f}%)",
              flush=True)

    return results
