"""Aggregate tables of the main campaign (720 runs, Chao-U@bias_cap and Frontier).

Reads the per-run CSVs of the main campaign cells and writes, to
results/localization/campaign/aggregated/:

    main_B.csv, sensitivity_0p5.csv, sensitivity_3.csv, v1_ablation.csv,
    a_optimistic.csv          per-run rows of each block
    campaign_all_720.csv      all 720 rows
    threshold_steps.csv       median t90/t95/t99 and P(reach) per cell (main B)
    threshold_steps_fine.csv  P(reach theta), theta = 85..99
    threshold_deltas.csv      median time between consecutive thresholds
    main_B_milestones_per_run.csv
    anees_ci_summary.csv      ANEES, NEES tail and CI skip fraction

No simulation is run. Usage (from the repository root):

    python scripts/aggregate/campaign_tables.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "results" / "localization" / "campaign"
OUT = CAMPAIGN / "aggregated"
BLOCKS = ("main_B", "sensitivity_0p5", "sensitivity_3", "v1_ablation",
          "a_optimistic")
# Policies of the main campaign; the same folders also hold later cells.
MAIN_FILES = ("__Frontier.csv", "__Chao-U@bias_cap.csv")
T = 10000


def block_rows(block):
    files = sorted(p for p in (CAMPAIGN / block).glob("raw_comm*.csv")
                   if p.name.endswith(MAIN_FILES))
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def main_b(campaign_all):
    c = campaign_all
    ekf = (c.loc_condition.isin(["loc_ekf_dense", "loc_ekf_sparse", "loc_ekf_dead"])
           & (c.loc_error_epsilon == 0.01) & (c.map_obstacle_rule == "V2")
           & (c.localization_variant == "ci"))
    perfect = (c.loc_condition == "loc_perfect") & (c.map_obstacle_rule == "V2")
    m = c[ekf | perfect].copy()
    m["campaign_block"] = "main_B"
    m["condition"] = (m.loc_condition.str.replace("loc_ekf_", "", regex=False)
                      .str.replace("loc_", "", regex=False))
    m["run_index"] = m.run
    m["epsilon_pct"] = m.loc_error_epsilon * 100
    m["map_rule"] = m.map_obstacle_rule
    m["variant"] = m.localization_variant
    m["is_censored"] = m.censored.astype(str).str.lower()
    m["steps_90_analysis"] = m.steps_90.where(~m.censored, T)
    m["anees_agent_steps"] = m.steps_executed * m.num_agents
    m["source_file"] = "main_B/raw_" + m.method + ".csv"
    return m


def threshold_steps(m):
    out = []
    for cond in ["dense", "sparse", "dead"]:
        d = m[m.loc_condition == "loc_ekf_" + cond]
        for method in ["Frontier", "Chao-U"]:
            dd = d[d.method == method]
            n = len(dd)
            out.append({
                "condition": cond, "method": method, "n": n,
                "steps_90_med": dd.steps_90.median(),
                "steps_95_med": dd.steps_95.median(),
                "steps_99_med": dd.steps_99.median(),
                "p_reach_95": (dd.steps_95.notna() & (dd.steps_95 < dd.steps_executed)).sum() / n,
                "p_reach_99": (dd.steps_99.notna() & (dd.steps_99 < dd.steps_executed)).sum() / n,
                "steps_99_censored": dd.steps_99.isna().sum(),
                "final_cov_med": dd.final_coverage_true.median(),
                "final_cov_mean": dd.final_coverage_true.mean(),
                "final_cov_min": dd.final_coverage_true.min(),
            })
    return pd.DataFrame(out)


def threshold_fine(m):
    rows = []
    for cond in ["dense", "sparse", "dead", "perfect"]:
        for meth in ["Frontier", "Chao-U"]:
            sub = m[(m.condition == cond) & (m.method == meth)]
            for theta in range(85, 100):
                reach = sub.final_coverage_true >= float(theta)
                t_med = {90: sub.steps_90.median(), 95: sub.steps_95.median(),
                         99: sub.steps_99.median()}.get(theta, float("nan"))
                rows.append({"condition": cond, "method": meth, "theta": theta,
                             "p_reach": reach.mean(), "n_reach": int(reach.sum()),
                             "t_theta_median": t_med})
    return pd.DataFrame(rows)


def threshold_deltas(th):
    return pd.DataFrame([{
        "condition": r.condition, "method": r.method,
        "t_90": r.steps_90_med, "t_95": r.steps_95_med, "t_99": r.steps_99_med,
        "d_90": r.steps_95_med - r.steps_90_med,
        "d_95": r.steps_99_med - r.steps_95_med,
        "d_99": float(T) - r.steps_99_med,
    } for _, r in th.iterrows()])


def milestones(m):
    df = m.copy()
    reached = {k: df[f"steps_{k}"].notna() & (df[f"steps_{k}"] < df.steps_executed)
               for k in (90, 95, 99)}
    return pd.DataFrame({
        "run_id": df.run, "seed": df.env_seed, "condition": df.condition,
        "method": df.method, "t_90": df.steps_90, "t_95": df.steps_95,
        "t_99": df.steps_99, "reached_90": reached[90], "reached_95": reached[95],
        "reached_99": reached[99],
        "final_coverage_true": df.final_coverage_true,
        "final_coverage_belief": df.final_coverage_belief,
        "final_rmse_xy": df.rmse_xy_m_final,
        "final_trace_P_mean": df.trace_p_xy_final_m2,
        "rmse_at_t90": float("nan"), "rmse_at_t95": float("nan"),
        "rmse_at_tmax": df.rmse_xy_m_final,
        "n_mobile_at_tmax": df.num_agents - df.confined_agents,
        "n_confined_at_tmax": df.confined_agents,
        "all_confined_at_tmax": df.confined_agents >= df.num_agents - 0.5,
    })


def anees_summary(m):
    return (m.groupby(["condition", "method"])
            .agg(anees_mean=("anees_mean", "mean"),
                 anees_median=("anees_median", "median"),
                 nees_tail=("nees_gt_chi2_99_frac", "mean"),
                 ci_skip=("ci_skipped_frac", "mean")).reset_index())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {}
    for block in BLOCKS:
        frames[block] = block_rows(block)
        frames[block].to_csv(OUT / f"{block}.csv", index=False)
        print(block, frames[block].shape)
    campaign_all = pd.concat(frames.values(), ignore_index=True)
    campaign_all.to_csv(OUT / "campaign_all_720.csv", index=False)
    m = main_b(campaign_all)
    m.to_csv(OUT / "main_B.csv", index=False)
    th = threshold_steps(m)
    th.to_csv(OUT / "threshold_steps.csv", index=False)
    threshold_fine(m).to_csv(OUT / "threshold_steps_fine.csv", index=False)
    threshold_deltas(th).to_csv(OUT / "threshold_deltas.csv", index=False)
    milestones(m).to_csv(OUT / "main_B_milestones_per_run.csv", index=False)
    anees_summary(m).to_csv(OUT / "anees_ci_summary.csv", index=False)
    print("main_B", m.shape)


if __name__ == "__main__":
    main()
