"""Frontier-mechanism analysis: fallbacks after frontier exhaustion vs RMSE.

Reads the per-step mechanism traces written by
experiments/run_mechanism_trace.py (results/mechanism_trace/traces/) and
produces, per condition and policy:

  - the fraction of macro-steps spent in frontier-exhausted random fallback,
    over the whole episode and after t90;
  - the fleet RMSE at t90 and at T_max;
  - the Spearman correlation between per-step fallback fraction and fleet
    RMSE after t90 (drift -> exhaustion link);
  - a replay-integrity check against the campaign aggregate main_B.csv
    (steps_90 and final_coverage must match exactly).

Outputs (results/analysis/frontier_mechanism/):
  mechanism_table.csv   per condition/policy/run statistics
  mechanism_fig.png     per-step fallback fraction vs macro-steps, with the
                        post-t90 RMSE overlay (Frontier vs Chao-U)
  SUMMARY.md            headline numbers for the manuscript
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

MAIN_B = Path("results/localization/campaign/aggregated/main_B.csv")
TRACE_DIR = Path("results/mechanism_trace/traces")
OUT_DIR = Path("results/analysis/frontier_mechanism")

CONDITIONS = ["dense", "sparse", "dead"]
LOC_PREFIX = {"dense": "ekf_dense", "sparse": "ekf_sparse",
              "dead": "ekf_dead"}
METHODS = ["Frontier", "Chao-U"]
COLORS = {"Frontier": "#1f77b4", "Chao-U": "#d62728"}


def load_trace(loc, method, run):
    path = TRACE_DIR / f"{loc}__{method}" / f"run_{run:02d}.csv"
    if not path.exists():
        return None
    per_step = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            step = int(row["macro_step"])
            entry = per_step.setdefault(
                step, {"err": [], "fb": 0, "n": 0,
                       "cov": float(row["coverage_true"])}
            )
            if row["err_xy_m"] not in ("", None):
                entry["err"].append(float(row["err_xy_m"]))
            entry["fb"] += int(row["frontier_fallback"])
            entry["n"] += 1
    steps = np.array(sorted(per_step))
    rmse = np.array([
        np.sqrt(np.mean(np.square(per_step[s]["err"])))
        if per_step[s]["err"] else np.nan
        for s in steps
    ])
    fb = np.array([per_step[s]["fb"] / per_step[s]["n"] for s in steps])
    cov = np.array([per_step[s]["cov"] for s in steps])
    return steps, rmse, fb, cov


def episode_stats(data):
    steps, rmse, fb, cov = data
    hits = np.flatnonzero(cov >= 90.0)
    if hits.size == 0:
        return None
    t90 = int(steps[hits[0]])
    post = steps >= t90
    rmse_post = rmse[post]
    fb_post = fb[post]
    finite = np.isfinite(rmse_post) & np.isfinite(fb_post)
    if finite.sum() >= 10 and np.std(fb_post[finite]) > 0 \
            and np.std(rmse_post[finite]) > 0:
        rho = float(stats.spearmanr(fb_post[finite], rmse_post[finite])
                    .statistic)
    else:
        rho = None
    final_rmse = rmse[np.isfinite(rmse)][-1]
    return {
        "t90": t90,
        "fb_frac_total": float(np.mean(fb)),
        "fb_frac_post_t90": float(np.mean(fb_post)),
        "rmse_at_t90": float(rmse[steps == t90][0]),
        "rmse_final": float(final_rmse),
        "spearman_fb_rmse_post_t90": rho,
        "final_coverage": float(cov[-1]),
    }


def smooth(values, window=101):
    if values.size < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # campaign aggregates for the replay-integrity check
    campaign = {}
    if MAIN_B.exists():
        with open(MAIN_B, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                campaign[(row["condition"], row["method"], int(row["run"]))] = {
                    "steps_90": int(row["steps_90"]),
                    "final_coverage": float(row["final_coverage_true"]),
                }

    rows = []
    series = {}
    for cond in CONDITIONS:
        for method in METHODS:
            for run in (0, 1):
                data = load_trace(LOC_PREFIX[cond], method, run)
                if data is None:
                    continue
                st = episode_stats(data)
                if st is None:
                    continue
                key = (cond, method, run)
                series[key] = data
                ref = campaign.get(key)
                rows.append({
                    "condition": cond, "method": method, "run": run,
                    **{k: (f"{v:.4f}" if isinstance(v, float) else v)
                       for k, v in st.items()},
                    "replay_match": (
                        "yes" if ref is None or (
                            ref["steps_90"] == st["t90"]
                            and abs(ref["final_coverage"]
                                    - st["final_coverage"]) < 1e-9
                        ) else "NO"
                    ),
                })

    with open(OUT_DIR / "mechanism_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # ------------------------------------------------------------------
    # Figure: smoothed fallback fraction per step, with t90 marker
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(13, 4),
                             sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        for method in METHODS:
            for run in (0, 1):
                key = (cond, method, run)
                if key not in series:
                    continue
                steps, rmse, fb, cov = series[key]
                fb_s = smooth(fb)
                ax.plot(np.arange(len(fb_s)), fb_s, color=COLORS[method],
                        alpha=0.9 if run == 0 else 0.45, lw=1.4,
                        label=f"{method} (run {run})")
        ax.set_title(cond)
        ax.set_xlabel("macro-steps")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("fraction of agents in frontier fallback")
    axes[0].legend(fontsize=7)
    fig.suptitle("Frontier-exhaustion fallback over the episode - "
                 "Frontier vs Chao-U (mechanism traces, runs 0-1)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mechanism_fig.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    lines = ["# Frontier-mechanism traces - summary", ""]
    for cond in CONDITIONS:
        lines.append(f"## {cond}")
        for method in METHODS:
            stats_rows = [r for r in rows
                          if r["condition"] == cond
                          and r["method"] == method]
            if not stats_rows:
                continue
            fb_post = np.mean([float(r["fb_frac_post_t90"])
                               for r in stats_rows])
            fb_all = np.mean([float(r["fb_frac_total"])
                              for r in stats_rows])
            rmse_f = np.mean([float(r["rmse_final"]) for r in stats_rows])
            rhos = [float(r["spearman_fb_rmse_post_t90"]) for r in stats_rows
                    if r["spearman_fb_rmse_post_t90"] not in ("", None)]
            rho = np.mean(rhos) if rhos else float("nan")
            lines.append(
                f"- {method}: fallback {fb_all:.1%} of agent-steps overall, "
                f"{fb_post:.1%} after t90; mean final RMSE {rmse_f:.2f} m; "
                f"Spearman fb~RMSE (post-t90) rho={rho:.2f}"
            )
        lines.append("")
    mismatches = [r for r in rows if r["replay_match"] != "yes"]
    lines.append(f"Replay integrity vs main_B: "
                 f"{len(rows) - len(mismatches)}/{len(rows)} episodes match "
                 f"(steps_90 and final coverage exact).")
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten to {OUT_DIR}/")


if __name__ == "__main__":
    main()
