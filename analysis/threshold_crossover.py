"""Threshold-regime crossover analysis for the localization campaign.

Question: does the Frontier-vs-Chao-U ranking flip as the coverage
threshold rises, and where? Uses the main 720-run campaign aggregate
(results/localization/campaign/aggregated/main_B.csv, 30 paired runs per
condition) and never re-runs simulations.

Outputs (results/analysis/threshold_crossover/):
  - table_thresholds.csv  success counts / fractions / median time-to-theta
  - stats.csv             paired Wilcoxon (steps_95, Holm across the three
                          EKF conditions), exact McNemar at theta=99,
                          Cliff's delta on steps_95
  - km_curves.png         time-to-theta survival at 90/95/99 (censored at
                          T_max), Frontier vs Chao-U per condition
  - threshold_sweep.png   success rate vs theta in [85, 99.5], crossover
                          point marked per condition
  - SUMMARY.md            headline numbers for the manuscript

Because true coverage is monotone non-decreasing within a run, success at
threshold theta is exactly (final_coverage_true >= theta); crossing times
are exact at the logged thresholds 90/95/99 and censored at T_max.
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from config import MAX_STEPS

MAIN_B = Path("results/localization/campaign/aggregated/main_B.csv")
OUT_DIR = Path("results/analysis/threshold_crossover")

CONDITIONS = ["perfect", "dense", "sparse", "dead"]
EKF_CONDITIONS = ["dense", "sparse", "dead"]
METHODS = ["Frontier", "Chao-U"]
COLORS = {"Frontier": "#1f77b4", "Chao-U": "#d62728"}
LOGGED_THRESHOLDS = [90.0, 95.0, 99.0]
SWEEP_GRID = np.arange(85.0, 99.51, 0.5)
TABLE_THRESHOLDS = [85.0, 87.5, 90.0, 92.5, 95.0, 97.5, 99.0]


def load_runs():
    """runs[(condition, method)] = list of row dicts, ordered by run index."""
    runs = defaultdict(list)
    with open(MAIN_B, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            runs[(row["condition"], row["method"])].append(row)
    for key in runs:
        runs[key].sort(key=lambda r: int(r["run"]))
    return runs


def reached_final(row, theta):
    return float(row["final_coverage_true"]) >= theta - 1e-9


def time_to_theta(rows, theta):
    """Per-run time-to-theta. Returns (times, reached) with censored times
    set to T_MAX (coverage is monotone, so not-reached-by-T_MAX means
    never within the horizon)."""
    times, reached = [], []
    for row in rows:
        hit = reached_final(row, theta)
        reached.append(hit)
        if not hit:
            times.append(float(MAX_STEPS))
            continue
        col = row.get(f"steps_{int(theta)}")
        if theta in LOGGED_THRESHOLDS and col not in (None, "", "None"):
            t = float(col)
            # a logged time at T_MAX with final coverage below theta would
            # contradict `hit`; guard anyway
            times.append(min(t, float(MAX_STEPS)) if t > 0 else float(MAX_STEPS))
        else:
            # unlogged theta: success is exact from final coverage, but the
            # crossing time was never logged - NaN, never T_MAX
            times.append(float("nan"))
    return np.array(times), np.array(reached)


def survival_curve(times, t_grid):
    """S(t) = fraction of runs whose time-to-theta exceeds t. Censoring
    occurs only at T_MAX, so runs that never reached stay in the risk set
    for every t < T_MAX and S(T_MAX) = failure fraction."""
    return np.array([np.mean(times > t) for t in t_grid])


def cliffs_delta_two_sample(x, y):
    """Classical Cliff's delta: P(X > Y) - P(X < Y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    return (gt - lt) / (x.size * y.size)


def mcnemar_exact(b, c):
    """Exact McNemar test (binomial) on discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n, 0.5).pvalue)


def main():
    global MAIN_B
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(MAIN_B))
    args = parser.parse_args()
    MAIN_B = Path(args.input)
    runs = load_runs()
    for cond in CONDITIONS:
        for m in METHODS:
            n = len(runs.get((cond, m), []))
            if n != 30:
                sys.exit(f"expected 30 runs for {cond}/{m}, found {n}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Threshold table
    # ------------------------------------------------------------------
    with open(OUT_DIR / "table_thresholds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "theta", "n_success", "n",
                    "success_frac", "median_time_reached",
                    "median_time_all_censored_at_Tmax"])
        for cond in CONDITIONS:
            for m in METHODS:
                rows = runs[(cond, m)]
                for theta in TABLE_THRESHOLDS:
                    times, reached = time_to_theta(rows, theta)
                    t_hit = times[reached & ~np.isnan(times)]
                    med_hit = (f"{np.median(t_hit):.1f}"
                               if t_hit.size else "")
                    t_all = times[~np.isnan(times)]
                    med_all = (f"{np.median(t_all):.1f}"
                               if t_all.size else "")
                    w.writerow([cond, m, theta, int(reached.sum()), len(rows),
                                f"{reached.mean():.4f}", med_hit, med_all])

    # ------------------------------------------------------------------
    # 2) Stats: paired Wilcoxon on steps_95 (Holm over EKF conditions),
    #    exact McNemar on success at 99, Cliff's delta on steps_95.
    # ------------------------------------------------------------------
    stat_rows = []
    p95 = {}
    for cond in EKF_CONDITIONS:
        fr = runs[(cond, "Frontier")]
        ch = runs[(cond, "Chao-U")]
        t95_f, _ = time_to_theta(fr, 95.0)
        t95_c, _ = time_to_theta(ch, 95.0)
        # paired by run index (same env seeds)
        keep = (t95_f < MAX_STEPS) & (t95_c < MAX_STEPS)
        if keep.sum() >= 10:
            wil = stats.wilcoxon(t95_c[keep], t95_f[keep])
            p95[cond] = wil.pvalue
            med_pair = (float(np.median(t95_c[keep])),
                        float(np.median(t95_f[keep])), int(keep.sum()))
        else:
            p95[cond] = float("nan")
            med_pair = (float("nan"), float("nan"), int(keep.sum()))
        delta95 = cliffs_delta_two_sample(t95_c, t95_f)

        _, r99_f = time_to_theta(fr, 99.0)
        _, r99_c = time_to_theta(ch, 99.0)
        b = int(np.sum(~r99_f & r99_c))   # Chao reached, Frontier not
        c = int(np.sum(r99_f & ~r99_c))   # Frontier reached, Chao not
        p_mcn = mcnemar_exact(b, c)
        stat_rows.append({
            "condition": cond, "metric": "steps_95_paired_wilcoxon",
            "detail": (f"medians Chao {med_pair[0]:.0f} vs Frontier "
                       f"{med_pair[1]:.0f} on {med_pair[2]} uncensored pairs"),
            "p": p95[cond], "cliffs_delta": f"{delta95:.3f}",
        })
        stat_rows.append({
            "condition": cond, "metric": "success_99_mcnemar_exact",
            "detail": (f"Chao {int(r99_c.sum())}/30 vs Frontier "
                       f"{int(r99_f.sum())}/30 (b={b}, c={c})"),
            "p": p_mcn, "cliffs_delta": "",
        })

    # Holm over the three steps_95 Wilcoxon tests
    conds = sorted(p95)
    ps = np.array([p95[c] for c in conds], float)
    order = np.argsort(ps)
    m_tests = len(ps)
    holm = {}
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m_tests - rank) * ps[idx])
        holm[conds[idx]] = min(running, 1.0)
    for row in stat_rows:
        if row["metric"] == "steps_95_paired_wilcoxon":
            row["p_holm"] = f"{holm[row['condition']]:.3g}"
        else:
            row["p_holm"] = ""

    with open(OUT_DIR / "stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "metric", "detail",
                                          "p", "p_holm", "cliffs_delta"])
        w.writeheader()
        w.writerows(stat_rows)

    # ------------------------------------------------------------------
    # 3) KM-style survival figure at 90/95/99
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, cond in zip(axes.flat, CONDITIONS):
        for m in METHODS:
            rows = runs[(cond, m)]
            for theta, ls in zip(LOGGED_THRESHOLDS, ["-", "--", ":"]):
                times, _ = time_to_theta(rows, theta)
                t_grid = np.unique(np.concatenate([
                    np.linspace(0, MAX_STEPS, 400), [MAX_STEPS - 1]]))
                ax.plot(t_grid, survival_curve(times, t_grid), ls,
                        color=COLORS[m],
                        label=f"{m} theta={theta:.0f}%" if cond == CONDITIONS[0] else None)
        ax.set_title(cond)
        ax.set_ylim(-0.03, 1.03)
        ax.axvline(MAX_STEPS, color="gray", lw=0.8, alpha=0.5)
    for ax in axes[1]:
        ax.set_xlabel("macro-steps")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(not yet at threshold)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Time-to-threshold survival - Frontier vs Chao-U "
                 "(censored at $T_{max}$=10000)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "km_curves.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4) Success-vs-threshold sweep with crossover point
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(EKF_CONDITIONS),
                             figsize=(13, 4), sharey=True)
    crossovers = {}
    for ax, cond in zip(axes, EKF_CONDITIONS):
        succ = {}
        for m in METHODS:
            cov = np.array([float(r["final_coverage_true"])
                            for r in runs[(cond, m)]])
            succ[m] = np.array([np.mean(cov >= th - 1e-9)
                                for th in SWEEP_GRID])
            ax.plot(SWEEP_GRID, succ[m], "-o", ms=3,
                    color=COLORS[m], label=m)
        diff = succ["Chao-U"] - succ["Frontier"]
        idx = np.argmax(diff > 0) if np.any(diff > 0) else None
        if idx is not None:
            # first theta where Chao strictly leads
            th_star = SWEEP_GRID[idx]
            crossovers[cond] = (float(th_star),
                                float(succ["Frontier"][idx - 1]) if idx > 0 else None)
            ax.axvline(th_star, color="k", ls="--", lw=0.8)
            ax.annotate(f"theta*~{th_star:.1f}%", (th_star, 0.5),
                        rotation=90, fontsize=8, ha="right")
        ax.set_title(cond)
        ax.set_xlabel("coverage threshold theta (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success fraction at $T_{max}$")
    axes[0].legend()
    fig.suptitle("Success rate vs threshold - the Frontier/Chao-U crossover "
                 "(30 paired runs per condition)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_sweep.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5) Summary
    # ------------------------------------------------------------------
    lines = ["# Threshold-regime crossover - summary", ""]
    for cond in EKF_CONDITIONS:
        fr, ch = runs[(cond, "Frontier")], runs[(cond, "Chao-U")]
        _, r99f = time_to_theta(fr, 99.0)
        _, r99c = time_to_theta(ch, 99.0)
        t95f, _ = time_to_theta(fr, 95.0)
        t95c, _ = time_to_theta(ch, 95.0)
        cov_f = np.median([float(r["final_coverage_true"]) for r in fr])
        cov_c = np.median([float(r["final_coverage_true"]) for r in ch])
        th_star = crossovers.get(cond, (float("nan"),))[0]
        lines += [
            f"## {cond}",
            f"- t95 median: Chao-U {np.median(t95c):.0f} vs "
            f"Frontier {np.median(t95f):.0f} steps",
            f"- success at 99%: Chao-U {int(r99c.sum())}/30 vs "
            f"Frontier {int(r99f.sum())}/30",
            f"- final coverage median: Chao-U {cov_c:.2f}% vs "
            f"Frontier {cov_f:.2f}%",
            f"- success-rate crossover: theta* ~ {th_star:.1f}%",
            "",
        ]
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"written to {OUT_DIR}/")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
