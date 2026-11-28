"""Figure 9: stopping signals and true coverage at the stopping time.

Left: fleet-median s_Chao and s_pend against the true uncovered fraction
(Chao-U, dense EKF, median of 30 runs). Right: true coverage when each rule
fires, all 360 runs of the main environment.

Inputs: results/followup/signal_sampling and signal_extension (signals),
results/followup/signal_extension/per_run.csv.

Usage:
    python scripts/figures/fig_stopping.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FU = ROOT / "results" / "followup"
OUT = ROOT / "figures"


def main():
    S = pd.concat([pd.read_json(FU / b / "signals.jsonl.gz", lines=True)
                   for b in ("signal_sampling", "signal_extension")])
    S = S[S.policy != "Least-Visited Greedy"]
    S["truth"] = S.true_uncovered / 9500.0
    S["s_pend"] = S.u_pending / S.n_known.clip(lower=1)
    S["s_chao"] = (S.u_chao_raw / S.n_known.clip(lower=1)).clip(upper=1)
    F = S.groupby(["policy", "cond", "seed", "macro_step"]).agg(
        truth=("truth", "first"), s_pend=("s_pend", "median"),
        s_chao=("s_chao", "median")).reset_index()
    O = pd.read_csv(FU / "signal_extension" / "per_run.csv")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                               gridspec_kw={"width_ratios": [1.15, 1]})
    g = F[(F.policy == "Chao-U@bias") & (F.cond == "dense")].groupby(
        "macro_step")[["truth", "s_pend", "s_chao"]].median()
    for k, c, label, ls in [("truth", "#333333", "true uncovered fraction", "-"),
                            ("s_chao", "#257de0", "$s_{\\mathrm{Chao}}$", "-"),
                            ("s_pend", "#f47230", "$s_{\\mathrm{pend}}$", "--")]:
        a.plot(g.index, g[k].clip(lower=1e-4), color=c, ls=ls, lw=2, label=label)
    a.axhline(0.01, color="#9c9c9c", lw=0.8, ls=":")
    a.text(9900, 0.0115, "1 % rule", ha="right", va="bottom", fontsize=7.5,
           color="#555")
    a.set_yscale("log")
    a.set_ylim(1e-4, 1.2)
    a.set_xlabel("Macro-step")
    a.set_ylabel("Fraction (fleet median)")
    a.set_title("Chao-U, dense EKF (median of 30 runs)", fontsize=8.5)
    a.legend(frameon=False, fontsize=7.5, loc="lower left")
    a.grid(color="#e6e6e6", lw=0.6)
    rules = [("chao_1pct", "$s_{\\mathrm{Chao}}\\leq1\\%$", "#257de0"),
             ("pend_1pct", "$s_{\\mathrm{pend}}\\leq1\\%$", "#f47230"),
             ("stagn_500", "stagnation", "#00b894")]
    rng = np.random.default_rng(0)
    for i, (k, label, c) in enumerate(rules):
        v = O.loc[O[k + "_stopped"], k + "_cov"].values
        b.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=6, color=c,
                  alpha=0.45, lw=0)
        b.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="#222", lw=1.6)
        early = (O[k + "_stopped"] & (O[k + "_cov"] < 95)).mean() * 100
        b.text(i, 83.6, f"{early:.0f}% early", ha="center", fontsize=7.5,
               color="#333")
    b.axhline(95, color="#9c9c9c", lw=0.8, ls=":")
    b.set_xticks(range(3))
    b.set_xticklabels([r[1] for r in rules], fontsize=8)
    b.set_ylabel("True coverage at stop (%)")
    b.set_ylim(83, 100.5)
    b.set_title("All 360 runs, main environment", fontsize=8.5)
    b.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / "fig9_stopping.pdf")
    fig.savefig(OUT / "png" / "fig9_stopping.png", dpi=160)
    print("wrote figures/fig9_stopping.pdf")


if __name__ == "__main__":
    main()
