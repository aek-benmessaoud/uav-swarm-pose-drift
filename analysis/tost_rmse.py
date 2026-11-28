"""Paired TOST on the fleet RMSE at Frontier's t90 (Chao-U minus Frontier).

Equivalence margin +/-0.5 m, alpha = 0.05, paired t-test version, seeds 0-29
of the main campaign. Reads results/localization/campaign/aggregated/
rmse_at_t90_t95_per_run.csv and writes tost_rmse_at_t90_seeds0_29.csv next
to it.

Usage:
    python analysis/tost_rmse.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "localization" / "campaign" / "aggregated"
MARGIN = 0.5


def main():
    R = pd.read_csv(AGG / "rmse_at_t90_t95_per_run.csv")
    rows = []
    for cond in ["dense", "sparse", "dead"]:
        F = R[(R.condition == cond) & (R.method == "Frontier")][["run_id", "rmse_at_t90"]]
        C = R[(R.condition == cond) & (R.method == "Chao-U")][["run_id", "rmse_at_t90"]]
        m = pd.merge(F.rename(columns={"rmse_at_t90": "F"}),
                     C.rename(columns={"rmse_at_t90": "C"}), on="run_id")
        diff = (m.C - m.F).values
        n = len(diff)
        md = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(n))
        p1 = 1 - t.cdf((md + MARGIN) / se, df=n - 1)
        p2 = t.cdf((md - MARGIN) / se, df=n - 1)
        tost_p = max(p1, p2)
        tcrit = t.ppf(0.95, df=n - 1)
        lo, hi = md - tcrit * se, md + tcrit * se
        decision = ("equivalent" if tost_p < 0.05 else
                    ("non-equivalent" if (lo > MARGIN or hi < -MARGIN) else "inconclusive"))
        rows.append({"subset": "seeds0_29", "condition": cond, "n_pairs": n,
                     "margin": MARGIN, "t_lower_p": p1, "t_upper_p": p2,
                     "tost_p": tost_p, "decision": decision, "mean_diff": md,
                     "ci_90_low": lo, "ci_90_high": hi})
    out = pd.DataFrame(rows)
    out.to_csv(AGG / "tost_rmse_at_t90_seeds0_29.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
