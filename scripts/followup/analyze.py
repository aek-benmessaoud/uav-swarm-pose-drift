"""Tables of the follow-up batches (exploratory analyses).

Run from the repository root after the batches exist in results/followup/:

    python scripts/followup/analyze.py --all
    python scripts/followup/analyze.py fix_calibrated stopping

Each analysis reads results/followup/<batch>/runs.jsonl (and signals where
relevant), plus campaign CSVs when it compares with the main campaign, and
writes its tables next to the inputs. Paired comparisons use the two-sided
Wilcoxon signed-rank test on matched seeds and the exact McNemar test
(binomial) on reaching 99 % true coverage.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
FU = ROOT / "results" / "followup"
CAMPAIGN = ROOT / "results" / "localization" / "campaign"
T = 10000          # episode length (macro-steps)
TRAV = 9500.0      # traversable cells of the main environment
pd.set_option("display.width", 250)


def runs(batch):
    return pd.read_json(FU / batch / "runs.jsonl", lines=True)


def signals(*batches):
    return pd.concat([pd.read_json(FU / b / "signals.jsonl.gz", lines=True)
                      for b in batches])


def mcnemar(a, b):
    """Exact McNemar on two boolean Series aligned by seed."""
    bb = int((a & ~b).sum())
    cc = int((~a & b).sum())
    return bb, cc, (binomtest(bb, bb + cc).pvalue if bb + cc else 1.0)


def main_b_rerun():
    return pd.read_csv(FU / "reproduction" / "main_b_rerun.csv")


# --------------------------------------------------------------------------
def reproduction():
    """Re-run of the main cells with the final code: agreement with the
    Jaccard-batch CSVs and post-t90 mobility."""
    d = runs("reproduction")
    m = d[d.method.isin(["Chao-U", "Frontier"])].copy()
    m["pol"] = m.method
    rows = []
    for f in glob.glob(str(ROOT / "results/diagnostics/jaccard/raw/*.csv")):
        ref = pd.read_csv(f)
        cond = f.split("@ekf_")[1].split("@")[0]
        pol = "Chao-U" if "Chao-U" in f else "Frontier"
        for _, r in ref.iterrows():
            rows.append(dict(pol=pol, cond=cond, seed=int(r.run),
                             L_s90=r.steps_90, L_cov=r.final_coverage_true,
                             L_rmse=r.rmse_xy_m_final, L_anees=r.anees_mean,
                             L_conf=r.confined_agents))
    ref = pd.DataFrame(rows)
    j = m.merge(ref, on=["pol", "cond", "seed"])
    cens = j.L_s90 >= T
    rep = dict(
        n_pairs=len(j),
        s90_diff_counts=(j.steps_90 - j.L_s90)[~cens].value_counts().to_dict(),
        cov_max_abs=float((j.final_coverage_true - j.L_cov).abs().max()),
        rmse_max_abs=float((j.rmse_xy_m_final - j.L_rmse).abs().max()),
        anees_max_abs=float((j.anees_mean - j.L_anees).abs().max()),
    )
    print(json.dumps(rep, indent=1, default=str))
    g = m.groupby(["cond", "pol"]).agg(
        n=("seed", "size"),
        moving_last100=("moving_n_last100", "mean"),
        moving_final=("moving_n_final", "mean"),
        moving_post_t90=("moving_frac_post_t90", "mean"),
        moving_all=("moving_agent_step_frac", "mean"),
        notconfined_final=("confined_agents", lambda x: (6 - x).mean()),
        fallback=("fallback_frac", "mean"),
    ).round(3)
    print(g.to_string())
    for c in ["dense", "sparse", "dead"]:
        a = m[(m.cond == c) & (m.pol == "Chao-U")].set_index("seed").moving_frac_post_t90
        b = m[(m.cond == c) & (m.pol == "Frontier")].set_index("seed").moving_frac_post_t90
        k = a.index.intersection(b.index)
        print(c, "post-t90 moving frac Chao-U %.3f vs Frontier %.3f  p=%.2e"
              % (a[k].median(), b[k].median(), wilcoxon(a[k], b[k]).pvalue))
    out = FU / "reproduction"
    g.to_csv(out / "mobility_summary.csv")
    m.to_csv(out / "main_b_rerun.csv", index=False)
    with (out / "repro_check.json").open("w") as stream:
        json.dump(rep, stream, indent=1, default=str)


def ledger_repair():
    d = runs("ledger_repair")
    cols = ["method", "cond", "seed", "final_coverage_true",
            "final_coverage_belief", "moving_n_last100", "fallback_frac",
            "steps_90"]
    d[cols].sort_values(["cond", "seed"]).to_csv(
        FU / "ledger_repair" / "runs.csv", index=False)
    print(d.groupby("cond")[["final_coverage_true", "steps_90"]].median())


def _campaign_bias_30_59():
    rows = []
    for f in glob.glob(str(CAMPAIGN / "p30_*" / "raw*ekf*.csv")):
        if "bias_cap" in f:
            continue
        d = pd.read_csv(f)
        d["seed"] = d.run
        d["cond"] = f.split("@ekf_")[1].split("@")[0]
        d["policy"] = "Chao-U@bias" if "Chao-U" in f else "Frontier"
        rows.append(d)
    return rows


def family_extension():
    """Revisit family (pending-only, greedy) on seeds 0-59 vs Chao-U, Frontier."""
    cols = ["policy", "cond", "seed", "steps_90", "steps_95", "steps_99",
            "final_coverage_true", "rmse_xy_m_final"]
    fam = pd.concat([runs("signal_sampling"), runs("family_extension")])
    fam = fam[fam.policy.isin(["Least-Visited Greedy", "Chao-U@pending"])][cols]
    rerun = main_b_rerun()
    rerun["policy"] = rerun.method.map({"Chao-U": "Chao-U@bias", "Frontier": "Frontier"})
    parts = [rerun[cols]] + [d[cols] for d in _campaign_bias_30_59()]
    A = pd.concat(parts + [fam])
    A["reach99"] = A.final_coverage_true >= 99
    for c in ["steps_90", "steps_95", "steps_99"]:
        A.loc[A[c] >= T, c] = T
    print(A.groupby(["cond", "policy"]).size().unstack())
    S = A.groupby(["cond", "policy"]).agg(
        t90=("steps_90", "median"), t95=("steps_95", "median"),
        t99=("steps_99", "median"), reach99=("reach99", "sum"),
        cov=("final_coverage_true", "median"),
        rmse=("rmse_xy_m_final", "median")).round(2)
    print(S.to_string())
    out = []
    for c in ["dense", "sparse", "dead"]:
        a = A[(A.cond == c) & (A.policy == "Chao-U@bias")].set_index("seed")
        for x in ["Chao-U@pending", "Least-Visited Greedy", "Frontier"]:
            b = A[(A.cond == c) & (A.policy == x)].set_index("seed")
            k = a.index.intersection(b.index)
            d90 = a.loc[k, "steps_90"] - b.loc[k, "steps_90"]
            p90 = wilcoxon(a.loc[k, "steps_90"], b.loc[k, "steps_90"]).pvalue
            bb, cc, pm = mcnemar(a.loc[k, "reach99"], b.loc[k, "reach99"])
            out.append(dict(cond=c, vs=x, n=len(k), dt90_median=d90.median(),
                            p_t90=p90, mcnemar_b=bb, mcnemar_c=cc, p_reach99=pm))
    O = pd.DataFrame(out)
    print(O.round(4).to_string())
    d = FU / "family_extension"
    S.to_csv(d / "summary.csv")
    O.to_csv(d / "tests.csv", index=False)
    A.to_csv(d / "all.csv", index=False)


def _signal_frame(S, by, truth):
    S = S.copy()
    S["truth"] = truth(S)
    S["s_pend"] = S.u_pending / S.n_known.clip(lower=1)
    S["s_chao"] = (S.u_chao_raw / S.n_known.clip(lower=1)).clip(upper=1)
    return S


def signal_sampling():
    """Decision cost per policy and quality of the stopping signals."""
    R = runs("signal_sampling")
    R["reach99"] = R.final_coverage_true >= 99
    a2 = R.groupby(["cond", "policy"]).agg(
        n=("seed", "size"), us_per_dec=("decision_time_us", "median"),
        astar_per_dec=("astar_per_decision", "median"),
        t90=("steps_90", "median"), cov=("final_coverage_true", "median"),
        reach99=("reach99", "sum"), rmse=("rmse_xy_m_final", "median")).round(3)
    print(a2.to_string())
    S = _signal_frame(signals("signal_sampling"), None,
                      lambda s: s.true_uncovered / TRAV)
    F = S.groupby(["policy", "cond", "seed", "macro_step"]).agg(
        truth=("truth", "first"), cov=("coverage_true", "first"),
        s_pend=("s_pend", "median"), s_chao=("s_chao", "median")).reset_index()
    out = []
    for (p, c, s), g in F.groupby(["policy", "cond", "seed"]):
        g = g.sort_values("macro_step")
        rec = dict(policy=p, cond=c, seed=s)
        for sig in ["s_pend", "s_chao"]:
            rec[f"rho_{sig}"] = spearmanr(g[sig], g.truth).statistic
            tail = g[g["cov"] >= 90]
            rec[f"blind_{sig}"] = (float(((tail[sig] <= 0) & (tail.truth >= 0.01)).mean())
                                   if len(tail) else np.nan)
            for tau in (0.005, 0.01, 0.02):
                hit = g[g[sig] <= tau]
                rec[f"stopcov_{sig}_{tau}"] = float(hit["cov"].iloc[0]) if len(hit) else np.nan
                rec[f"stopstep_{sig}_{tau}"] = float(hit.macro_step.iloc[0]) if len(hit) else np.nan
        out.append(rec)
    O = pd.DataFrame(out)
    cols = [c for c in O.columns if c.startswith(("rho_", "blind_", "stopcov_"))]
    print(O.groupby(["cond", "policy"])[cols].median().round(3).T.to_string())
    d = FU / "signal_sampling"
    a2.to_csv(d / "cost_summary.csv")
    O.to_csv(d / "signal_per_run.csv", index=False)


def _merged_signals():
    S = signals("signal_sampling", "signal_extension")
    return S[S.policy != "Least-Visited Greedy"]


def signal_extension():
    """Stopping rules on the logged signals, 360 runs of the main environment."""
    S = _signal_frame(_merged_signals(), None, lambda s: s.true_uncovered / TRAV)
    F = S.groupby(["policy", "cond", "seed", "macro_step"]).agg(
        truth=("truth", "first"), cov=("coverage_true", "first"),
        s_pend=("s_pend", "median"), s_chao=("s_chao", "median"),
        n_known=("n_known", "median")).reset_index()
    W = 500  # stagnation window (macro-steps)
    rows = []
    for (p, c, s), g in F.groupby(["policy", "cond", "seed"]):
        g = g.sort_values("macro_step").reset_index(drop=True)
        g["grow"] = g.n_known - g.n_known.shift(W // 50)
        rec = dict(policy=p, cond=c, seed=s, final_cov=g["cov"].iloc[-1])
        for sig in ["s_pend", "s_chao"]:
            rec["rho_" + sig] = spearmanr(g[sig], g.truth).statistic
            tail = g[g["cov"] >= 90]
            rec["blind_" + sig] = (float(((tail[sig] <= 0) & (tail.truth >= 0.01)).mean())
                                   if len(tail) else np.nan)
        rules = {"chao_1pct": g.s_chao <= 0.01, "pend_1pct": g.s_pend <= 0.01,
                 "stagn_500": (g.grow <= 0.001 * g.n_known) & g.grow.notna()}
        for name, hit in rules.items():
            idx = np.flatnonzero(hit.values)
            if len(idx):
                rec[name + "_cov"] = float(g["cov"].iloc[idx[0]])
                rec[name + "_step"] = float(g.macro_step.iloc[idx[0]])
            else:
                rec[name + "_cov"] = float(g["cov"].iloc[-1])
                rec[name + "_step"] = float(T)
            rec[name + "_stopped"] = bool(len(idx))
        rows.append(rec)
    O = pd.DataFrame(rows)
    summ = []
    for (c, p), g in O.groupby(["cond", "policy"]):
        r = dict(cond=c, policy=p, n=len(g), rho_chao=g.rho_s_chao.median(),
                 rho_pend=g.rho_s_pend.median(), blind_chao=g.blind_s_chao.median(),
                 blind_pend=g.blind_s_pend.median())
        for name in ["chao_1pct", "pend_1pct", "stagn_500"]:
            st = g[g[name + "_stopped"]]
            r[name + "_stoprate"] = len(st) / len(g)
            r[name + "_cov"] = st[name + "_cov"].median() if len(st) else np.nan
            r[name + "_premature"] = float((st[name + "_cov"] < 95).sum()) / len(g)
            r[name + "_saved"] = float((T - st[name + "_step"]).median()) if len(st) else 0.0
        summ.append(r)
    Sm = pd.DataFrame(summ)
    print(Sm.round(3).T.to_string())
    d = FU / "signal_extension"
    O.to_csv(d / "per_run.csv", index=False)
    Sm.to_csv(d / "summary.csv", index=False)


def _fix_table(batch):
    M = runs(batch)
    M["pol"] = M.policy.map({"Chao-U@bias": "Chao-U", "Frontier": "Frontier"})
    M["mm"] = True
    B = main_b_rerun()
    B["pol"] = B.method
    B["mm"] = False
    k = ["pol", "mm", "cond", "seed", "final_coverage_true", "steps_90",
         "steps_99", "rmse_xy_m", "rmse_xy_m_final", "anees_mean"]
    A = pd.concat([M[k + ["mm_accepts", "mm_improved", "mm_mean_gain_m"]], B[k]])
    A["reach99"] = A.final_coverage_true >= 99
    for c in ["steps_90", "steps_99"]:
        A.loc[A[c] >= T, c] = T
    S = A.groupby(["cond", "pol", "mm"]).agg(
        cov=("final_coverage_true", "median"), reach99=("reach99", "sum"),
        t90=("steps_90", "median"), rmse=("rmse_xy_m", "median"),
        rmse_final=("rmse_xy_m_final", "median"), anees=("anees_mean", "median"),
        accepts=("mm_accepts", "median"), gain=("mm_mean_gain_m", "median")).round(3)
    print(S.to_string())
    out = []
    for c in ["dense", "sparse", "dead"]:
        for p in ["Chao-U", "Frontier"]:
            a = A[(A.cond == c) & (A.pol == p) & A.mm].set_index("seed")
            b = A[(A.cond == c) & (A.pol == p) & ~A.mm].set_index("seed")
            i = a.index.intersection(b.index)
            for met in ["rmse_xy_m_final", "rmse_xy_m", "final_coverage_true", "steps_90"]:
                out.append(dict(cond=c, pol=p, metric=met, n=len(i),
                                median_diff=float((a.loc[i, met] - b.loc[i, met]).median()),
                                p=wilcoxon(a.loc[i, met], b.loc[i, met]).pvalue))
        a = A[(A.cond == c) & (A.pol == "Chao-U") & A.mm].set_index("seed")
        b = A[(A.cond == c) & (A.pol == "Frontier") & A.mm].set_index("seed")
        i = a.index.intersection(b.index)
        for met in ["rmse_xy_m_final", "final_coverage_true"]:
            out.append(dict(cond=c, pol="ChaoMM-FrontierMM", metric=met, n=len(i),
                            median_diff=float((a.loc[i, met] - b.loc[i, met]).median()),
                            p=wilcoxon(a.loc[i, met], b.loc[i, met]).pvalue))
    O = pd.DataFrame(out)
    print(O.round(4).to_string())
    d = FU / batch
    S.to_csv(d / "summary.csv")
    O.to_csv(d / "tests.csv", index=False)
    A.to_csv(d / "all.csv", index=False)


def fix_uncalibrated():
    _fix_table("fix_uncalibrated")


def fix_calibrated():
    _fix_table("fix_calibrated")


def frontier_baselines():
    """Chao-U vs Frontier-Revisit and Frontier-Utility, seeds 0-29."""
    C = runs("frontier_baselines")
    B = main_b_rerun()
    B["policy"] = B.method.map({"Chao-U": "Chao-U@bias", "Frontier": "Frontier"})
    F = pd.read_csv(FU / "family_extension" / "all.csv")
    F = F[F.policy.isin(["Chao-U@pending", "Least-Visited Greedy"]) & (F.seed < 30)]
    k = ["policy", "cond", "seed", "final_coverage_true", "steps_90", "steps_95",
         "steps_99", "rmse_xy_m_final"]
    A = pd.concat([C[k], B[k], F[k]])
    A["reach99"] = A.final_coverage_true >= 99
    for c in ["steps_90", "steps_95", "steps_99"]:
        A.loc[A[c] >= T, c] = T
    print(A.groupby(["cond", "policy"]).agg(
        n=("seed", "size"), t90=("steps_90", "median"), t95=("steps_95", "median"),
        t99=("steps_99", "median"), reach99=("reach99", "sum"),
        cov=("final_coverage_true", "median"),
        rmse=("rmse_xy_m_final", "median")).round(2).to_string())
    out = []
    for c in ["dense", "sparse", "dead"]:
        a = A[(A.cond == c) & (A.policy == "Chao-U@bias")].set_index("seed")
        for x in ["Frontier-Revisit", "Frontier-Utility"]:
            b = A[(A.cond == c) & (A.policy == x)].set_index("seed")
            i = a.index.intersection(b.index)
            r = dict(cond=c, vs=x, n=len(i))
            for m in ["steps_90", "steps_95", "steps_99", "final_coverage_true",
                      "rmse_xy_m_final"]:
                r["d_" + m] = float((a.loc[i, m] - b.loc[i, m]).median())
                r["p_" + m] = wilcoxon(a.loc[i, m], b.loc[i, m]).pvalue
            bb, cc, pm = mcnemar(a.loc[i, "reach99"], b.loc[i, "reach99"])
            r.update(mcn_b=bb, mcn_c=cc, p_reach99=pm)
            out.append(r)
    O = pd.DataFrame(out)
    print(O.round(4).T.to_string())
    d = FU / "frontier_baselines"
    A.to_csv(d / "all.csv", index=False)
    O.to_csv(d / "tests.csv", index=False)


def frontier_revisit_fix():
    """Chao-U vs Frontier-Revisit, both with the calibrated position fix."""
    R = runs("frontier_revisit_fix")
    R["pol"] = "Frontier-Revisit"
    R["mm"] = True
    Cb = runs("frontier_baselines")
    Cb = Cb[Cb.policy == "Frontier-Revisit"].copy()
    Cb["pol"] = "Frontier-Revisit"
    Cb["mm"] = False
    M = runs("fix_calibrated")
    M["pol"] = M.policy.map({"Chao-U@bias": "Chao-U", "Frontier": "Frontier"})
    M["mm"] = True
    B = main_b_rerun()
    B["pol"] = B.method
    B["mm"] = False
    k = ["pol", "mm", "cond", "seed", "final_coverage_true", "steps_90",
         "rmse_xy_m", "rmse_xy_m_final", "anees_mean"]
    A = pd.concat([R[k + ["mm_accepts"]], Cb[k], M[k + ["mm_accepts"]], B[k]])
    A["reach99"] = A.final_coverage_true >= 99
    A.loc[A.steps_90 >= T, "steps_90"] = T
    print(A.groupby(["cond", "pol", "mm"]).agg(
        cov=("final_coverage_true", "median"), reach99=("reach99", "sum"),
        t90=("steps_90", "median"), rmse=("rmse_xy_m", "median"),
        rmse_final=("rmse_xy_m_final", "median"), anees=("anees_mean", "median"),
        acc=("mm_accepts", "median")).round(3).to_string())
    out = []
    for c in ["dense", "sparse", "dead"]:
        a = A[(A.cond == c) & (A.pol == "Chao-U") & A.mm].set_index("seed")
        b = A[(A.cond == c) & (A.pol == "Frontier-Revisit") & A.mm].set_index("seed")
        i = a.index.intersection(b.index)
        r = dict(cond=c, n=len(i))
        for m in ["rmse_xy_m_final", "rmse_xy_m", "final_coverage_true", "steps_90"]:
            r["d_" + m] = float((a.loc[i, m] - b.loc[i, m]).median())
            r["p_" + m] = wilcoxon(a.loc[i, m], b.loc[i, m]).pvalue
        bb, cc, pm = mcnemar(a.loc[i, "reach99"], b.loc[i, "reach99"])
        r.update(mcn_b=bb, mcn_c=cc, p_reach99=pm)
        out.append(r)
    O = pd.DataFrame(out)
    print("Chao-U + fix minus Frontier-Revisit + fix")
    print(O.round(4).T.to_string())
    d = FU / "frontier_revisit_fix"
    A.to_csv(d / "all.csv", index=False)
    O.to_csv(d / "tests.csv", index=False)


def frontier_ua():
    """Uncertainty-aware frontier vs the policies with the position fix."""
    U = runs("frontier_ua")
    U["pol"] = "Frontier-UA"
    U["mm"] = True
    U["reach99"] = U.final_coverage_true >= 99
    A = pd.read_csv(FU / "frontier_revisit_fix" / "all.csv")
    A = A[A.mm]
    cols = ["pol", "cond", "seed", "final_coverage_true", "steps_90",
            "rmse_xy_m_final", "rmse_xy_m", "anees_mean", "mm_accepts", "reach99"]
    D = pd.concat([A[cols], U[cols]])
    g = D.groupby(["cond", "pol"]).agg(
        n=("seed", "size"), cov=("final_coverage_true", "median"),
        r99=("reach99", "sum"), t90=("steps_90", "median"),
        rmse=("rmse_xy_m_final", "median"), rmse_t=("rmse_xy_m", "median"),
        anees=("anees_mean", "median"), fix=("mm_accepts", "median"))
    print(g.round(2).to_string())
    print("revisit fraction", U.groupby("cond").fallback_frac.median().round(3).to_dict())
    for c in ["dense", "sparse", "dead"]:
        u = U[U.cond == c].sort_values("seed")
        for p in ["Chao-U", "Frontier-Revisit", "Frontier"]:
            x = A[(A.pol == p) & (A.cond == c)].sort_values("seed")
            r = [c, p]
            for m in ["final_coverage_true", "rmse_xy_m_final", "steps_90"]:
                diff = u[m].values - x[m].values
                r += [m[:8], round(float(pd.Series(diff).median()), 2),
                      round(wilcoxon(u[m].values, x[m].values).pvalue, 4)]
            b = (u.reach99.values & ~x.reach99.values).sum()
            cc = (~u.reach99.values & x.reach99.values).sum()
            r += ["mcnemar", b, cc, round(binomtest(b, b + cc).pvalue, 3) if b + cc else 1.0]
            print(*r)
    D.to_csv(FU / "frontier_ua" / "all.csv", index=False)


def fix_scale_sweep():
    """Held-out seeds 60-64: measurement-covariance scale r of the fix."""
    R = runs("fix_scale_sweep")
    R["reach99"] = R.final_coverage_true >= 99
    g = R.groupby(["r_scale", "cond"]).agg(
        n=("seed", "size"), rmse=("rmse_xy_m_final", "median"),
        anees=("anees_mean", "median"), nees99=("nees_gt_chi2_99_frac", "median"),
        cov=("final_coverage_true", "median"), acc=("mm_accepts", "median"))
    print(g.round(2).unstack("cond").to_string())
    print(R.groupby("r_scale").agg(rmse=("rmse_xy_m_final", "median"),
                                   anees=("anees_mean", "median"),
                                   cov=("final_coverage_true", "median")).round(2))
    R.to_csv(FU / "fix_scale_sweep" / "all.csv", index=False)


def _heading_bias(batch, kappa):
    B = runs(batch)
    B["pol"] = B.policy.str.replace("@bias", "")
    B["mm"] = B.fix
    B["reach99"] = B.final_coverage_true >= 99
    B["kappa"] = kappa
    A = pd.read_csv(FU / "frontier_revisit_fix" / "all.csv")
    A = A[A.seed.isin(range(10)) & A.cond.isin(["dense", "dead"])].copy()
    A["kappa"] = 0
    cols = ["pol", "mm", "cond", "seed", "kappa", "final_coverage_true",
            "rmse_xy_m_final", "anees_mean", "reach99", "steps_90"]
    D = pd.concat([A[cols], B[cols]])
    g = D.groupby(["kappa", "pol", "mm", "cond"]).agg(
        n=("seed", "size"), cov=("final_coverage_true", "median"),
        r99=("reach99", "sum"), rmse=("rmse_xy_m_final", "median"),
        anees=("anees_mean", "median"), t90=("steps_90", "median"))
    print(g.round(2).to_string())
    print(B.groupby(["policy", "fix"]).rmse_theta_rad.median())
    D.to_csv(FU / batch / "all.csv", index=False)
    for c in ["dense", "dead"]:
        for mm in [False, True]:
            x = B[(B.pol == "Chao-U") & (B.cond == c) & (B.mm == mm)].sort_values("seed")
            y = B[(B.pol == "Frontier") & (B.cond == c) & (B.mm == mm)].sort_values("seed")
            print(c, mm, "cov diff",
                  round((x.final_coverage_true.values - y.final_coverage_true.values).mean(), 2),
                  "p", round(wilcoxon(x.final_coverage_true.values,
                                      y.final_coverage_true.values).pvalue, 4))
        for p in ["Chao-U", "Frontier-Revisit", "Frontier"]:
            x = B[(B.pol == p) & (B.cond == c) & (~B.mm)].sort_values("seed")
            y = B[(B.pol == p) & (B.cond == c) & (B.mm)].sort_values("seed")
            print(c, p, "rmse no fix -> fix", round(x.rmse_xy_m_final.median(), 2),
                  round(y.rmse_xy_m_final.median(), 2), "p",
                  round(wilcoxon(x.rmse_xy_m_final.values, y.rmse_xy_m_final.values).pvalue, 4))


def heading_bias_k4():
    _heading_bias("heading_bias_k4", 4)


def heading_bias_k1():
    _heading_bias("heading_bias_k1", 1)


def environments():
    """Two cluttered environments and an indoor floor plan, dense, 20 seeds."""
    R = runs("environments")
    R["reach99"] = R.final_coverage_true >= 99
    for c in ["steps_90", "steps_95", "steps_99"]:
        R.loc[R[c].isna(), c] = R.loc[R[c].isna(), "max_steps"] if "max_steps" in R else np.nan
    print(R.groupby(["env", "policy"]).agg(
        n=("seed", "size"), cov=("final_coverage_true", "median"),
        reach99=("reach99", "sum"), t90=("steps_90", "median"),
        t95=("steps_95", "median"), rmse=("rmse_xy_m_final", "median"),
        fb=("fallback_frac", "median")).round(2).to_string())
    out = []
    for e in R.env.unique():
        a = R[(R.env == e) & (R.policy == "Chao-U@bias")].set_index("seed")
        for x in ["Frontier", "Frontier-Revisit", "Chao-U@pending"]:
            b = R[(R.env == e) & (R.policy == x)].set_index("seed")
            i = a.index.intersection(b.index)
            r = dict(env=e, vs=x, n=len(i))
            for m in ["final_coverage_true", "steps_90", "steps_95"]:
                aa, bv = a.loc[i, m].astype(float), b.loc[i, m].astype(float)
                r["d_" + m] = float((aa - bv).median())
                r["p_" + m] = wilcoxon(aa, bv).pvalue if (aa - bv).abs().sum() > 0 else 1.0
            bb, cc, pm = mcnemar(a.loc[i, "reach99"], b.loc[i, "reach99"])
            r.update(mcn_b=bb, mcn_c=cc, p_reach99=pm)
            out.append(r)
    O = pd.DataFrame(out)
    print(O.round(4).to_string())
    S = signals("environments")
    S["cov"] = S.coverage_true
    S["truth"] = 1 - S["cov"] / 100
    S["s_pend"] = S.u_pending / S.n_known.clip(lower=1)
    S["s_chao"] = (S.u_chao_raw / S.n_known.clip(lower=1)).clip(upper=1)
    F = S.groupby(["policy", "env", "seed", "macro_step"]).agg(
        cov=("cov", "first"), s_pend=("s_pend", "median"),
        s_chao=("s_chao", "median"), n_known=("n_known", "median")).reset_index()
    rows = []
    for (p, e, s), g in F.groupby(["policy", "env", "seed"]):
        g = g.sort_values("macro_step").reset_index(drop=True)
        grow = g.n_known - g.n_known.shift(10)
        rules = {"chao": g.s_chao <= 0.01, "pend": g.s_pend <= 0.01,
                 "stagn": (grow <= 0.001 * g.n_known) & grow.notna()}
        rec = dict(policy=p, env=e, seed=s)
        for n, h in rules.items():
            idx = np.flatnonzero(h.values)
            rec[n + "_stop"] = bool(len(idx))
            rec[n + "_cov"] = float(g["cov"].iloc[idx[0]]) if len(idx) else np.nan
        rows.append(rec)
    Q = pd.DataFrame(rows)
    res = []
    for (e, p), g in Q.groupby(["env", "policy"]):
        r = dict(env=e, policy=p)
        for n in ["chao", "pend", "stagn"]:
            r[n + "_stoprate"] = g[n + "_stop"].mean()
            r[n + "_cov"] = g[n + "_cov"].median()
            r[n + "_premature"] = float((g[n + "_cov"] < 95).sum()) / len(g)
        res.append(r)
    print(pd.DataFrame(res).round(3).to_string())
    d = FU / "environments"
    R.to_csv(d / "all.csv", index=False)
    O.to_csv(d / "tests.csv", index=False)
    pd.DataFrame(res).to_csv(d / "stopping.csv", index=False)


def stopping():
    """Collective stopping on the logged signals (360 runs, offline).

    Rules: quorum (fleet median of s_Chao <= threshold), unanimity, individual
    stops, s_pend median rule; then matched-time comparison of the s_Chao
    quorum with a fixed time, s_pend + delay and stagnation, all calibrated to
    the same median stopping time.
    """
    S = _merged_signals().copy()
    S["s_chao"] = (S.u_chao_raw / S.n_known.clip(lower=1)).clip(upper=1)
    S["s_pend"] = S.u_pending / S.n_known.clip(lower=1)
    S["cov"] = S.coverage_true
    rows = []
    for (p, c, s), g in S.groupby(["policy", "cond", "seed"]):
        piv = g.pivot_table(index="macro_step", columns="agent_id", values="s_chao").sort_index()
        pp = g.pivot_table(index="macro_step", columns="agent_id", values="s_pend").sort_index()
        cov = g.groupby("macro_step")["cov"].first().sort_index()
        nk = g.groupby("macro_step")["n_known"].median().sort_index()
        steps = piv.index.values
        rec = dict(policy=p, cond=c, seed=s, final=cov.iloc[-1])

        def first(mask):
            idx = np.flatnonzero(mask)
            return (steps[idx[0]], cov.iloc[idx[0]]) if len(idx) else (np.nan, np.nan)

        for th in [0.005, 0.01, 0.02]:
            frac = (piv <= th).mean(axis=1).values
            for q, name in [(0.5, "q50"), (1.0, "q100")]:
                st, cv = first(frac >= q - 1e-9)
                rec[f"{name}_{th}_step"] = st
                rec[f"{name}_{th}_cov"] = cv
            # Individual: each agent stops at its own first crossing; the
            # fleet stops when the last agent stops.
            firsts = [np.flatnonzero((piv[a] <= th).values) for a in piv.columns]
            if all(len(f) for f in firsts):
                last = max(f[0] for f in firsts)
                rec[f"ind_{th}_step"] = steps[last]
                rec[f"ind_{th}_cov"] = cov.iloc[last]
            else:
                rec[f"ind_{th}_step"] = np.nan
                rec[f"ind_{th}_cov"] = np.nan
            e = [f[0] for f in firsts if len(f)]
            rec[f"ind_{th}_firstagent_cov"] = cov.iloc[min(e)] if e else np.nan
        pm = pp.median(axis=1).values
        st, cv = first(pm <= 0.01)
        rec["pend_step"] = st
        rec["pend_cov"] = cv
        rec["_cov"] = cov
        rec["_nk"] = nk
        rows.append(rec)
    O = pd.DataFrame(rows)
    out = FU / "stopping"
    out.mkdir(parents=True, exist_ok=True)
    O.drop(columns=["_cov", "_nk"]).to_csv(out / "stop_per_run.csv", index=False)

    def summ(col):
        st = O[col + "_step"]
        cv = O[col + "_cov"]
        return dict(stopped=float(st.notna().mean()),
                    premature=float((cv < 95).sum() / len(O)),
                    cov_med=float(cv.median()), step_med=float(st.median()))

    for th in [0.005, 0.01, 0.02]:
        for n in ["q50", "q100", "ind"]:
            print(th, n, {k: round(v, 3) for k, v in summ(f"{n}_{th}").items()})
    print("pend", summ("pend"))

    # Matched-time comparison.
    ref = O["q50_0.01_step"]
    Tm = float(ref.median())

    def cov_at(r, t):
        c = r["_cov"]
        if np.isnan(t):
            return c.iloc[-1]
        i = min(np.searchsorted(c.index.values, t), len(c) - 1)
        return c.iloc[i]

    def stag_stop(r, W):
        nk = r["_nk"]
        lag = max(1, int(W / 50))
        g = nk - nk.shift(lag)
        m = (g <= 0.001 * nk) & g.notna()
        idx = np.flatnonzero(m.values)
        return nk.index.values[idx[0]] if len(idx) else np.nan

    res = []

    def evaluate(name, stops):
        covs = np.array([cov_at(r, t) for (_, r), t in zip(O.iterrows(), stops)])
        st = np.array(stops, dtype=float)
        stopped = ~np.isnan(st)
        res.append(dict(rule=name, stopped=stopped.mean(),
                        premature=float(((covs < 95) & stopped).mean()),
                        below98=float(((covs < 98) & stopped).mean()),
                        cov_med=float(np.median(covs[stopped])) if stopped.any() else np.nan,
                        step_med=float(np.nanmedian(st))))

    evaluate("s_Chao quorum50 (1%)", list(ref))
    evaluate("fixed time T*=%d" % Tm, [Tm] * len(O))
    D = Tm - float(O["pend_step"].median())
    evaluate("s_pend + delay %d" % D, [min(t + D, T) for t in O["pend_step"]])
    best = None
    for W in [500, 1000, 2000, 3000, 4000, 5000, 6000]:
        st = [stag_stop(r, W) for _, r in O.iterrows()]
        m = np.nanmedian(st)
        if best is None or abs(m - Tm) < abs(best[1] - Tm):
            best = (W, m, st)
    evaluate("stagnation W=%d" % best[0], best[2])
    R = pd.DataFrame(res)
    print(R.round(3).to_string())
    R.to_csv(out / "matched_time.csv", index=False)


ANALYSES = {
    "reproduction": reproduction,
    "ledger_repair": ledger_repair,
    "family_extension": family_extension,
    "signal_sampling": signal_sampling,
    "signal_extension": signal_extension,
    "fix_uncalibrated": fix_uncalibrated,
    "fix_calibrated": fix_calibrated,
    "frontier_baselines": frontier_baselines,
    "frontier_revisit_fix": frontier_revisit_fix,
    "frontier_ua": frontier_ua,
    "fix_scale_sweep": fix_scale_sweep,
    "heading_bias_k4": heading_bias_k4,
    "heading_bias_k1": heading_bias_k1,
    "environments": environments,
    "stopping": stopping,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="*", choices=[[]] + list(ANALYSES),
                    metavar="NAME", help=", ".join(ANALYSES))
    ap.add_argument("--all", action="store_true",
                    help="run every analysis in dependency order")
    args = ap.parse_args()
    names = list(ANALYSES) if args.all else args.names
    if not names:
        ap.error("give analysis names or --all")
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        ANALYSES[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
