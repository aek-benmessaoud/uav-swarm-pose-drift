"""Build figures 1-6 (vector PDF in figures/, PNG preview in figures/png/).

Data: raw CSVs of the `bias` variant and per-step series from the traces.

    fig1  true coverage vs time, median +/- IQR, perfect/dense/dead, 90/95/99 lines
    fig2  speed-completeness plane (t90 vs P(reach 99)), one panel per epsilon
    fig3  belief vs true coverage over time, both policies
    fig4  dose-response in epsilon (perfect, 0.5, 1, 3 %): t90 and final coverage
    fig5  fleet RMSE vs time and vs travelled distance
    fig6  filter: (a) ANEES/NEES by variant, (b) RMSE gap vs dead by epsilon

Main = seeds 0-59 pooled for the trace figures (1, 3, 5); supplement repeats
them on 0-29 and 30-59. Figures 2, 4 and 6 use seeds 0-29 only, because that is
the only seed block with the sensitivity cells.

The per-step series of figures 1, 3 and 5 are read from
results/figure_cache/series.npz, which is shipped with the repository. With
--no-cache the series are rebuilt from the per-step traces (not shipped;
regenerate them with scripts/campaign/run_cells.py).

Usage:
    python scripts/figures/build_figures.py [--no-cache]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "figures"
PREVIEW = ROOT / "figures" / "png"
CACHE = ROOT / "results" / "figure_cache" / "series.npz"
CAMPAIGN = ROOT / "results" / "localization" / "campaign"
EPS3_FAMILY = ROOT / "results" / "localization" / "eps3_family"
UTILITY_DIR = ROOT / "results" / "localization" / "frontier_utility"
FILTER_DIR = ROOT / "results" / "localization" / "filter_ablation"

MAX_STEPS = 10_000
GRID = np.arange(1, MAX_STEPS + 1, dtype=np.float64)
# Plot every Nth sample: 10 000 vector points per curve make multi-MB PDFs and
# are invisible at print size. 2 000 points is still sub-pixel.
STRIDE = 5
COV_TOL = 1e-9
BOOT_SEED = 20261106
BOOT_N = 2000

CONDITIONS = ("perfect", "dense", "sparse", "dead")
EKF = ("dense", "sparse", "dead")

# policy -> (colour, linestyle, marker)
STYLE = {
    "Chao-U@bias": ("#1b3b8b", "-", "o"),
    "Frontier": ("#c0392b", "-", "s"),
    "Chao-U@pending": ("#2e8b57", "--", "^"),
    "Least-Visited Greedy": ("#8e44ad", "--", "D"),
    "Frontier-Utility": ("#d68910", ":", "v"),
}
LABEL = {
    "Chao-U@bias": "Chao-U",
    "Frontier": "Nearest-frontier",
    "Chao-U@pending": "Chao-U (pending-only)",
    "Least-Visited Greedy": "Least-visited greedy",
    "Frontier-Utility": "Frontier-utility",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

TRACE_SOURCE = {
    ("Chao-U@bias", "perfect"): {"0-29": ("controls_perfect", "loc_perfect"),
                                 "30-59": ("p30_perfect", "loc_perfect")},
    ("Frontier", "perfect"): {"0-29": ("controls_perfect", "loc_perfect"),
                              "30-59": ("p30_perfect", "loc_perfect")},
    ("Chao-U@bias", "dense"): {"0-29": ("controls_dense", "ekf_dense@eps1pct_V2@filter-ci@range5m"),
                               "30-59": ("p30_dense", "ekf_dense@eps1pct_V2@filter-ci@range5m")},
    ("Frontier", "dense"): {"0-29": ("main_B", "ekf_dense@eps1pct_V2@filter-ci@range5m"),
                            "30-59": ("p30_dense", "ekf_dense@eps1pct_V2@filter-ci@range5m")},
    ("Chao-U@bias", "sparse"): {"0-29": ("controls_sparse", "ekf_sparse@eps1pct_V2@filter-ci@range5m"),
                                "30-59": ("p30_sparse", "ekf_sparse@eps1pct_V2@filter-ci@range5m")},
    ("Frontier", "sparse"): {"0-29": ("controls_sparse", "ekf_sparse@eps1pct_V2@filter-ci@range5m"),
                             "30-59": ("p30_sparse", "ekf_sparse@eps1pct_V2@filter-ci@range5m")},
    ("Chao-U@bias", "dead"): {"0-29": ("controls_dead", "ekf_dead@eps1pct_V2@filter-ci@range5m"),
                              "30-59": ("p30_dead", "ekf_dead@eps1pct_V2@filter-ci@range5m")},
    ("Frontier", "dead"): {"0-29": ("main_B", "ekf_dead@eps1pct_V2@filter-ci@range5m"),
                           "30-59": ("p30_dead", "ekf_dead@eps1pct_V2@filter-ci@range5m")},
}


def trace_path(directory: str, tag: str, policy: str, seed: int) -> Path:
    return CAMPAIGN / directory / "traces" / (
        f"raw_comm_limited@{tag}__{policy}"
    ) / f"run_{seed:02d}.csv"


def load_trace(path: Path) -> dict[str, np.ndarray]:
    frame = pd.read_csv(
        path,
        usecols=["macro_step", "coverage_true", "coverage_belief",
                 "err_xy", "distance_cum"],
    )
    frame["err2"] = frame["err_xy"] ** 2
    grouped = frame.groupby("macro_step", sort=True).agg(
        cov=("coverage_true", "first"),
        bel=("coverage_belief", "first"),
        err2=("err2", "mean"),
        dist=("distance_cum", "mean"),
    )
    steps = grouped.index.to_numpy(dtype=np.float64)
    out = {}
    for key, values in (("cov", grouped["cov"].to_numpy(float)),
                        ("bel", grouped["bel"].to_numpy(float)),
                        ("dist", grouped["dist"].to_numpy(float))):
        out[key] = np.interp(GRID, steps, values)
    rmse = np.sqrt(grouped["err2"].to_numpy(float))
    out["rmse"] = np.interp(GRID, steps, rmse)
    return out


def build_cache(force: bool = False) -> dict:
    if CACHE.exists() and not force:
        stored = np.load(CACHE)
        cache: dict = {}
        for key in stored.files:
            policy, condition, block, field = key.split("|")
            cache.setdefault((policy, condition, block), {})[field] = stored[key]
        print(f"cache: {len(cache)} series loaded")
        return cache

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    accum: dict[tuple[str, str, str], dict[str, list[np.ndarray]]] = {}
    total = 0
    for (policy, condition), blocks in TRACE_SOURCE.items():
        for block, (directory, tag) in blocks.items():
            for seed in range(0 if block == "0-29" else 30,
                              30 if block == "0-29" else 60):
                path = trace_path(directory, tag, policy, seed)
                if not path.exists():
                    print(f"MISSING {path}")
                    continue
                series = load_trace(path)
                slot = accum.setdefault((policy, condition, block), {})
                for field, values in series.items():
                    slot.setdefault(field, []).append(
                        values.astype(np.float32))
                total += 1
        print(f"  read {policy} / {condition}")
    flat: dict[str, np.ndarray] = {}
    for (policy, condition, block), fields in accum.items():
        for field, values in fields.items():
            flat[f"{policy}|{condition}|{block}|{field}"] = np.stack(values)
    np.savez_compressed(CACHE, **flat)
    print(f"cache: {total} traces -> {CACHE.name} "
          f"({flat[list(flat)[0]].shape[0]} seeds per block)")
    cache = {}
    for key in flat:
        policy, condition, block, field = key.split("|")
        cache.setdefault((policy, condition, block), {})[field] = flat[key]
    return cache


def pooled(cache, policy, condition, blocks) -> dict[str, np.ndarray]:
    keys = [(policy, condition, block) for block in blocks]
    out = {}
    for field in ("cov", "bel", "rmse", "dist"):
        out[field] = np.concatenate([cache[key][field] for key in keys], axis=0)
    return out


def band(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.median(stack, axis=0),
            np.percentile(stack, 25, axis=0),
            np.percentile(stack, 75, axis=0))


def median_ci(values: np.ndarray, n_boot: int = BOOT_N,
              seed: int = BOOT_SEED) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    median = float(np.median(values))
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True)
    medians = np.median(draws, axis=1)
    return median, float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(PREVIEW / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {pdf.relative_to(ROOT)}")


def panel_steps(ax, width_sec=True) -> None:
    ax.set_xlabel("macro-step" + (" (0.2 s per step)" if width_sec else ""))
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.set_xlim(0, MAX_STEPS)


# ---------------------------------------------------------------------- fig1
def fig_coverage(cache, blocks, suffix: str, title: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.85, 4.1), sharex=True)
    for column, condition in enumerate(("perfect", "dense", "dead")):
        for policy in ("Chao-U@bias", "Frontier"):
            stack = pooled(cache, policy, condition, blocks)["cov"]
            median, q1, q3 = band(stack)
            colour = STYLE[policy][0]
            for row in (0, 1):
                axes[row, column].plot(GRID[::STRIDE], median[::STRIDE],
                                       color=colour, label=LABEL[policy])
                axes[row, column].fill_between(GRID[::STRIDE], q1[::STRIDE],
                                               q3[::STRIDE], color=colour,
                                               alpha=0.18, lw=0)
        axes[0, column].set_title(text(condition))
        axes[0, column].set_ylim(0, 101)
        axes[1, column].set_ylim(88.5, 100.4)
        for level in (90, 95, 99):
            axes[1, column].axhline(level, color="0.45", lw=0.6,
                                    ls=(0, (3, 3)))
            axes[1, column].text(MAX_STEPS * 0.985, level + 0.12, f"{level}%",
                                 color="0.30", fontsize=6, ha="right")
        for row in (0, 1):
            axes[row, column].grid(alpha=0.25, linewidth=0.4)
            axes[row, column].set_xlim(0, MAX_STEPS)
    axes[0, 0].text(0.03, 0.92, "full range", transform=axes[0, 0].transAxes,
                    fontsize=6, color="0.35")
    axes[1, 0].text(0.03, 0.08, "zoom", transform=axes[1, 0].transAxes,
                    fontsize=6, color="0.35")
    axes[0, 0].set_ylabel("true coverage (%)")
    axes[1, 0].set_ylabel("true coverage (%)")
    axes[1, 0].set_xlabel("macro-step (0.2 s per step)")
    axes[1, 1].set_xlabel("macro-step (0.2 s per step)")
    axes[1, 2].set_xlabel("macro-step (0.2 s per step)")
    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.suptitle(title, fontsize=8, y=1.005)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    save(fig, f"fig1_coverage_vs_time{suffix}")


def text(condition: str) -> str:
    return {"perfect": "perfect", "dense": "dense ($\\varepsilon=1\\%$)",
            "sparse": "sparse", "dead": "dead-reckoning"}[condition]


# ---------------------------------------------------------------------- fig3
def fig_belief(cache, blocks, suffix: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3), sharey=True)
    for ax, condition in zip(axes, ("dense", "dead")):
        for policy in ("Chao-U@bias", "Frontier"):
            series = pooled(cache, policy, condition, blocks)
            colour = STYLE[policy][0]
            true_med, true_q1, true_q3 = band(series["cov"])
            bel_med, bel_q1, bel_q3 = band(series["bel"])
            ax.plot(GRID[::STRIDE], bel_med[::STRIDE], color=colour, ls="--",
                    label=f"{LABEL[policy]}: belief")
            ax.plot(GRID[::STRIDE], true_med[::STRIDE], color=colour, ls="-",
                    label=f"{LABEL[policy]}: true")
            ax.fill_between(GRID[::STRIDE], true_q1[::STRIDE], true_q3[::STRIDE], color=colour, alpha=0.12, lw=0)
        ax.set_title(text(condition))
        ax.set_ylim(0, 101)
        panel_steps(ax)
    axes[0].set_ylabel("coverage (%)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=6)
    fig.suptitle(title, fontsize=8, y=1.03)
    save(fig, f"fig3_belief_vs_true{suffix}")


# ---------------------------------------------------------------------- fig5
def fig_rmse(cache, blocks, suffix: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for policy in ("Chao-U@bias", "Frontier"):
        colour = STYLE[policy][0]
        for condition in ("dense", "dead"):
            series = pooled(cache, policy, condition, blocks)
            median, q1, q3 = band(series["rmse"])
            axes[0].plot(GRID[::STRIDE], median[::STRIDE], color=colour,
                         ls="-" if condition == "dense" else "--",
                         label=f"{LABEL[policy]}, {condition}")
            axes[0].fill_between(GRID[::STRIDE], q1[::STRIDE], q3[::STRIDE], color=colour, alpha=0.10, lw=0)
    panel_steps(axes[0])
    axes[0].set_ylabel("fleet RMSE$_xy$ (m)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6)

    grid = np.arange(100, 9000, 100.0)
    for policy in ("Chao-U@bias", "Frontier"):
        colour = STYLE[policy][0]
        for condition in ("dense", "dead"):
            series = pooled(cache, policy, condition, blocks)
            curves = []
            for index in range(series["rmse"].shape[0]):
                curves.append(np.interp(grid, series["dist"][index],
                                        series["rmse"][index]))
            curves = np.asarray(curves)
            median, q1, q3 = band(curves)
            axes[1].plot(grid, median, color=colour,
                         ls="-" if condition == "dense" else "--",
                         label=f"{LABEL[policy]}, {condition}")
            axes[1].fill_between(grid, q1, q3, color=colour, alpha=0.10, lw=0)
    axes[1].set_xlabel("travelled distance per agent (m)")
    axes[1].grid(alpha=0.25, linewidth=0.4)
    fig.suptitle(title, fontsize=8, y=1.02)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, f"fig5_rmse{suffix}")


# ------------------------------------------------------- raw-CSV helpers
def read_raw(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    for column in ("steps_90", "final_coverage_true", "rmse_xy_m_final",
                   "anees_mean", "nees_gt_chi2_99_frac"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["seed"] = pd.to_numeric(frame["run"], errors="coerce").astype(int)
    return frame


def t90_of(frame: pd.DataFrame) -> np.ndarray:
    values = frame["steps_90"].to_numpy(float)
    return values[values < MAX_STEPS]


def reach99(frame: pd.DataFrame) -> float:
    return float((frame["final_coverage_true"] >= 99 - COV_TOL).mean())


EPS_TAG = {"0.5%": "eps0.5pct", "1%": "eps1pct", "3%": "eps3pct"}


def cell_raw(epsilon: str, condition: str, policy: str) -> Path | None:
    """Resolve a (epsilon, condition, policy) raw CSV across campaign trees."""
    # Filenames use underscores where the label has a space.
    stem = policy.replace(" ", "_")
    if epsilon == "1%":
        candidates = [
            CAMPAIGN / f"controls_{condition}" / (
                f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
                f"@range5m__{stem}.csv"),
            CAMPAIGN / "main_B" / (
                f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
                f"@range5m__{stem}.csv"),
            UTILITY_DIR / f"ekf_{condition}" / (
                f"raw_comm_limited@ekf_{condition}@eps1pct_V2@filter-ci"
                f"__{stem}.csv"),
        ]
    elif epsilon == "0.5%":
        candidates = [CAMPAIGN / "sensitivity_0p5" / (
            f"raw_comm_limited@ekf_{condition}@eps0.5pct_V2@filter-ci"
            f"@range5m__{stem}.csv")]
    else:
        candidates = [
            CAMPAIGN / "sensitivity_3" / (
                f"raw_comm_limited@ekf_{condition}@eps3pct_V2@filter-ci"
                f"@range5m__{stem}.csv"),
            EPS3_FAMILY / f"ekf_{condition}" / (
                f"raw_comm_limited@ekf_{condition}@eps3pct_V2@filter-ci"
                f"__{stem}.csv"),
            UTILITY_DIR / f"ekf_{condition}" / (
                f"raw_comm_limited@ekf_{condition}@eps3pct_V2@filter-ci"
                f"__{stem}.csv"),
        ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------- fig2
def fig_speed_completeness() -> None:
    policies = ("Frontier", "Frontier-Utility", "Least-Visited Greedy",
                "Chao-U@pending", "Chao-U@bias")
    markers = {"dense": "o", "sparse": "s", "dead": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.35), sharey=True)
    eps_tex = {"0.5%": "0.5\\%", "1%": "1\\%", "3%": "3\\%"}
    for ax, epsilon in zip(axes, ("0.5%", "1%", "3%")):
        for policy in policies:
            colour = STYLE[policy][0]
            for condition in EKF:
                path = cell_raw(epsilon, condition, policy)
                frame = read_raw(path) if path else None
                if frame is None:
                    continue
                speed = float(np.median(t90_of(frame)))
                complete = reach99(frame)
                ax.scatter(speed, complete, s=18, color=colour,
                           marker=markers[condition], zorder=3,
                           edgecolor="white", linewidth=0.4)
        ax.set_title(f"$\\varepsilon={eps_tex[epsilon]}$")
        ax.set_xlabel("median $t_{90}$ (macro-steps)")
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.set_ylim(-0.04, 1.04)
    axes[0].set_ylabel("P(reach 99%)")
    handles = [plt.Line2D([], [], color=STYLE[p][0], marker="o", lw=0,
                          ms=4, label=LABEL[p]) for p in policies]
    handles += [plt.Line2D([], [], color="0.3", marker=m, lw=0, ms=4,
                           label=c) for c, m in markers.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=6, bbox_to_anchor=(0.5, -0.06), handletextpad=0.3,
               columnspacing=1.0)
    fig.tight_layout(pad=0.3, rect=(0, 0.10, 1, 1))
    save(fig, "fig2_speed_completeness")


# ---------------------------------------------------------------------- fig4
def fig_dose_response() -> None:
    levels = [("perfect", None), ("0.5%", 0.5), ("1%", 1.0), ("3%", 3.0)]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3))
    for policy in ("Chao-U@bias", "Frontier"):
        colour = STYLE[policy][0]
        xs, t90, cov = [], [], []
        for index, (label, epsilon) in enumerate(levels):
            if epsilon is None:
                path = CAMPAIGN / "controls_perfect" / (
                    f"raw_comm_limited@loc_perfect__{policy}.csv")
            else:
                path = cell_raw(label, "dense", policy)
            frame = read_raw(path) if path else None
            if frame is None:
                continue
            xs.append(index)
            t90.append(t90_of(frame))
            cov.append(frame["final_coverage_true"].to_numpy(float))
        for panel, values, ylabel in ((axes[0], t90, "$t_{90}$ (macro-steps)"),
                                      (axes[1], cov, "final true coverage (%)")):
            for x, sample in zip(xs, values):
                jitter = np.random.default_rng(1000 + x).uniform(-0.09, 0.09, sample.size)
                panel.scatter(x + jitter, sample, s=6, color=colour, alpha=0.28,
                              lw=0)
                median, low, high = median_ci(sample)
                panel.errorbar(x, median, yerr=[[median - low], [high - median]],
                               color=colour, fmt="o", ms=3.5, lw=0.9, capsize=2)
            panel.set_xticks(range(len(levels)))
            panel.set_xticklabels(["perfect", "0.5%", "1%", "3%"])
            panel.set_xlabel("localization error $\\varepsilon$")
            panel.set_ylabel(ylabel)
            panel.grid(alpha=0.25, linewidth=0.4)
    axes[0].legend(handles=[plt.Line2D([], [], color=STYLE[p][0], marker="o",
                                       lw=1, ms=4, label=LABEL[p])
                            for p in ("Chao-U@bias", "Frontier")],
                   frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=1.6)
    save(fig, "fig4_dose_response")


# ---------------------------------------------------------------------- fig6
def fig_filter() -> None:
    variants = [
        ("CI+skip (B)", CAMPAIGN / "controls_dense" / (
            "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci"
            "@range5m__Chao-U@bias.csv")),
        ("CI, no skip", FILTER_DIR / "ci_no_skip_dense" / (
            "raw_comm_limited@ekf_dense@eps1pct_V2@filter-ci_no_skip"
            "@range5m__Chao-U@bias.csv")),
        ("naive fusion", FILTER_DIR / "naive_dense" / (
            "raw_comm_limited@ekf_dense@eps1pct_V2@filter-naive"
            "@range5m__Chao-U@bias.csv")),
        ("inflation (A)", CAMPAIGN / "a_optimistic" / (
            "raw_comm_limited@ekf_dense@eps1pct_V2@range5m__Chao-U@bias_cap.csv")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4))

    for index, (name, path) in enumerate(variants):
        frame = read_raw(path)
        if frame is None:
            print(f"  fig6: missing {path.name}")
            continue
        anees = frame["anees_mean"].to_numpy(float)
        anees = anees[np.isfinite(anees) & (anees > 0)]
        jitter = np.random.default_rng(2000 + index).uniform(-0.12, 0.12, anees.size)
        axes[0].scatter(index + jitter, anees, s=7, color="0.25", alpha=0.5, lw=0)
        median, low, high = median_ci(anees)
        axes[0].errorbar(index, median, yerr=[[median - low], [high - median]],
                         fmt="o", color="#c0392b", ms=4, lw=1.1, capsize=2)
    axes[0].set_yscale("log")
    axes[0].axhline(3.0, color="#1b3b8b", lw=0.8, ls="--")
    axes[0].text(0.02, 0.06, "dashed: expected ANEES = 3", color="#1b3b8b",
                 fontsize=6, transform=axes[0].transAxes)
    axes[0].set_xticks(range(len(variants)))
    axes[0].set_xticklabels([v[0] for v in variants], rotation=20, ha="right")
    axes[0].set_ylabel("per-run ANEES (mean over agent-steps)")
    axes[0].set_title("(a) consistency by filter variant, dense, $\\varepsilon=1\\%$")
    axes[0].grid(alpha=0.25, linewidth=0.4)

    for policy in ("Chao-U@bias", "Frontier"):
        colour = STYLE[policy][0]
        xs, stats = [], []
        for position, epsilon in enumerate(("0.5%", "1%", "3%")):
            dense = cell_raw(epsilon, "dense", policy)
            dead = cell_raw(epsilon, "dead", policy)
            if not dense or not dead:
                continue
            a, b = read_raw(dense), read_raw(dead)
            merged = a.merge(b, on="seed", suffixes=("_dense", "_dead"))
            gap = (merged["rmse_xy_m_final_dense"]
                   - merged["rmse_xy_m_final_dead"]).to_numpy(float)
            gap = gap[np.isfinite(gap)]
            median, low, high = median_ci(gap)
            xs.append(position)
            stats.append((median, low, high))
        if xs:
            axes[1].errorbar(xs, [s[0] for s in stats],
                             yerr=[[s[0] - s[1] for s in stats],
                                   [s[2] - s[0] for s in stats]],
                             fmt="o-", color=colour, ms=4, lw=1.0, capsize=2,
                             label=LABEL[policy])
    axes[1].axhline(0.0, color="0.4", lw=0.7)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["0.5%", "1%", "3%"])
    axes[1].set_xlabel("localization error $\\varepsilon$")
    axes[1].set_ylabel("RMSE$_{dense}$ $-$ RMSE$_{dead}$ (m)")
    axes[1].set_title("(b) gain/loss of the cooperative updates")
    axes[1].grid(alpha=0.25, linewidth=0.4)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=1.4)
    save(fig, "fig6_filter")


# ---------------------------------------------------------------------- table
def summary_table(cache) -> None:
    rows = []
    for policy in ("Chao-U@bias", "Frontier"):
        for condition in EKF:
            series = pooled(cache, policy, condition, ("0-29", "30-59"))
            cov = series["cov"][:, -1]
            steps90 = np.argmax(series["cov"] >= 90, axis=1) + 1
            rows.append({
                "policy": LABEL[policy], "condition": condition, "n": len(cov),
                "t90_median": float(np.median(steps90)),
                "p99": float((cov >= 99 - COV_TOL).mean()),
                "final_cov_median": float(np.median(cov)),
                "final_rmse_median": float(np.median(series["rmse"][:, -1])),
            })
    table = pd.DataFrame(rows)
    table.to_csv(CACHE.parent / "figure_data_summary.csv", index=False,
                 float_format="%.6g")
    print(table.to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    cache = build_cache(force=args.no_cache)
    blocks = ("0-29", "30-59")

    print("figure 1 / 3 / 5 (pooled 60 seeds)")
    fig_coverage(cache, blocks, "", "True coverage, 60 pooled seeds")
    fig_belief(cache, blocks, "", "Belief vs truth, 60 pooled seeds")
    fig_rmse(cache, blocks, "", "Localization error, 60 pooled seeds")

    print("supplement (per seed block)")
    for block, label in (("0-29", "seeds 0--29"), ("30-59", "seeds 30--59")):
        suffix = f"_seeds{block}"
        fig_coverage(cache, (block,), suffix, f"True coverage, {label}")
        fig_belief(cache, (block,), suffix, f"Belief vs truth, {label}")
        fig_rmse(cache, (block,), suffix, f"Localization error, {label}")

    print("figure 2 / 4 / 6 (seeds 0-29)")
    fig_speed_completeness()
    fig_dose_response()
    fig_filter()

    summary_table(cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
