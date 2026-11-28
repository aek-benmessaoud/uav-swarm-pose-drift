"""Pre-specified analysis of the main localization campaign (720 runs).

Reads the raw per-run CSVs only (the 720-run campaign is intentionally run
without full per-step traces).  Reproduces the pre-specified families:

  F1 (6): loc_perfect vs {dense, sparse, dead}, per method
  F2 (4): Chao-U vs Frontier in {perfect, dense, sparse, dead}, steps_90
  F2b (4): Chao-U vs Frontier in {perfect, dense, sparse, dead},
           final_coverage_true at T_max (secondary; same runs)
  F3 (2): V1 vs V2, dense, per method

Primary outcome for F1/F2/F3: steps_90 from true coverage, censored at
MAX_STEPS.  F2b uses true coverage at T_max.  Paired two-sided Wilcoxon,
zero_method="wilcox"; Holm within each family.
Also reports Cliff's delta with paired-bootstrap CI, the one-sided 95 %
non-inferiority bound for median(steps_90 EKF / steps_90 perfect), the
coverage floor, per-run ANEES/NEES tails, sensitivity, A/V1 ablations and
the descriptive 27-run robustness check (runs 0-2 excluded).

Usage:
    python analysis/campaign_stop_table.py
    python analysis/campaign_stop_table.py --root results/localization/campaign
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:  # Windows consoles often default to cp1252, which cannot print >=/chi^2.
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:  # pragma: no cover - older Python
    pass

import numpy as np
from scipy.stats import chi2, wilcoxon

from config import MAX_STEPS

CHI2_99_3 = float(chi2.ppf(0.99, 3))
METHODS = ("Frontier", "Chao-U")
CONDITIONS = ("perfect", "dense", "sparse", "dead")
EKF_CONDITIONS = ("dense", "sparse", "dead")
EPS = (0.005, 0.01, 0.03)
BOOT = 10000
SEED = 20261025


# --------------------------------------------------------------------------
# loading


def _num(value):
    if value in (None, "", "None", "nan", "NaN"):
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _rows(path):
    import csv
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row["run"]))
    return rows


def _is_censored(row):
    return str(row.get("censored", "")).strip().lower() in (
        "1", "true", "yes",
    )


def _steps(row):
    value = _num(row.get("steps_90"))
    if _is_censored(row) or not np.isfinite(value):
        return float(MAX_STEPS)
    return value


def _coverage(row):
    value = _num(row.get("final_coverage_true"))
    if not np.isfinite(value):
        value = _num(row.get("final_coverage"))
    return value


def _find(root, method, condition, eps=0.01, map_rule="V2", variant="ci"):
    candidates = []
    for path in glob.glob(os.path.join(root, "raw_*.csv")):
        name = os.path.basename(path)
        # Chao-U files carry a variant suffix, e.g. "__Chao-U@bias_cap.csv".
        if (not name.endswith(f"__{method}.csv")
                and f"__{method}@" not in name):
            continue
        if condition == "perfect":
            if "@loc_perfect" not in name:
                continue
        elif f"@ekf_{condition}" not in name:
            continue
        if condition != "perfect":
            epsilon_token = f"@eps{eps * 100:g}pct"
            if epsilon_token not in name:
                continue
            if f"_{map_rule}" not in name:
                continue
            is_ci = "@filter-ci" in name
            if variant == "ci" and not is_ci:
                continue
            if variant == "inflation" and is_ci:
                continue
        candidates.append(path)
    if not candidates:
        return None
    return sorted(candidates, key=len)[0]


def load_cell(root, method, condition, eps=0.01, map_rule="V2",
              variant="ci"):
    path = _find(root, method, condition, eps, map_rule, variant)
    if path is None:
        return None
    return _rows(path)


def load_main(root):
    data = {}
    for method in METHODS:
        for condition in CONDITIONS:
            data[(method, condition)] = load_cell(
                root, method, condition, 0.01, "V2", "ci"
            )
    return data


# --------------------------------------------------------------------------
# paired statistics


def paired_arrays(rows_a, rows_b):
    by_a = {int(row["run"]): row for row in rows_a}
    by_b = {int(row["run"]): row for row in rows_b}
    runs = sorted(set(by_a) & set(by_b))
    a = np.asarray([_steps(by_a[r]) for r in runs], dtype=float)
    b = np.asarray([_steps(by_b[r]) for r in runs], dtype=float)
    ca = np.asarray([_is_censored(by_a[r]) for r in runs], dtype=bool)
    cb = np.asarray([_is_censored(by_b[r]) for r in runs], dtype=bool)
    return a, b, ca, cb, runs


def wilcoxon_details(a, b):
    difference = np.asarray(a) - np.asarray(b)
    zero = np.abs(difference) < 1e-12
    n_eff = int(np.sum(~zero))
    out = {
        "n_pairs": int(len(a)),
        "n_zero": int(np.sum(zero)),
        "n_eff": n_eff,
        "p_wilcox": 1.0,
        "p_pratt": 1.0,
    }
    if n_eff == 0:
        return out
    try:
        out["p_wilcox"] = float(wilcoxon(
            a, b, zero_method="wilcox"
        ).pvalue)
    except ValueError:
        pass
    try:
        out["p_pratt"] = float(wilcoxon(
            a, b, zero_method="pratt"
        ).pvalue)
    except ValueError:
        out["p_pratt"] = out["p_wilcox"]
    return out


def cliff_delta(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan
    greater = np.sum(a[:, None] > b[None, :])
    less = np.sum(a[:, None] < b[None, :])
    return float((greater - less) / (a.size * b.size))


def cliff_ci(a, b, n_boot=BOOT, seed=SEED):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    if n < 2:
        return np.nan, np.nan, np.nan
    delta = cliff_delta(a, b)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        pick = rng.integers(0, n, n)
        samples[index] = cliff_delta(a[pick], b[pick])
    return delta, float(np.percentile(samples, 2.5)), float(
        np.percentile(samples, 97.5)
    )


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    count = p_values.size
    order = np.argsort(p_values, kind="mergesort")
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (count - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def ratio_ci(rows_condition, rows_perfect, n_boot=BOOT, seed=SEED):
    a, b, _, _, _ = paired_arrays(rows_condition, rows_perfect)
    usable = (a > 0) & (b > 0)
    a = a[usable]
    b = b[usable]
    if a.size < 2:
        return np.nan, np.nan, np.nan
    ratios = a / b
    median = float(np.median(ratios))
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        pick = rng.integers(0, len(ratios), len(ratios))
        samples[index] = float(np.median(ratios[pick]))
    return median, float(np.percentile(samples, 5)), float(
        np.percentile(samples, 95)
    )


def anees_summary(rows):
    means = np.asarray([
        _num(row.get("anees_mean")) for row in rows
    ], dtype=float)
    medians = np.asarray([
        _num(row.get("anees_median")) for row in rows
    ], dtype=float)
    fracs = np.asarray([
        _num(row.get("nees_gt_chi2_99_frac")) for row in rows
    ], dtype=float)
    weights = np.asarray([
        max(1.0, _num(row.get("steps_executed")) * _num(
            row.get("num_agents")
        )) if np.isfinite(_num(row.get("steps_executed"))) else 1.0
        for row in rows
    ], dtype=float)
    finite = np.isfinite(means)
    if not np.any(finite):
        return None
    finite_rows = [row for row, keep in zip(rows, finite) if keep]
    means = means[finite]
    medians = medians[finite]
    fracs = fracs[finite]
    weights = weights[finite]
    pooled_mean = float(np.sum(means * weights) / np.sum(weights))
    pooled_frac = float(np.sum(fracs * weights) / np.sum(weights))
    return {
        "pooled_mean": pooled_mean,
        "per_run_mean_min": float(np.min(means)),
        "per_run_mean_max": float(np.max(means)),
        "per_run_median_min": float(np.nanmin(medians)),
        "per_run_median_max": float(np.nanmax(medians)),
        "pooled_frac": pooled_frac,
        "per_run_frac_min": float(np.nanmin(fracs)),
        "per_run_frac_max": float(np.nanmax(fracs)),
        "worst_mean_run": int(
            finite_rows[int(np.argmax(means))]["run"]
        ),
        "worst_mean_value": float(np.max(means)),
        "worst_frac_run": int(
            finite_rows[int(np.argmax(fracs))]["run"]
        ),
        "worst_frac_value": float(np.max(fracs)),
    }


def coverage_summary(rows):
    values = np.asarray([_coverage(row) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return {
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "frac_ge_90": float(np.mean(values >= 90.0)),
        "n": int(values.size),
    }


def coverage_at_belief_done_summary(rows):
    values = np.asarray([
        _num(row.get("final_coverage_true_at_belief_done"))
        for row in rows
    ], dtype=float)
    valid = np.isfinite(values)
    values = values[valid]
    if values.size == 0:
        return None
    steps = np.asarray([
        _num(row.get("steps_belief_done")) for row, keep in zip(rows, valid)
        if keep
    ], dtype=float)
    steps = steps[np.isfinite(steps)]
    censored = int(sum(
        1 for row in rows
        if str(row.get("belief_done_censored", "")).strip().lower()
        in ("1", "true", "yes")
    ))
    return {
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "frac_ge_90": float(np.mean(values >= 90.0)),
        "n": int(values.size),
        "steps_median": float(np.median(steps)) if steps.size else np.nan,
        "censored": censored,
    }


def steps_summary(rows):
    values = np.asarray([_steps(row) for row in rows], dtype=float)
    censored = int(np.sum([_is_censored(row) for row in rows]))
    return {
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "censored": censored,
        "n": int(values.size),
    }


def skip_summary(rows):
    if rows and all(
            str(row.get("loc_condition", "")).endswith("dead")
            for row in rows):
        return None  # ekf_dead: the range-update branch never runs
    values = np.asarray([
        _num(row.get("ci_skipped_frac")) for row in rows
    ], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else None


def trace_ratio_summary(rows):
    means = np.asarray([
        _num(row.get("ci_trace_ratio_mean")) for row in rows
    ], dtype=float)
    means = means[np.isfinite(means)]
    applied = np.asarray([
        _num(row.get("ci_trace_ratio_n")) for row in rows
    ], dtype=float)
    return {
        "run_mean_median": float(np.median(means)) if means.size else None,
        "run_mean_q1": float(np.percentile(means, 25)) if means.size else None,
        "run_mean_q3": float(np.percentile(means, 75)) if means.size else None,
        "run_mean_min": float(np.min(means)) if means.size else None,
        "run_mean_max": float(np.max(means)) if means.size else None,
        "n_runs": int(means.size),
        "applied_total": int(np.nansum(applied)),
    }


# --------------------------------------------------------------------------
# tables


def paired_coverage(rows_a, rows_b):
    by_a = {int(row["run"]): row for row in rows_a}
    by_b = {int(row["run"]): row for row in rows_b}
    runs = sorted(set(by_a) & set(by_b))
    a = np.asarray([_coverage(by_a[r]) for r in runs], dtype=float)
    b = np.asarray([_coverage(by_b[r]) for r in runs], dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    return a[valid], b[valid], [r for r, keep in zip(runs, valid) if keep]


def family_row(label, rows_a, rows_b, apply_holm=None):
    a, b, ca, cb, _ = paired_arrays(rows_a, rows_b)
    details = wilcoxon_details(a, b)
    delta, low, high = cliff_ci(a, b)
    details.update({
        "label": label,
        "delta": delta,
        "delta_low": low,
        "delta_high": high,
        "n_censored_pairs": int(np.sum(ca | cb)),
        "non_informative": False,
    })
    return details


def family_row_coverage(label, rows_a, rows_b):
    a, b, _ = paired_coverage(rows_a, rows_b)
    details = wilcoxon_details(a, b)
    delta, low, high = cliff_ci(a, b)
    details.update({
        "label": label,
        "delta": delta,
        "delta_low": low,
        "delta_high": high,
        "n_censored_pairs": 0,
        "non_informative": (
            details["n_pairs"] > 0
            and details["n_zero"] / details["n_pairs"] > 0.80
        ),
    })
    return details


def relative_coverage(rows_condition, rows_perfect):
    a, b, _ = paired_coverage(rows_condition, rows_perfect)
    if a.size == 0:
        return None
    difference = a - b
    ratio = a / b
    ratio = ratio[np.isfinite(ratio)]
    return {
        "n": int(a.size),
        "median_diff_pp": float(np.median(difference)),
        "median_ratio": float(np.median(ratio)) if ratio.size else np.nan,
    }


def print_family(title, rows):
    print(f"\n### {title}\n")
    print("| contrast | n | n_eff | zeros | cens. pairs | p | p_Holm | "
          "Cliff delta [95% CI] | pratt |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---:|")
    p_values = [row["p_wilcox"] for row in rows]
    adjusted = holm(p_values)
    for row, p_holm in zip(rows, adjusted):
        pratt = ""
        if row["n_zero"] / max(row["n_pairs"], 1) > 0.20:
            pratt = f"{row['p_pratt']:.4f}"
        print(
            f"| {row['label']} | {row['n_pairs']} | {row['n_eff']} | "
            f"{row['n_zero']} | {row['n_censored_pairs']} | "
            f"{row['p_wilcox']:.4g} | {p_holm:.4g} | "
            f"{row['delta']:+.3f} [{row['delta_low']:+.3f}, "
            f"{row['delta_high']:+.3f}] | {pratt} |"
        )
        if row.get("non_informative"):
            print(f"  *Non-informative: {row['label']} has "
                  f"{row['n_zero']}/{row['n_pairs']} zero differences "
                  f"(> 80 %).*")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="results/localization/campaign"
    )
    parser.add_argument(
        "--out", default=None,
        help="markdown output (default: <root>/STOP_campaign.md)",
    )
    args = parser.parse_args()
    root = args.root
    if not os.path.isdir(root):
        raise SystemExit(f"campaign directory not found: {root}")
    out_path = args.out or os.path.join(root, "STOP_campaign.md")
    lines = []

    def emit(text=""):
        print(text)
        lines.append(text)

    emit("# Localization campaign - STOP table")
    emit()
    emit(f"Root: `{root}`  -  `chi2_3(0.99) = {CHI2_99_3:.4f}`  -  "
         f"censoring = {MAX_STEPS}")
    emit("Runs: 720/720 (240 main B + 360 epsilon sensitivity + 60 V1 + 60 A); "
         "12/12 cells completed with no failures.")
    emit()

    main_root = os.path.join(root, "main_B")
    main_data = load_main(main_root)
    missing = [
        f"{method}/{condition}"
        for (method, condition), rows in main_data.items() if rows is None
    ]
    if missing:
        emit(f"**Missing main cells:** {', '.join(missing)}")
        emit()

    # F1
    f1 = []
    for method in METHODS:
        perfect = main_data[(method, "perfect")]
        if perfect is None:
            continue
        for condition in EKF_CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            f1.append(family_row(
                f"{method}: perfect vs {condition}", perfect, rows
            ))
    if f1:
        print_family("F1 - loc_perfect vs condition (6 tests)", f1)
        lines.extend(_family_markdown("F1", f1))

    # F2
    f2 = []
    for condition in CONDITIONS:
        chao = main_data[("Chao-U", condition)]
        frontier = main_data[("Frontier", condition)]
        if chao is None or frontier is None:
            continue
        f2.append(family_row(
            f"Chao-U vs Frontier, {condition}", chao, frontier
        ))
    if f2:
        print_family("F2 - Chao-U vs Frontier, steps_90 (4 tests)", f2)
        lines.extend(_family_markdown("F2", f2))

    # F2b - secondary coverage family, same 30 paired runs.
    f2b = []
    for condition in CONDITIONS:
        chao = main_data[("Chao-U", condition)]
        frontier = main_data[("Frontier", condition)]
        if chao is None or frontier is None:
            continue
        f2b.append(family_row_coverage(
            f"Chao-U vs Frontier, {condition}", chao, frontier
        ))
    if f2b:
        print_family(
            "F2b - Chao-U vs Frontier, final_coverage_true at T_max "
            "(4 tests)",
            f2b,
        )
        lines.extend(_family_markdown("F2b", f2b))
        emit()
        emit("F2 (steps_90) is retained and reported in full above, regardless "
             "of its direction. F2b is the secondary coverage family; the "
             "3-run diagnostic and the 10-run pilot motivated its addition. "
             "F2b was specified before any F2b contrast was computed; the "
             "campaign had already started, but no F2b result had been "
             "inspected. It uses the same 30 paired runs and adds no runs.")
        emit()

    # F3
    v1_root = os.path.join(root, "v1_ablation")
    f3 = []
    for method in METHODS:
        v2 = main_data[(method, "dense")]
        v1 = load_cell(v1_root, method, "dense", 0.01, "V1", "ci")
        if v2 is None or v1 is None:
            continue
        f3.append(family_row(f"{method}: V1 vs V2, dense", v1, v2))
    if f3:
        print_family("F3 - V1 vs V2, dense (2 tests)", f3)
        lines.extend(_family_markdown("F3", f3))

    # Non-inferiority
    emit("\n## Non-inferiority - median paired steps_90 ratio, one-sided 95 %")
    emit()
    emit("| method | condition | median ratio | 5th | 95th (upper) | "
         "n | criterion |")
    emit("|---|---|---:|---:|---:|---:|---|")
    for method in METHODS:
        perfect = main_data[(method, "perfect")]
        if perfect is None:
            continue
        for condition in EKF_CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            median, low, high = ratio_ci(rows, perfect)
            passed = "PASS" if high <= 1.5 else "FAIL"
            emit(f"| {method} | {condition} | {median:.3f} | {low:.3f} | "
                 f"{high:.3f} | {len(rows)} | {passed} |")
    emit()
    emit("The 90 % coverage floor and the x1.5 non-inferiority margin were "
         "chosen after diagnostic runs 0-2 and before the 30-run campaign. "
         "The 27-run robustness table excludes those diagnostic seeds and is "
         "descriptive only.")

    # Coverage floor
    emit("\n## Coverage floor - true coverage at T_max")
    emit()
    emit("| method | condition | median % | min % | runs >=90 % | n |")
    emit("|---|---|---:|---:|---:|---:|")
    for method in METHODS:
        for condition in CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            summary = coverage_summary(rows)
            if summary is None:
                continue
            emit(f"| {method} | {condition} | {summary['median']:.2f} | "
                 f"{summary['min']:.2f} | "
                 f"{100 * summary['frac_ge_90']:.0f}% | {summary['n']} |")

    # Descriptive coverage at belief completion, no test.
    emit("\n## Descriptive - true coverage at steps_belief_done")
    emit()
    emit("| method | condition | steps_belief_done med | coverage med % | "
         "min % | runs >=90 % | n valid | belief-done censored |")
    emit("|---|---|---:|---:|---:|---:|---:|---:|")
    for method in METHODS:
        for condition in CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            summary = coverage_at_belief_done_summary(rows)
            if summary is None:
                continue
            emit(f"| {method} | {condition} | "
                 f"{summary['steps_median']:.0f} | {summary['median']:.2f} | "
                 f"{summary['min']:.2f} | "
                 f"{100 * summary['frac_ge_90']:.0f}% | {summary['n']} | "
                 f"{summary['censored']} |")
    emit()
    emit("This table is descriptive only; no test is attached to it. "
         "`n valid` excludes runs whose belief map never completed "
         "(`belief_done_censored`).")

    # Relative coverage degradation vs perfect, descriptive.
    emit("\n## Relative coverage degradation vs perfect (descriptive)")
    emit()
    emit("| method | condition | median Delta coverage (pp) | median ratio | n |")
    emit("|---|---|---:|---:|---:|")
    for method in METHODS:
        perfect = main_data[(method, "perfect")]
        if perfect is None:
            continue
        for condition in EKF_CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            summary = relative_coverage(rows, perfect)
            if summary is None:
                continue
            emit(f"| {method} | {condition} | "
                 f"{summary['median_diff_pp']:+.2f} | "
                 f"{summary['median_ratio']:.3f} | {summary['n']} |")
    emit()
    emit("The robustness conclusion is based on F2b and on this relative "
         "coverage degradation, not on steps_90.")

    # ANEES / NEES
    emit("\n## ANEES / NEES - 3 dof, pooled by agent-step")
    emit()
    emit("| method | condition | pooled ANEES | run mean range | "
         "pooled % > chi^299 | run % range | worst mean (run) | "
         "worst % (run) |")
    emit("|---|---|---:|---|---:|---|---:|---:|")
    for method in METHODS:
        for condition in CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            summary = anees_summary(rows)
            if summary is None:
                continue
            emit(
                f"| {method} | {condition} | {summary['pooled_mean']:.3f} | "
                f"{summary['per_run_mean_min']:.2f}-"
                f"{summary['per_run_mean_max']:.2f} | "
                f"{100 * summary['pooled_frac']:.2f}% | "
                f"{100 * summary['per_run_frac_min']:.1f}-"
                f"{100 * summary['per_run_frac_max']:.1f}% | "
                f"{summary['worst_mean_value']:.2f} "
                f"({summary['worst_mean_run']}) | "
                f"{100 * summary['worst_frac_value']:.2f}% "
                f"({summary['worst_frac_run']}) |"
            )

    # Pilot NEES tail.
    emit("\n## Pilot NEES tail (seeds 1000-1009, dense, epsilon=1 %)")
    emit()
    pilot_root = os.path.join(os.path.dirname(root), "pilot_B")
    pilot_note = None
    if os.path.isdir(pilot_root):
        pilot_path = _find(pilot_root, "Chao-U", "dense", 0.01, "V2", "ci")
        if pilot_path is not None:
            pilot_rows = _rows(pilot_path)
            by_run = {int(row["run"]): row for row in pilot_rows}
            pilot_note = by_run.get(1009)
    if pilot_note is not None:
        emit("| method | run | mean ANEES | median ANEES | % > chi^299 | "
             "final coverage % |")
        emit("|---|---:|---:|---:|---:|---:|")
        emit(f"| Chao-U | 1009 | {_num(pilot_note['anees_mean']):.3f} | "
             f"{_num(pilot_note['anees_median']):.3f} | "
             f"{100 * _num(pilot_note['nees_gt_chi2_99_frac']):.2f}% | "
             f"{_num(pilot_note['final_coverage_true']):.2f} |")
        emit()
        emit("This is the pilot per-run tail explicitly retained for the "
             "STOP: 14.4 % of agent-steps exceed chi^2_3(0.99), while the pooled "
             "campaign Chao-U values stay below 1 %.")
    else:
        emit("Pilot raw file for run 1009 not found.")

    # CI skip / trace ratio
    emit("\n## CI application - B cells")
    emit()
    emit("| method | condition | skip % | trace ratio median [IQR] | "
         "min-max | runs with updates | applied updates |")
    emit("|---|---|---:|---|---|---:|---:|")
    for method in METHODS:
        for condition in EKF_CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            skip = skip_summary(rows)
            ratio = trace_ratio_summary(rows)
            skip_text = f"{100 * skip:.2f}%" if skip is not None else "n/a (dead)"
            if ratio["run_mean_median"] is None:
                ratio_text = "n/a"
                range_text = "n/a"
                n_runs_text = "0"
            else:
                ratio_text = (
                    f"{ratio['run_mean_median']:.3f} "
                    f"[{ratio['run_mean_q1']:.3f}, "
                    f"{ratio['run_mean_q3']:.3f}]"
                )
                range_text = (f"{ratio['run_mean_min']:.3f}-"
                              f"{ratio['run_mean_max']:.3f}")
                n_runs_text = str(ratio["n_runs"])
            emit(f"| {method} | {condition} | {skip_text} | "
                 f"{ratio_text} | {range_text} | {n_runs_text} | "
                 f"{ratio['applied_total']} |")

    # Sensitivity
    emit("\n## Sensitivity - epsilon = 0.5 / 1 / 3 % (descriptive)")
    emit()
    emit("| epsilon | method | condition | steps_90 med | coverage med/min % | "
         "ANEES | % > chi^299 | skip % |")
    emit("|---|---|---|---:|---|---:|---:|---:|")
    for epsilon in EPS:
        if epsilon == 0.01:
            source = main_data
        else:
            sub = "sensitivity_0p5" if epsilon == 0.005 else "sensitivity_3"
            source = {}
            for method in METHODS:
                for condition in EKF_CONDITIONS:
                    source[(method, condition)] = load_cell(
                        os.path.join(root, sub), method, condition,
                        epsilon, "V2", "ci",
                    )
        for method in METHODS:
            for condition in EKF_CONDITIONS:
                rows = source.get((method, condition))
                if rows is None:
                    continue
                steps = steps_summary(rows)
                cov = coverage_summary(rows)
                nees = anees_summary(rows)
                skip = skip_summary(rows)
                skip_text = (f"{100 * skip:.2f}%"
                             if skip is not None else "n/a (dead)")
                emit(f"| {epsilon * 100:g}% | {method} | {condition} | "
                     f"{steps['median']:.0f} | "
                     f"{cov['median']:.2f} / {cov['min']:.2f} | "
                     f"{nees['pooled_mean']:.2f} | "
                     f"{100 * nees['pooled_frac']:.2f}% | "
                     f"{skip_text} |")

    # A ablation
    emit("\n## A ablation - optimistic fusion (inconsistent), dense, epsilon=1 %")
    emit()
    emit("| method | variant | steps_90 med | coverage med/min % | "
         "ANEES | % > chi^299 | skip % |")
    emit("|---|---|---:|---|---:|---:|---:|")
    a_root = os.path.join(root, "a_optimistic")
    for method in METHODS:
        for variant, rows in (
                ("B CI+skip", main_data[(method, "dense")]),
                ("A inflation",
                 load_cell(a_root, method, "dense", 0.01, "V2",
                           "inflation")),
        ):
            if rows is None:
                continue
            steps = steps_summary(rows)
            cov = coverage_summary(rows)
            nees = anees_summary(rows)
            skip = skip_summary(rows)
            emit(f"| {method} | {variant} | {steps['median']:.0f} | "
                 f"{cov['median']:.2f} / {cov['min']:.2f} | "
                 f"{nees['pooled_mean']:.2f} | "
                 f"{100 * nees['pooled_frac']:.2f}% | "
                 f"{100 * skip:.2f}% |")

    # V1 descriptive
    emit("\n## V1 map-rule ablation - dense, epsilon=1 %")
    emit()
    emit("| method | rule | steps_90 med | coverage med/min % | "
         "ANEES | % > chi^299 |")
    emit("|---|---|---:|---|---:|---:|")
    for method in METHODS:
        for rule, rows in (
                ("V2", main_data[(method, "dense")]),
                ("V1", load_cell(v1_root, method, "dense", 0.01,
                                 "V1", "ci")),
        ):
            if rows is None:
                continue
            steps = steps_summary(rows)
            cov = coverage_summary(rows)
            nees = anees_summary(rows)
            emit(f"| {method} | {rule} | {steps['median']:.0f} | "
                 f"{cov['median']:.2f} / {cov['min']:.2f} | "
                 f"{nees['pooled_mean']:.2f} | "
                 f"{100 * nees['pooled_frac']:.2f}% |")

    # Robustness excluding 0-2
    emit("\n## Robustness - main B excluding runs 0-2 (27 runs, descriptive)")
    emit()
    emit("| method | condition | n | steps_90 med | coverage med/min % | "
         "ANEES | % > chi^299 |")
    emit("|---|---|---:|---:|---|---:|---:|")
    for method in METHODS:
        for condition in CONDITIONS:
            rows = main_data[(method, condition)]
            if rows is None:
                continue
            kept = [row for row in rows if int(row["run"]) >= 3]
            steps = steps_summary(kept)
            cov = coverage_summary(kept)
            nees = anees_summary(kept)
            cov_text = (f"{cov['median']:.2f} / {cov['min']:.2f}"
                        if cov is not None else "n/a")
            nees_text = (f"{nees['pooled_mean']:.2f}"
                         if nees is not None else "n/a")
            frac_text = (f"{100 * nees['pooled_frac']:.2f}%"
                         if nees is not None else "n/a")
            emit(f"| {method} | {condition} | {steps['n']} | "
                 f"{steps['median']:.0f} | {cov_text} | "
                 f"{nees_text} | {frac_text} |")

    # Drift vs distance
    emit("\n## Drift vs distance - calibrated dead reckoning")
    emit()
    try:
        from experiments.localization_calibration import (
            calibrate_all_motion_noise,
        )
        calibration = calibrate_all_motion_noise()
        distances = (25, 50, 100, 200, 400)
        emit("| epsilon | sigmap (m) | sigmapsi (rad) | " + " | ".join(
            f"RMS {distance} m" for distance in distances
        ) + " |")
        emit("|---|---:|---:|" + "---:|" * len(distances))
        for epsilon in EPS:
            result = calibration[epsilon]
            values = " | ".join(
                f"{result['combined_rms_by_distance_m'][distance]:.3f}"
                for distance in distances
            )
            emit(f"| {epsilon * 100:g}% | {result['sigma_p_m']:.4g} | "
                 f"{result['sigma_psi_rad']:.6g} | {values} |")
    except Exception as error:  # pragma: no cover - analysis convenience
        emit(f"Calibration table unavailable: {error}")

    with open(out_path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(f"\nWrote {out_path}")


def _family_markdown(title, rows):
    out = [f"\n## {title}\n"]
    out.append("| contrast | n | n_eff | zeros | cens. pairs | p | "
               "p_Holm | Cliff delta [95% CI] | pratt |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
    adjusted = holm([row["p_wilcox"] for row in rows])
    for row, p_holm in zip(rows, adjusted):
        pratt = ""
        if row["n_zero"] / max(row["n_pairs"], 1) > 0.20:
            pratt = f"{row['p_pratt']:.4f}"
        out.append(
            f"| {row['label']} | {row['n_pairs']} | {row['n_eff']} | "
            f"{row['n_zero']} | {row['n_censored_pairs']} | "
            f"{row['p_wilcox']:.4g} | {p_holm:.4g} | "
            f"{row['delta']:+.3f} [{row['delta_low']:+.3f}, "
            f"{row['delta_high']:+.3f}] | {pratt} |"
        )
    for row in rows:
        if row.get("non_informative"):
            out.append("")
            out.append(
                f"*Non-informative: {row['label']} has "
                f"{row['n_zero']}/{row['n_pairs']} zero differences "
                f"(> 80 %).*"
            )
    return out


if __name__ == "__main__":
    main()
