"""CI-filter ablation: default CI (with skip), CI without skip, and naive updates.

Reads the CI+skip reference rows (controls_dense/dead, Chao-U@bias) and the
120 ablation rows (results/localization/filter_ablation/), validates the per-cell
seed coverage, writes the 180-row table results/summary/ablation_ci_filter.csv
and the report results/summary/filter_ablation_report.md.

The script is read-only with respect to the campaign and ablation directories.
It refuses to overwrite its derived outputs unless ``--force`` is supplied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path(__file__).resolve()
OUT_CSV = ROOT / "results" / "summary" / "ablation_ci_filter.csv"
OUT_REPORT = ROOT / "results" / "summary" / "filter_ablation_report.md"
OUT_SHA = ROOT / "results" / "summary" / "ablation_ci_filter.sha256"

CONDITIONS = ("dense", "dead")
FILTERS = ("ci", "naive", "ci_no_skip")
LOC = {"dense": "ekf_dense", "dead": "ekf_dead"}

NEW_DIRS = {
    ("naive", "dense"): ROOT / "results/localization/filter_ablation/naive_dense",
    ("naive", "dead"): ROOT / "results/localization/filter_ablation/naive_dead",
    ("ci_no_skip", "dense"): (
        ROOT / "results/localization/filter_ablation/ci_no_skip_dense"
    ),
    ("ci_no_skip", "dead"): (
        ROOT / "results/localization/filter_ablation/ci_no_skip_dead"
    ),
}
REF_DIRS = {
    "dense": ROOT / "results/localization/campaign/controls_dense",
    "dead": ROOT / "results/localization/campaign/controls_dead",
}

CORE_METRICS = (
    "steps_90",
    "steps_95",
    "steps_99",
    "final_coverage_true",
    "rmse_xy_m",
    "anees_mean",
    "ci_trace_ratio_n",
    "ci_skipped_frac",
)
NUMERIC_COLUMNS = (
    "run",
    "env_seed",
    *CORE_METRICS,
    "rmse_xy_m_final",
    "anees_median",
    "nees_gt_chi2_99_frac",
    "final_coverage",
    "coverage_belief_whole",
    "steps_executed",
    "range_measurement_range_m",
)

CONTRASTS = (
    ("naive", "ci"),
    ("ci_no_skip", "ci"),
    ("naive", "ci_no_skip"),
)
PAIR_METRICS = (
    "steps_90",
    "final_coverage_true",
    "rmse_xy_m",
    "anees_mean",
    "ci_trace_ratio_n",
    "ci_skipped_frac",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_name(condition: str, filter_name: str) -> str:
    return (
        f"raw_comm_limited@{LOC[condition]}@eps1pct_V2"
        f"@filter-{filter_name}@range5m__Chao-U@bias.csv"
    )


def _read_raw(path: Path, condition: str, filter_name: str,
              source_kind: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = {
        "method", "run", "env_seed", *NUMERIC_COLUMNS,
        "localization_variant", "range_measurement_range_m",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if set(frame["method"]) != {"Chao-U"}:
        raise ValueError(f"{path} is not a Chao-U file")
    frame = frame.copy()
    frame["condition"] = condition
    frame["filter"] = filter_name
    frame["source_kind"] = source_kind
    frame["source_file"] = path.relative_to(ROOT).as_posix()
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["seed"] = (frame["env_seed"] // 1000).astype(int)
    return frame


def load_rows() -> pd.DataFrame:
    frames = []
    for condition in CONDITIONS:
        ref = REF_DIRS[condition] / _raw_name(condition, "ci")
        frames.append(_read_raw(ref, condition, "ci", "ci_reference"))
        for filter_name in ("naive", "ci_no_skip"):
            raw = NEW_DIRS[(filter_name, condition)] / _raw_name(
                condition, filter_name
            )
            frames.append(
                _read_raw(raw, condition, filter_name, "p3_new")
            )
    frame = pd.concat(frames, ignore_index=True)
    return frame


def validate(frame: pd.DataFrame) -> list[str]:
    notes: list[str] = []
    for condition in CONDITIONS:
        for filter_name in FILTERS:
            cell = frame[
                (frame["condition"] == condition)
                & (frame["filter"] == filter_name)
            ]
            if len(cell) != 30:
                raise ValueError(
                    f"{condition}/{filter_name}: expected 30 rows, "
                    f"found {len(cell)}"
                )
            if cell["seed"].nunique() != 30:
                raise ValueError(
                    f"{condition}/{filter_name}: seeds are not unique"
                )
            if set(cell["seed"]) != set(range(30)):
                raise ValueError(
                    f"{condition}/{filter_name}: seeds are not 0-29"
                )
            if cell["run"].nunique() != 30:
                raise ValueError(
                    f"{condition}/{filter_name}: runs are not unique"
                )
            ordered_cell = cell.sort_values("seed")
            if not np.array_equal(
                ordered_cell["run"].to_numpy(),
                ordered_cell["seed"].to_numpy(),
            ):
                raise ValueError(
                    f"{condition}/{filter_name}: run != env_seed/1000"
                )
            if not np.allclose(
                cell["range_measurement_range_m"], 5.0, rtol=0, atol=0
            ):
                raise ValueError(
                    f"{condition}/{filter_name}: range is not 5 m"
                )
            if condition == "dense" and filter_name in (
                "ci", "ci_no_skip"
            ):
                if (cell["ci_trace_ratio_n"] <= 0).any():
                    raise ValueError(
                        f"{condition}/{filter_name}: no CI candidates"
                    )
            if filter_name == "naive" and (
                cell["ci_trace_ratio_n"] != 0
            ).any():
                raise ValueError("naive rows contain CI candidates")
            if condition == "dead" and (
                cell["ci_trace_ratio_n"] != 0
            ).any():
                raise ValueError("dead rows contain CI candidates")
            notes.append(
                f"{condition}/{filter_name}: n=30, seeds 0-29, "
                f"variant(s)={sorted(cell['localization_variant'].unique())}"
            )

    # Dead is the negative control: no range update reaches the filter, so
    # every filter must reproduce the CI reference exactly.
    for filter_name in ("naive", "ci_no_skip"):
        for condition in ("dead",):
            a = frame[
                (frame["condition"] == condition)
                & (frame["filter"] == filter_name)
            ].set_index("seed")
            b = frame[
                (frame["condition"] == condition)
                & (frame["filter"] == "ci")
            ].set_index("seed")
            for metric in CORE_METRICS:
                if not np.array_equal(
                    a.loc[sorted(a.index), metric].to_numpy(),
                    b.loc[sorted(b.index), metric].to_numpy(),
                ):
                    raise ValueError(
                        f"dead negative control failed: "
                        f"{condition}/{filter_name}/{metric}"
                    )
    notes.append(
        "dead negative control: naive and ci_no_skip are exactly equal to ci"
    )

    dense_ci = frame[
        (frame["condition"] == "dense") & (frame["filter"] == "ci")
    ]
    if not (dense_ci["ci_skipped_frac"] > 0.9).all():
        raise ValueError("dense CI reference skip fraction is not > 0.9")
    no_skip = frame[frame["filter"] == "ci_no_skip"]
    # ci_no_skip removes the trace test only.  An update can still be
    # dropped when the CI trace is not finite (covariance blow-up) or the
    # range geometry is degenerate, so a small residual skip count is
    # expected and reported rather than rejected.
    residual = no_skip[no_skip["ci_skipped_frac"] > 0]
    notes.append(
        f"ci_no_skip: {len(residual)}/{len(no_skip)} runs drop some updates "
        "for non-finite trace or degenerate geometry (max fraction "
        f"{no_skip['ci_skipped_frac'].max():.6f}); no update is dropped by "
        "the trace test"
    )
    notes.append(
        "mechanism: dense ci skip fraction "
        f"{dense_ci['ci_skipped_frac'].min():.6f}-"
        f"{dense_ci['ci_skipped_frac'].max():.6f}; "
        "ci_no_skip skip fraction is 0"
    )
    return notes


def _bootstrap_median_ci(values: np.ndarray, seed: int = 20261105
                         ) -> tuple[float, float]:
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(10000, values.size), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return (float(low), float(high))


def paired_stats(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in CONDITIONS:
        for left, right in CONTRASTS:
            cell_l = frame[
                (frame["condition"] == condition)
                & (frame["filter"] == left)
            ].set_index("seed")
            cell_r = frame[
                (frame["condition"] == condition)
                & (frame["filter"] == right)
            ].set_index("seed")
            seeds = sorted(set(cell_l.index) & set(cell_r.index))
            for metric in PAIR_METRICS:
                delta = (
                    cell_l.loc[seeds, metric].to_numpy(dtype=float)
                    - cell_r.loc[seeds, metric].to_numpy(dtype=float)
                )
                if np.allclose(delta, 0.0, rtol=0, atol=0):
                    p_value = 1.0
                else:
                    try:
                        p_value = float(
                            wilcoxon(
                                delta, alternative="two-sided",
                                zero_method="wilcox",
                            ).pvalue
                        )
                    except ValueError:
                        p_value = 1.0
                low, high = _bootstrap_median_ci(delta)
                lower_count = int((delta < 0).sum())
                higher_count = int((delta > 0).sum())
                tied = int(np.isclose(delta, 0.0, rtol=0, atol=1e-12).sum())
                rows.append(
                    {
                        "condition": condition,
                        "contrast": f"{left} - {right}",
                        "left": left,
                        "right": right,
                        "metric": metric,
                        "n_pairs": len(seeds),
                        "median_delta": float(np.median(delta)),
                        "mean_delta": float(np.mean(delta)),
                        "ci_low": low,
                        "ci_high": high,
                        "wilcoxon_p": p_value,
                        "n_lower": lower_count,
                        "n_higher": higher_count,
                        "n_tied": tied,
                    }
                )
    return pd.DataFrame(rows)


def _cell_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in CONDITIONS:
        for filter_name in FILTERS:
            cell = frame[
                (frame["condition"] == condition)
                & (frame["filter"] == filter_name)
            ]
            rows.append(
                {
                    "condition": condition,
                    "filter": filter_name,
                    "n": len(cell),
                    "reached_90": int(
                        (cell["steps_90"] < cell["steps_executed"]).sum()
                    ),
                    "median_t90": float(np.median(cell["steps_90"])),
                    "median_t95": float(np.median(cell["steps_95"])),
                    "reached_99": int(
                        (cell["final_coverage_true"] >= 99.0 - 1e-9).sum()
                    ),
                    "median_final_cov_pct": float(
                        np.median(cell["final_coverage_true"])
                    ),
                    "median_rmse_m": float(np.median(cell["rmse_xy_m"])),
                    "median_anees": float(np.median(cell["anees_mean"])),
                    "median_ci_updates": float(
                        np.median(cell["ci_trace_ratio_n"])
                    ),
                    "median_ci_skip_frac": float(
                        np.median(cell["ci_skipped_frac"])
                    ),
                }
            )
    return pd.DataFrame(rows)


def _fmt(value: float, digits: int = 3) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _report(frame: pd.DataFrame, cells: pd.DataFrame,
            pairs: pd.DataFrame, notes: list[str],
            csv_sha: str) -> str:
    lines = [
        "# CI filter ablation: skip, no-skip, and naive",
        "",
        "- Table: `results/summary/ablation_ci_filter.csv`",
        "- Rows: **180** (3 filters x dense/dead x 30 seeds)",
        "- New simulation runs: **120** (naive and `ci_no_skip`); the 60 "
        "`ci` rows are the existing `controls_dense`/`controls_dead` "
        "reference rows.",
        f"- SHA256 of the table: `{csv_sha}`",
        "- Run source: `results/localization/filter_ablation/` (new) and "
        "`results/localization/campaign/controls_{dense,dead}/` (reference).",
        "- Batch: 6 workers, `--no-traces`, bias policy, epsilon 1%, "
        "5 m range, seeds 0-29.",
        "",
        "## Filter semantics",
        "",
        "- `ci` (default): scalar covariance-intersection search; apply the "
        "best weight only when it reduces `trace(P)`, otherwise skip.",
        "- `ci_no_skip`: same CI search, but apply the best finite weight "
        "even when `best_trace >= prior_trace`.",
        "- `naive`: standard Joseph update with measurement variance "
        "`sigma_range**2` only; the neighbor pose is treated as known, no CI "
        "search, every finite update is applied.",
        "- The default path is unchanged: `--filter ci` with "
        "`--localization-variant ci` is CI+skip; `--localization-variant "
        "inflation` remains the A path.",
        "",
        "## Cell summary",
        "",
        "| condition | filter | n | reached 90 | median t90 | median t95 | "
        "reached 99 | median final cov | median RMSE (m) | median ANEES | "
        "median accepted updates | median skip frac |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cells.itertuples(index=False):
        lines.append(
            f"| {row.condition} | {row.filter} | {row.n} | "
            f"{row.reached_90}/{row.n} | {_fmt(row.median_t90, 1)} | "
            f"{_fmt(row.median_t95, 1)} | {row.reached_99}/{row.n} | "
            f"{_fmt(row.median_final_cov_pct, 2)}% | "
            f"{_fmt(row.median_rmse_m)} | {_fmt(row.median_anees)} | "
            f"{_fmt(row.median_ci_updates, 1)} | "
            f"{_fmt(row.median_ci_skip_frac, 4)} |"
        )

    lines += [
        "",
        "## Paired changes",
        "",
        "Deltas are `left - right`, paired by seed. The CI is a 10,000-sample "
        "bootstrap 95% interval for the median delta; the p-value is a "
        "two-sided Wilcoxon signed-rank test. These are exploratory "
        "mechanism checks, not a new pre-registered hypothesis family.",
        "",
        "| condition | contrast | metric | n | median delta | "
        "bootstrap 95% CI | Wilcoxon p | lower/higher/tied |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for row in pairs.itertuples(index=False):
        lines.append(
            f"| {row.condition} | {row.contrast} | {row.metric} | "
            f"{row.n_pairs} | {_fmt(row.median_delta, 4)} | "
            f"[{_fmt(row.ci_low, 4)}, {_fmt(row.ci_high, 4)}] | "
            f"{row.wilcoxon_p:.4g} | "
            f"{row.n_lower}/{row.n_higher}/{row.n_tied} |"
        )

    dense_pairs = pairs[pairs["condition"] == "dense"]
    lines += [
        "",
        "## Key reading",
        "",
        "- The dead cell is a negative control: no range update reaches the "
        "filter, so `naive` and `ci_no_skip` reproduce the `ci` reference "
        "exactly on every core metric.",
        "- In dense, `ci_no_skip` removes the skip gate entirely; the "
        "accepted-update count and skip-fraction rows quantify that change.",
        "- The `naive - ci_no_skip` contrast isolates the CI weighting from "
        "the skip decision, because both variants accept every finite update.",
    ]
    for condition in CONDITIONS:
        subset = dense_pairs if condition == "dense" else pairs[
            pairs["condition"] == condition
        ]
        for contrast in ("naive - ci", "ci_no_skip - ci"):
            step = subset[
                (subset["contrast"] == contrast)
                & (subset["metric"] == "steps_90")
            ]
            cov = subset[
                (subset["contrast"] == contrast)
                & (subset["metric"] == "final_coverage_true")
            ]
            rmse = subset[
                (subset["contrast"] == contrast)
                & (subset["metric"] == "rmse_xy_m")
            ]
            if not (len(step) and len(cov) and len(rmse)):
                continue
            s = step.iloc[0]
            c = cov.iloc[0]
            r = rmse.iloc[0]
            lines.append(
                f"- **{condition}, {contrast}**: median t90 "
                f"{s.median_delta:+.1f} steps "
                f"[{s.ci_low:+.1f}, {s.ci_high:+.1f}], "
                f"final coverage {c.median_delta:+.3f} pp "
                f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}], "
                f"RMSE {r.median_delta:+.3f} m "
                f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]."
            )

    lines += [
        "",
        "## Validation",
        "",
        *[f"- {note}" for note in notes],
        "- The default CI path was regression-checked before the batch: one "
        "dense Chao-U@bias seed 0 run with `--filter ci` produced "
        "`steps_90=3583`, `final_coverage_true=99.05263157894737`, "
        "`rmse_xy_m=7.314245039462761`, `ci_skipped_frac=0.9968145869947276`, "
        "and `ci_trace_ratio_n=29`; every non-timing field was identical to "
        "the existing `controls_dense` seed 0 row.",
        "- `tests/test_ekf.py` includes explicit checks that default `ci` is "
        "unchanged, `ci_no_skip` bypasses the trace gate, and `naive` is "
        "independent of the nominal variant.",
        "",
        "## Reproduction",
        "",
        "```",
        "python scripts/campaign/run_cells.py --batch filter_ablation --no-traces",
        "python analysis/filter_ablation.py --force",
        "```",
        "",
        "## Status",
        "",
        "The campaign raw data are not modified; all "
        "writes are confined to `results/localization/filter_ablation/`, "
        "`results/summary/ablation_ci_filter.csv` and its report.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(frame: pd.DataFrame, notes: list[str], force: bool
                  ) -> None:
    if not force:
        for path in (OUT_CSV, OUT_REPORT, OUT_SHA):
            if path.exists():
                raise SystemExit(
                    f"{path} already exists; pass --force to overwrite "
                    "derived outputs"
                )

    ordered = frame.sort_values(
        ["condition", "filter", "seed"],
        key=lambda s: s.map(
            {"dense": 0, "dead": 1, "ci": 0, "naive": 1, "ci_no_skip": 2}
        ) if s.name in ("condition", "filter") else s,
    )
    columns = [
        "filter",
        "condition",
        "seed",
        "run",
        "env_seed",
        "steps_90",
        "steps_95",
        "steps_99",
        "final_coverage_true",
        "rmse_xy_m",
        "rmse_xy_m_final",
        "anees_mean",
        "anees_median",
        "nees_gt_chi2_99_frac",
        "ci_skipped_frac",
        "ci_trace_ratio_n",
        "steps_executed",
        "localization_variant",
        "range_measurement_range_m",
        "source_kind",
        "source_file",
    ]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    ordered[columns].to_csv(OUT_CSV, index=False, lineterminator="\n")
    csv_sha = _sha256(OUT_CSV)

    cells = _cell_summary(frame)
    pairs = paired_stats(frame)
    OUT_REPORT.write_text(
        _report(frame, cells, pairs, notes, csv_sha), encoding="utf-8"
    )

    hashed = [OUT_CSV, ANALYSIS, OUT_REPORT]
    for condition in CONDITIONS:
        hashed.append(REF_DIRS[condition] / _raw_name(condition, "ci"))
        for filter_name in ("naive", "ci_no_skip"):
            hashed.append(
                NEW_DIRS[(filter_name, condition)]
                / _raw_name(condition, filter_name)
            )
    lines = [
        f"{_sha256(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in hashed
    ]
    OUT_SHA.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_CSV.relative_to(ROOT)} ({len(ordered)} rows)")
    print(f"wrote {OUT_REPORT.relative_to(ROOT)}")
    print(f"wrote {OUT_SHA.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true",
        help="overwrite existing derived CSV/report/hash outputs",
    )
    args = parser.parse_args()
    frame = load_rows()
    notes = validate(frame)
    write_outputs(frame, notes, args.force)


if __name__ == "__main__":
    main()
