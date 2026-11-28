# CI filter ablation: skip, no-skip, and naive

- Table: `results/summary/ablation_ci_filter.csv`
- Rows: **180** (3 filters x dense/dead x 30 seeds)
- New simulation runs: **120** (naive and `ci_no_skip`); the 60 `ci` rows are the existing `controls_dense`/`controls_dead` reference rows.
- SHA256 of the table: `a24cec3ebf2fa3aa28c31404d8a08054d4b42762bf63bde89629895153a53c45`
- Run source: `results/localization/filter_ablation/` (new) and `results/localization/campaign/controls_{dense,dead}/` (reference).
- Batch: 6 workers, `--no-traces`, bias policy, epsilon 1%, 5 m range, seeds 0-29.

## Filter semantics

- `ci` (default): scalar covariance-intersection search; apply the best weight only when it reduces `trace(P)`, otherwise skip.
- `ci_no_skip`: same CI search, but apply the best finite weight even when `best_trace >= prior_trace`.
- `naive`: standard Joseph update with measurement variance `sigma_range**2` only; the neighbor pose is treated as known, no CI search, every finite update is applied.
- The default path is unchanged: `--filter ci` with `--localization-variant ci` is CI+skip; `--localization-variant inflation` remains the A path.

## Cell summary

| condition | filter | n | reached 90 | median t90 | median t95 | reached 99 | median final cov | median RMSE (m) | median ANEES | median accepted updates | median skip frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | ci | 30 | 30/30 | 3496.0 | 4924.0 | 25/30 | 99.22% | 6.232 | 2.641 | 30.0 | 0.9965 |
| dense | naive | 30 | 24/30 | 3955.0 | 9658.0 | 1/30 | 95.15% | 7.716 | 14577.065 | 0.0 | 0.0000 |
| dense | ci_no_skip | 30 | 25/30 | 3990.0 | 9044.0 | 1/30 | 95.13% | 14.021 | 0.068 | 9413.0 | 0.0000 |
| dead | ci | 30 | 30/30 | 3546.0 | 4829.5 | 20/30 | 99.16% | 6.152 | 2.692 | 0.0 | 0.0000 |
| dead | naive | 30 | 30/30 | 3546.0 | 4829.5 | 20/30 | 99.16% | 6.152 | 2.692 | 0.0 | 0.0000 |
| dead | ci_no_skip | 30 | 30/30 | 3546.0 | 4829.5 | 20/30 | 99.16% | 6.152 | 2.692 | 0.0 | 0.0000 |

## Paired changes

Deltas are `left - right`, paired by seed. The CI is a 10,000-sample bootstrap 95% interval for the median delta; the p-value is a two-sided Wilcoxon signed-rank test. These are exploratory mechanism checks, not a new pre-registered hypothesis family.

| condition | contrast | metric | n | median delta | bootstrap 95% CI | Wilcoxon p | lower/higher/tied |
|---|---|---|---:|---:|---|---:|---:|
| dense | naive - ci | steps_90 | 30 | 393.0000 | [146.5000, 995.0000] | 0.0007979 | 8/22/0 |
| dense | naive - ci | final_coverage_true | 30 | -4.2105 | [-6.1895, -1.8368] | 5.588e-09 | 29/1/0 |
| dense | naive - ci | rmse_xy_m | 30 | 1.7318 | [-0.3850, 2.8030] | 0.002367 | 12/18/0 |
| dense | naive - ci | anees_mean | 30 | 14574.5467 | [6914.9111, 51677.8987] | 1.863e-09 | 0/30/0 |
| dense | naive - ci | ci_trace_ratio_n | 30 | -30.0000 | [-34.0000, -27.0000] | 1.726e-06 | 30/0/0 |
| dense | naive - ci | ci_skipped_frac | 30 | -0.9965 | [-0.9968, -0.9959] | 1.863e-09 | 30/0/0 |
| dense | ci_no_skip - ci | steps_90 | 30 | 375.0000 | [206.5000, 908.0000] | 0.0005925 | 6/24/0 |
| dense | ci_no_skip - ci | final_coverage_true | 30 | -4.1526 | [-6.4579, -2.5632] | 1.863e-08 | 28/2/0 |
| dense | ci_no_skip - ci | rmse_xy_m | 30 | 7.6748 | [5.0681, 12.3812] | 1.304e-08 | 1/29/0 |
| dense | ci_no_skip - ci | anees_mean | 30 | -2.3771 | [-2.6324, -2.1955] | 0.01366 | 26/4/0 |
| dense | ci_no_skip - ci | ci_trace_ratio_n | 30 | 9367.5000 | [8354.0000, 10052.0000] | 1.863e-09 | 0/30/0 |
| dense | ci_no_skip - ci | ci_skipped_frac | 30 | -0.9962 | [-0.9968, -0.9956] | 1.863e-09 | 30/0/0 |
| dense | naive - ci_no_skip | steps_90 | 30 | 29.5000 | [-599.5000, 525.0000] | 0.9677 | 15/15/0 |
| dense | naive - ci_no_skip | final_coverage_true | 30 | 1.0579 | [-1.7105, 2.8105] | 0.7 | 12/18/0 |
| dense | naive - ci_no_skip | rmse_xy_m | 30 | -5.3334 | [-10.6441, -2.3189] | 7.057e-05 | 25/5/0 |
| dense | naive - ci_no_skip | anees_mean | 30 | 14576.9678 | [4684.0017, 51680.2251] | 2.762e-06 | 1/29/0 |
| dense | naive - ci_no_skip | ci_trace_ratio_n | 30 | -9413.0000 | [-10078.5000, -8384.0000] | 1.863e-09 | 30/0/0 |
| dense | naive - ci_no_skip | ci_skipped_frac | 30 | 0.0000 | [0.0000, 0.0000] | 0.04311 | 5/0/25 |
| dead | naive - ci | steps_90 | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci | final_coverage_true | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci | rmse_xy_m | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci | anees_mean | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci | ci_trace_ratio_n | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci | ci_skipped_frac | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | ci_no_skip - ci | steps_90 | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | ci_no_skip - ci | final_coverage_true | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | ci_no_skip - ci | rmse_xy_m | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | ci_no_skip - ci | anees_mean | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | ci_no_skip - ci | ci_trace_ratio_n | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | ci_no_skip - ci | ci_skipped_frac | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci_no_skip | steps_90 | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci_no_skip | final_coverage_true | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci_no_skip | rmse_xy_m | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci_no_skip | anees_mean | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci_no_skip | ci_trace_ratio_n | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |
| dead | naive - ci_no_skip | ci_skipped_frac | 30 | 0.0000 | [0.0000, 0.0000] | 1 | 0/0/30 |

## Key reading

- The dead cell is a negative control: no range update reaches the filter, so `naive` and `ci_no_skip` reproduce the `ci` reference exactly on every core metric.
- In dense, `ci_no_skip` removes the skip gate entirely; the accepted-update count and skip-fraction rows quantify that change.
- The `naive - ci_no_skip` contrast isolates the CI weighting from the skip decision, because both variants accept every finite update.
- **dense, naive - ci**: median t90 +393.0 steps [+146.5, +995.0], final coverage -4.211 pp [-6.189, -1.837], RMSE +1.732 m [-0.385, +2.803].
- **dense, ci_no_skip - ci**: median t90 +375.0 steps [+206.5, +908.0], final coverage -4.153 pp [-6.458, -2.563], RMSE +7.675 m [+5.068, +12.381].
- **dead, naive - ci**: median t90 +0.0 steps [+0.0, +0.0], final coverage +0.000 pp [+0.000, +0.000], RMSE +0.000 m [+0.000, +0.000].
- **dead, ci_no_skip - ci**: median t90 +0.0 steps [+0.0, +0.0], final coverage +0.000 pp [+0.000, +0.000], RMSE +0.000 m [+0.000, +0.000].

## Validation

- dense/ci: n=30, seeds 0-29, variant(s)=['ci']
- dense/naive: n=30, seeds 0-29, variant(s)=['inflation']
- dense/ci_no_skip: n=30, seeds 0-29, variant(s)=['ci']
- dead/ci: n=30, seeds 0-29, variant(s)=['ci']
- dead/naive: n=30, seeds 0-29, variant(s)=['inflation']
- dead/ci_no_skip: n=30, seeds 0-29, variant(s)=['ci']
- dead negative control: naive and ci_no_skip are exactly equal to ci
- ci_no_skip: 5/60 runs drop some updates for non-finite trace or degenerate geometry (max fraction 0.405571); no update is dropped by the trace test
- mechanism: dense ci skip fraction 0.974881-0.998897; ci_no_skip skip fraction is 0
- The default CI path was regression-checked before the batch: one dense Chao-U@bias seed 0 run with `--filter ci` produced `steps_90=3583`, `final_coverage_true=99.05263157894737`, `rmse_xy_m=7.314245039462761`, `ci_skipped_frac=0.9968145869947276`, and `ci_trace_ratio_n=29`; every non-timing field was identical to the existing `controls_dense` seed 0 row.
- `tests/test_ekf.py` includes explicit checks that default `ci` is unchanged, `ci_no_skip` bypasses the trace gate, and `naive` is independent of the nominal variant.

## Reproduction

```
python scripts/campaign/run_cells.py --batch filter_ablation --no-traces
python analysis/filter_ablation.py --force
```

## Status

The campaign raw data are not modified; all writes are confined to `results/localization/filter_ablation/`, `results/summary/ablation_ci_filter.csv` and its report.
