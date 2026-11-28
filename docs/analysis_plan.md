# Analysis plan

This file reproduces, in English, the two analysis plans that were fixed
before the corresponding statistics were computed. The wording of the
original plans is kept; file names are updated to the layout of this
repository.

## 1. Confirmatory block, seeds 30-59

Fixed on 2026-10-31, before any run of seeds 30-59 was started.

Evaluation criteria:

- t90: one-sided upper 95 % bound of the paired ratio Chao-U@bias / Frontier
  must be <= 1.10.
- t95 and final coverage: two-sided Wilcoxon signed-rank test, Holm correction.
- Reaching 99 %: McNemar test, Holm correction.
- Perfect localization: descriptive only (no formal test).

Rules:

- No analysis of the 30-59 results before the full run is complete.
- Fixed parameters: epsilon = 1 %, V2 obstacle rule, CI range update, 5 m range
  sensor, seeds 30-59, hyperbolic decision rule.

## 2. Threshold-free metrics (H1-H4)

Created on 2026-11-04T02:27:03+01:00, before metrics M1, M2 and M3 were
computed. No new run was allowed; the metrics are computed from existing
traces and series only.

Campaign: main_B, epsilon = 1 %, Chao-U@bias_cap vs Frontier, seeds 0-29.
The same rules were later applied, descriptively, to Chao-U@bias.

### Common definitions

- Policies: `Chao-U` is `Chao-U@bias_cap`; the other policy is `Frontier`.
- EKF conditions: `dense`, `sparse`, `dead`. The `perfect` condition is used
  for H2 only.
- Seed: run index 0-29, environment seed = 1000 x seed. Pairing by seed is
  pairing by environment seed.
- Coverage per step: column `coverage_true` of the per-step traces, in
  percentage points (0-100). The scalar `final_coverage_true` of the run CSVs
  is not used as a time series.
- AUC: trapezoidal integral of C_true(t) over [0, T] with C(0) = 0, divided by
  T. Unit: percentage points.
- RMSE(t) = sqrt(mean_i err_xy_i(t)^2) over the agents at step t.
- Regret values are not clipped; negative values are kept.

### H1 - AUC of coverage

Direction: AUC(Chao-U) > AUC(Frontier) for a given condition and horizon.
Family: 6 tests (3 conditions x horizons T = 6000 and T = 10000).
Test: two-sided Wilcoxon signed-rank, paired by seed. Correction: Holm over 6.
Output: `results/metrics/auc_coverage.csv`, one row per (policy, condition, T,
seed), 360 rows.

### H2 - Drift regret

regret(policy, condition, seed) = (1/T) x integral over [0, T] of
[C_perfect(t) - C_drift(t)] dt, with T = 10000 and condition in {dense,
sparse, dead}.

Pairing: (seed, policy) -> perfect(seed, policy) vs drift(seed, policy): same
seed, same policy, different condition; no pairing across policies. When a
perfect run reaches 100 % coverage and stops, C_perfect(t) = 100 is extended
to T = 10000.

Direction: regret(Frontier) > regret(Chao-U). Family: 3 tests (3 EKF
conditions, T = 10000). Test: two-sided Wilcoxon signed-rank, paired by seed.
Correction: Holm over 3. Output: `results/metrics/drift_regret.csv`, one row
per (policy, condition, seed), 180 rows.

### H3 - Coverage versus RMSE (Pareto)

Descriptive only, no statistical test. Data: coverage_true and RMSE at
t = 2000, 4000, 6000 and 10000 for the 3 EKF conditions, 2 policies and 30
seeds. Output: `results/metrics/pareto_coverage_rmse.csv`, 720 rows. Pareto
dominance is a visual fact, not an inferential claim; no p-value is produced.

### H4 - Jaccard index between believed and true visited cells

Status when the plan was written: not testable, because the final belief and
true visit maps were not serialized. Rule fixed for the case where maps become
available:

- H4a: J(Chao-U) > 0.5 (3 conditions, 3 tests)
- H4b: J(Chao-U) > J(Frontier) (3 conditions, 3 tests)
- Total: 6 tests, Holm over 6.

H4a is a two-sided Wilcoxon signed-rank test against 0.5; H4b is a two-sided
Wilcoxon signed-rank test paired by seed. The maps were serialized later by
`experiments/run_jaccard_maps.py` and the rule is applied by
`analysis/h4_jaccard_tests.py`.

### Families

- H1: Holm over 6 tests. H2: Holm over 3 tests. H4: Holm over 6 tests.
  H3: no test.
- Families are corrected separately; there is no global correction across
  H1, H2 and H4.
