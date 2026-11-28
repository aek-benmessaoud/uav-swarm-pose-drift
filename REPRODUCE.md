# From the paper to the code

Each entry gives the data behind a table or figure, the command that
recomputes it from the shipped data, and the cells or batches that
regenerate the data from scratch. Commands are run from the repository root.
Cells are listed by `python scripts/campaign/run_cells.py --list` and
follow-up batches by `python scripts/followup/run_batch.py --list`.

## Experimental protocol

| Item | Data | Command | Simulation |
|---|---|---|---|
| Campaign accounting (Table "campaign") | all of `results/` | | `run_cells.py --all`, `run_batch.py --batch ...` |
| Noise calibration (Appendix, parameter values) | `configs/localization.yaml` | `python experiments/localization_calibration.py` | |
| Analysis plan | `docs/analysis_plan.md` | | |

## Results

| Section / item | Data | Command | Simulation |
|---|---|---|---|
| Mechanism schematic (introduction), `fig0_mechanism.pdf` | none (illustrative) | `python scripts/figures/fig_mechanism.py` | none |
| Perfect-localization control | `results/summary/perfect_localization.csv` | `python analysis/summary_tables.py` | batches `main`, `confirmatory`, `revisit_family` |
| Pre-specified families F1-F3, ANEES, non-inferiority (main campaign) | `results/localization/campaign/{main_B,sensitivity_*,v1_ablation,a_optimistic}` | `python analysis/campaign_stop_table.py` | batch `main` |
| Localization trade-off, `fig1_coverage_vs_time.pdf` | `results/figure_cache/series.npz` | `python scripts/figures/build_figures.py` | batches `main`, `confirmatory`, `revisit_family` (traces) |
| Belief gap table | `results/diagnostics/belief_gap/` | `python analysis/belief_gap.py` (needs traces) | batch `revisit_family`, `experiments/run_jaccard_maps.py` |
| Equal-time analysis, `fig5_rmse.pdf` | `results/diagnostics/mobility_mechanism/`, `results/figure_cache/series.npz` | `python analysis/mobility_mechanism.py` (needs traces), `build_figures.py` | batches `main`, `confirmatory`, `revisit_family` |
| Frontier fallback mechanism | `results/analysis/frontier_mechanism/` | `python experiments/run_mechanism_trace.py`, then `python analysis/frontier_mechanism.py` | replays |
| Oracle table (Frontier-TrueKnown) | `results/diagnostics/oracle_trueknown_*/` | `python analysis/oracle_trueknown.py --dest oracle_trueknown_0_29` (and `_30_59`) | batch `oracle` |
| Visit-ledger table, `fig3_belief_vs_true.pdf`, `fig_ledger_maps.pdf` | `results/diagnostics/ledger/`, `results/figure_cache/series.npz` | `python analysis/ledger_diagnostics.py`, `build_figures.py`, `python scripts/figures/fig_ledger_maps.py` | batch `ledger` |
| Ledger-repair oracle | `results/followup/ledger_repair/runs.csv` | `python scripts/followup/analyze.py ledger_repair` | follow-up `ledger_repair` |
| H1 and H2 tables (AUC, drift regret) | `results/metrics/`, `results/summary/h1_h2/` | `python analysis/h1_h2_blocks.py` (needs traces); tests only: `python analysis/h1_h2_tests.py --help` | batches `main`, `confirmatory`, `revisit_family` |
| Threshold-regime table, `fig2_speed_completeness.pdf` | `results/summary/ekf_conditions.csv`, `coverage_ceilings.csv` | `python analysis/summary_tables.py`, `build_figures.py` | as above |
| McNemar table (reaching 99 %) | `results/summary/mcnemar_reach99.csv`, `results/metrics/coverage_99_bias.csv` | `python analysis/summary_tables.py`, `python analysis/coverage_99.py` | as above |
| Threshold sweep of the main campaign | `results/localization/campaign/aggregated/` | `python scripts/aggregate/campaign_tables.py`, `python analysis/threshold_crossover.py` | batch `main` |
| Robustness to epsilon, revisit-family table, `fig7_family.pdf` | campaign CSVs, `results/figure_cache/family_table.csv` | `python scripts/figures/build_family_figure.py` | batch `revisit_family` |
| K sensitivity table | `results/k_sensitivity/` | `python analysis/k_sensitivity.py` | batch `k_sweep` |
| Stronger baselines, 60 seeds | `results/followup/{family_extension,frontier_baselines}/` | `python scripts/followup/analyze.py reproduction family_extension frontier_baselines` | follow-up `reproduction`, `signal_sampling`, `family_extension`, `frontier_baselines`; Frontier-Utility cells: batch `frontier_utility` |
| Stopping table, `fig9_stopping.pdf` | `results/followup/signal_extension/`, `results/followup/stopping/stop_per_run.csv` | `python scripts/followup/analyze.py signal_extension stopping`, `python scripts/figures/fig_stopping.py` | follow-up `signal_sampling`, `signal_extension` |
| Matched-time stopping table | `results/followup/stopping/matched_time.csv` | `python scripts/followup/analyze.py stopping` | as above |
| Decision cost | `results/followup/signal_sampling/cost_summary.csv` | `python scripts/followup/analyze.py signal_sampling` | follow-up `signal_sampling` |
| Position-fix table, `fig8_pareto.pdf` | `results/followup/{fix_calibrated,frontier_revisit_fix,fix_scale_sweep,frontier_ua}/` | `python scripts/followup/analyze.py fix_calibrated frontier_revisit_fix fix_scale_sweep frontier_ua`, `python scripts/figures/fig_pareto.py` | follow-up batches of the same names, `fix_uncalibrated` |
| Heading-bias table | `results/followup/heading_bias_k1/`, `heading_bias_k4/` | `python scripts/followup/analyze.py heading_bias_k1 heading_bias_k4` | follow-up batches of the same names |
| Rendezvous pilot | `results/followup/rendezvous_pilot/pilot.csv` | | follow-up `rendezvous_pilot` |
| Other environments table, `fig10_envs.pdf` | `results/followup/environments/` | `python scripts/followup/analyze.py environments`, `python scripts/figures/fig_environments.py` | follow-up `environments` |

## Appendix

| Item | Data | Command | Simulation |
|---|---|---|---|
| Filter ablation (CI with skip, without skip, naive) | `results/summary/ablation_ci_filter.csv` | `python analysis/filter_ablation.py --force` | batch `filter_ablation` |
| Naive fusion, dense | `results/summary/naive_fusion_dense.csv` | `python analysis/summary_tables.py` | batch `filter_ablation` |
| CI update accounting | `results/diagnostics/ci_updates/` | `python analysis/ci_updates.py` (needs traces) | batch `revisit_family` |
| Jaccard belief-truth alignment (H4) | `results/metrics/jaccard_final_b6_bias.csv`, `h4_bias_tests.csv` | `python analysis/h4_jaccard_tests.py` | `python experiments/run_jaccard_maps.py` |
| ANEES by epsilon | `results/summary/anees_by_epsilon.csv` | `python analysis/summary_tables.py` | batches `main`, `revisit_family` |
| Frontier-Utility vs Frontier | `results/summary/frontier_utility_vs_frontier.csv` | `python analysis/summary_tables.py` | batch `frontier_utility` |
| RMSE at t90 (TOST) | `results/localization/campaign/aggregated/rmse_at_t90_t95_per_run.csv` | `python scripts/aggregate/rmse_tables.py` (needs traces), `python analysis/tost_rmse.py` | batch `main` |

## Reproduction checks performed on this repository

- The simulator in this repository reproduces the follow-up runs bit for bit
  on the same platform (all 74 to 92 output fields of a run identical,
  signals included), for the main conditions, the position fix, the heading
  bias, the cluttered environments and the floor plan.
- A cell of the main campaign re-run with this code gives the same
  trajectory as the archived CSV row (identical coverage, fusion events, map
  hash and CI update counts); `steps_*` differ by exactly one macro-step
  because of the threshold convention described in `docs/simulation.md`,
  and floating-point summaries differ by about 1e-14 between Windows and
  Linux builds of NumPy.
- `scripts/followup/analyze.py --all` reproduces the 26 follow-up tables from
  the shipped `runs.jsonl` and signals, and
  `scripts/aggregate/campaign_tables.py` reproduces the 11 aggregate tables
  of the main campaign.
