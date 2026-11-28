# Data shipped in `results/`

All files are plain CSV, JSON lines (optionally gzip-compressed) or NumPy
`.npz`. `results/SHA256SUMS.txt` lists the checksum of every file; check it
with `python scripts/check_data.py`.

The per-step traces written by the runner (about 28 MB per run, about 40 GB
in total) are not shipped. Everything that depends on them is shipped in
aggregated form (`results/figure_cache/series.npz`, the RMSE series and the
tables under `results/diagnostics/`), and the traces can be regenerated with
`scripts/campaign/run_cells.py`.

## Per-run campaign CSVs

One row per run; the columns are defined in `experiments/_runner.py`
(`RAW_CSV_FIELDS`, `LOCALIZATION_FIELDS`). The file name encodes the cell:

    raw_comm_limited@<loc>@eps<e>pct_<rule>[@filter-<f>][@range5m][@K<k>]__<method>[@<variant>].csv

| Folder | Content | Seeds |
|---|---|---|
| `localization/campaign/main_B` | main campaign, Frontier and Chao-U@bias_cap, 4 conditions | 0-29 |
| `localization/campaign/sensitivity_0p5`, `sensitivity_3` | epsilon 0.5 % and 3 %; also Chao-U@bias, pending, greedy | 0-29 |
| `localization/campaign/v1_ablation`, `a_optimistic` | V1 obstacle rule; variance-inflation control | 0-29 |
| `localization/campaign/p30_*` | confirmatory block (Frontier, bias, bias_cap) | 30-59 |
| `localization/campaign/controls_*` | Chao-U@bias, pending-only, greedy (and Frontier for sparse/perfect) | 0-29 |
| `localization/campaign/ablation_p30/*` | pending-only and greedy, dense and dead | 30-59 |
| `localization/campaign/maps_bias` | final belief and true visit maps of the Jaccard batch | 0-29 |
| `localization/campaign/aggregated` | tables of the main campaign | |
| `localization/eps3_family/ekf_*` | epsilon 3 %: pending-only, greedy; sparse re-run of bias, bias_cap, Frontier | 0-29 |
| `localization/frontier_utility/ekf_*` | Frontier-Utility, epsilon 1 % and 3 % | 0-29 |
| `localization/filter_ablation/*` | filter ablation (naive, CI without skip) | 0-29 |
| `localization/rmse_series` | fleet RMSE per step (main_B traces) | 0-29 |
| `k_sensitivity/raw/K*` | Chao-U@bias with K = 0.1, 0.25, 1, 2 | 30-59 |
| `diagnostics/oracle_trueknown_*` | Frontier-TrueKnown oracle | 0-29, 30-59 |
| `diagnostics/ledger/raw`, `maps` | visit-ledger diagnostic runs and their final maps | 0-9 |
| `diagnostics/jaccard/raw` | Jaccard batch (Chao-U@bias, Frontier) | 0-29 |

Every one of these files is produced by a cell of
`scripts/campaign/cells.py`; `tests/test_cells.py` checks the
correspondence in both directions.

## Derived tables

| Folder | Producer |
|---|---|
| `metrics/` | `analysis/coverage_metrics.py`, `h1_h2_tests.py`, `coverage_99.py`, `h4_jaccard_tests.py` |
| `summary/` | `analysis/summary_tables.py`, `filter_ablation.py`, `h1_h2_blocks.py` |
| `k_sensitivity/` | `analysis/k_sensitivity.py` |
| `diagnostics/ci_updates`, `belief_gap`, `mobility_mechanism` | `analysis/ci_updates.py`, `belief_gap.py`, `mobility_mechanism.py` (from traces) |
| `diagnostics/ledger/` | `analysis/ledger_diagnostics.py` |
| `diagnostics/oracle_trueknown_*/compare_with_baseline.csv` | `analysis/oracle_trueknown.py` |
| `controls/` | tables of the Chao-U@bias analyses (per-run summaries, paired tests) |
| `figure_cache/` | per-step series used by figures 1, 3 and 5; family table |

## Follow-up batches (`followup/`)

Exploratory batches run after the analysis plan, with the same code. Each
folder holds `runs.jsonl` (one JSON line per run, all scalar outputs of
`run_localization_episode` plus the labels `policy`, `cond` or `env`, `seed`)
and the tables written by `scripts/followup/analyze.py`.

| Folder | Runs | Content |
|---|---|---|
| `reproduction` | 180 | re-run of the main cells (Chao-U@bias, Frontier), mobility |
| `ledger_repair` | 45 | Frontier-LedgerRepair oracle |
| `signal_sampling` | 120 | decision cost; stopping signals sampled every 50 steps |
| `family_extension` | 300 | pending-only and greedy, seeds 10-59 |
| `signal_extension` | 270 | stopping signals, seeds 10-29; Frontier-Revisit 0-29 |
| `fix_uncalibrated` | 180 | scan-to-map position fix, r = 1 |
| `fix_calibrated` | 180 | position fix, r = 8 |
| `frontier_baselines` | 180 | Frontier-Revisit, Frontier-Utility |
| `frontier_revisit_fix` | 90 | Frontier-Revisit with the fix |
| `frontier_ua` | 90 | Frontier-UA with the fix |
| `fix_scale_sweep` | 75 | r = 1, 2, 4, 8, 16 on held-out seeds 60-64 |
| `heading_bias_k1`, `heading_bias_k4` | 120 + 120 | constant heading bias, with and without fix |
| `environments` | 240 | 20 % obstacles (6 and 12 agents), indoor floor plan |
| `stopping` | | collective stopping rules on the logged signals (offline) |
| `fix_pilots` | 80 | pilots of the position fix (see below) |
| `rendezvous_pilot` | 20 | uncertainty-triggered rendezvous |

`signals.jsonl.gz` holds one line per agent and sampled macro-step:
`coverage_true`, `true_uncovered`, `n_known`, `u_pending`, `F1`, `F2`,
`u_chao_raw`.

Pilots of the position fix (`fix_pilots`): `pilot1.csv` compares no fix and
the default fix parameters (seeds 0-4, dense); `pilotB.csv` and `pilotC.csv`
are two intermediate parameter settings explored before the final one, whose
exact parameters were not recorded; `fix_scale_pilot.csv` compares r = 3 and
r = 8 (regenerated by `run_batch.py --batch fix_scale_pilot`).

## Confirmatory epsilon = 3 % block (seeds 30-59)

`results/localization/campaign/confirmatory_eps3/` holds the confirmatory
repetition of the epsilon = 3 % cells on seeds 30-59 (Frontier,
Chao-U@bias_cap and Chao-U@bias; 3 conditions x 3 methods x 30 runs). The
per-run CSVs of the original confirmatory block were not kept, so this block
was regenerated with the released code; its rows carry
`threshold_convention=first_macro_step_v6`. Seeds 0-29 of the same cells are
in `sensitivity_3/`. Regenerate with

    python scripts/campaign/run_cells.py --cell confirmatory_eps3_dense \
        --cell confirmatory_eps3_sparse --cell confirmatory_eps3_dead
