# Frontier exploration in UAV swarms under pose drift

Code and data for the paper *Frontier Exploration in UAV Swarms under Pose
Drift: Visit-Memory Errors, Revisit Persistence, and Collective Stopping*
(A. Benmessaoud, N. A. Nouri, B. Mostefai, University of Djelfa).

A fleet of six UAVs covers a 100 x 100 m area with 5 % obstacles. Each agent
localizes with an extended Kalman filter (odometry drift of 0.5-3 % of the
distance travelled, range measurements to neighbours fused by covariance
intersection) and books every visit at its estimated position. The
simulations compare nearest-frontier exploration with revisit-persistent
rules (Chao-U, pending-only, least-visited greedy, Frontier-Revisit) and
evaluate a stopping rule based on the Chao estimate of remaining revisit
work.

## Repository layout

```
config.py, env.py, metrics.py   protocol constants, grid environment, coverage metrics
configs/localization.yaml       calibrated noise parameters
estimators/                     EKF and range updates (ekf.py), Chao estimate (richness.py)
policies/                       Frontier family, Chao-U, Least-Visited Greedy
experiments/                    episode runners
    localization.py             one episode with EKF localization
    run_baseline.py             one campaign cell (methods x seeds), resumable CSV output
    run_jaccard_maps.py         batch that saves final belief/true visit maps
    run_mechanism_trace.py      replays with frontier-fallback logging
    localization_calibration.py Monte Carlo calibration of the odometry noise
scripts/
    campaign/cells.py           registry of every simulation cell behind results/
    campaign/run_cells.py       runs cells by name or by batch
    followup/batches.py         registry of the follow-up batches
    followup/run_batch.py       runs a follow-up batch
    followup/analyze.py         tables of the follow-up batches
    aggregate/                  aggregate tables of the main campaign
    figures/                    figures of the paper
    check_data.py               verifies results/ against SHA256SUMS.txt
analysis/                       statistics of the main campaign and diagnostics
results/                        per-run data and derived tables (see docs/data.md)
figures/                        figures as used in the paper (PDF)
docs/                           analysis plan, simulation model, data description
tests/                          unit and regression tests
```

## Installation

Python 3.10 or later (the campaign was run with Python 3.14.0).

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux, macOS
pip install -r requirements.txt
```

No GPU is needed. All commands below are run from the repository root.

## Quick check (about one minute)

```
python -m pytest -q tests
python scripts/check_data.py
python scripts/campaign/run_cells.py --cell main_B_dense --dry-run
```

The tests cover the estimator, the EKF and range updates, the information
model (no policy reads global ground truth), seed pairing, the threshold
convention, and the correspondence between the cell registry and the
shipped CSV files.

## Reproducing the results

Three levels, from fastest to slowest:

1. **Tables from the shipped per-run data** (minutes). The statistics of the
   paper are recomputed from `results/` without any simulation, for example

       python analysis/summary_tables.py
       python analysis/campaign_stop_table.py
       python analysis/k_sensitivity.py
       python scripts/followup/analyze.py --all

2. **Figures** (minutes).

       python scripts/figures/fig_mechanism.py          # fig0_mechanism.pdf
       python scripts/figures/build_figures.py          # fig1-fig6 (paper: fig1, fig2, fig3, fig5)
       python scripts/figures/fig_ledger_maps.py        # fig_ledger_maps.pdf
       python scripts/figures/build_family_figure.py    # fig7_family.pdf
       python scripts/figures/fig_pareto.py             # fig8_pareto.pdf
       python scripts/figures/fig_stopping.py           # fig9_stopping.pdf
       python scripts/figures/fig_environments.py       # fig10_envs.pdf

3. **Simulations** (hours). Every per-run CSV in `results/` is produced by a
   named cell:

       python scripts/campaign/run_cells.py --list
       python scripts/campaign/run_cells.py --batch main --workers 4
       python scripts/followup/run_batch.py --batch fix_calibrated --workers 4

   A 10 000-step run takes about 30-100 s on one core depending on the
   machine; the main campaign (720 runs) takes about 5 h with 4 workers.
   Cells are resumable. Runs are deterministic for a given seed.

`REPRODUCE.md` maps every table and figure of the paper to its data and
command. `docs/data.md` describes the data, `docs/simulation.md` the model
and the conventions, and `docs/analysis_plan.md` the analysis plan fixed
before the confirmatory statistics were computed.

## Data not in this repository

The per-step traces of the campaign (about 40 GB) are not included. They are
regenerated by the cells above; the trace-based tables and figure series are
shipped in aggregated form.

## Citation

See `CITATION.cff`.

## License

Code: MIT (`LICENSE`). Data in `results/` and figures in `figures/`:
CC BY 4.0.
