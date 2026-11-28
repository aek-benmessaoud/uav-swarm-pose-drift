# Simulation model and conventions

## World and fleet

- 100 x 100 grid of 1 m cells, 5 % randomly placed obstacles (9 500
  traversable cells), 6 agents, sensing radius 5 cells, 10 000 macro-steps.
- Information model `comm_limited`: each agent keeps its own visit counts,
  seen mask and obstacle map. Two agents within 5 cells fuse their maps
  (visits: element-wise maximum; seen and obstacle masks: union, or latest
  observation for the V2 obstacle rule). No global map is ever given to a
  policy (`tests/test_no_global_leak.py`).
- Policies decide on the agent's estimated cell. The true pose moves with the
  commanded step plus odometry noise; the agent books its visit at the
  estimated pose (the visit ledger).

## Localization

- Holonomic planar EKF per agent (`estimators/ekf.py`), state (x, y, heading).
- Odometry noise calibrated so that the radial dead-reckoning error after
  100 m equals epsilon x 100 m (`experiments/localization_calibration.py`):

  | epsilon | sigma_p (m per step, per axis) | sigma_psi (rad per step) |
  |---|---|---|
  | 0.5 % | 0.025 | 0.000593 |
  | 1 % | 0.05 | 0.001216 |
  | 3 % | 0.15 | 0.003840 |

- Range measurements between agents within 5 m, sigma = 0.10 m.
  Conditions: `dense` (update at every macro-step), `sparse` (every 10th
  macro-step), `dead` (no range update, dead reckoning only), `perfect`
  (no noise, exact pose).
- Range-update filters: covariance intersection with skip (`ci`, the filter of
  the paper), CI without skip (`ci_no_skip`), naive update that ignores the
  neighbour covariance (`naive`), and the variance-inflation control
  (`inflation`, negative control A).
- Initial pose covariance: 1e-4 m^2 per axis, 1e-4 rad^2 in heading.
- All values are read from `configs/localization.yaml` by `config.py`.

## Policies

| Name | Rule |
|---|---|
| Frontier | breadth-first search to the nearest believed-unvisited cell; random valid move when none is reachable |
| Frontier-Revisit | Frontier, with the random move replaced by a step to the least-visited known neighbour |
| Frontier-Utility | frontier weighted by component size / (distance + 1) |
| Frontier-UA | Frontier while tr(P_xy) <= 25 m^2, revisits otherwise |
| Least-Visited Greedy | always steps to the least-visited known neighbour |
| Chao-U | explores with probability alpha = U_norm / (U_norm + K), K = 0.5, otherwise steps to the least-visited known neighbour |

Chao-U variants: `bias` (unbounded estimate, the estimator of the paper),
`bias_cap` (estimate capped at the pending cells; main campaign), `pending`
(U = number of pending cells, no (F1, F2) signal). Oracle ablations used as
diagnostics: Frontier-TrueMap, Frontier-TrueKnown, Frontier-LedgerRepair
(`policies/frontier.py`).

Optional mechanisms of `run_localization_episode`: scan-to-map position fix
(`map_match`), uncertainty-triggered rendezvous (`rendezvous`), constant
heading bias of kappa random-walk standard deviations at 4 000 steps
(`heading_bias`), signal sampling for the stopping analysis
(`sample_signal_every`).

## Seeds

- Environment seed of run r: 1000 r (`utils/seed_manager.py`).
- Policy RNG of agent i: 1000 x environment seed + i + 1.
- Motion noise: `SeedSequence([env_seed, 23, agent, macro_step])`; range
  noise: `SeedSequence([env_seed, 31, macro_step, i, j])`; initial pose:
  `SeedSequence([env_seed, 11, agent])`. Noise is therefore identical across
  policies for the same seed.
- Collision arbitration uses the environment RNG, whose consumption depends on
  the policy, so it is not paired across policies.

## Collisions

When several moving agents claim the same true cell, one random winner moves
and the others are blocked. An agent that stays in place is not protected, so
true trajectories can share a cell. Measured co-occupation (epsilon = 1 %,
30 seeds): Frontier 0.72-0.75 % of macro-steps, Chao-U 0.06-0.07 %.

## Threshold convention

`coverage_history[0]` is the initial state and `coverage_history[k]` the true
coverage after macro-step k; `steps_to_threshold` returns the first
macro-step at which a threshold is reached. Rows written with this
convention carry `threshold_convention = first_macro_step_v6`. CSV files of
the main campaign written before this convention was fixed have no such
column and report `steps_90/95/99` one macro-step lower; re-running those
cells with this code reproduces the same trajectories (identical coverage,
fusion events, map hash and CI counts) with `steps_*` larger by exactly one.
The difference (at most 1 step, < 0.05 % of t90) does not affect any reported
inference; reaching 99 %, AUC and drift regret do not use `steps_*`.

## Planning state versus motion

`is_mobile`, `n_mobile` and `confined_agents` describe the planning state
(the agent has a reachable believed-unvisited cell or not). A confined
Chao-U agent still moves through its exploitation branch. `is_moving` and the
`moving_*` columns describe physical motion (the true cell changed during the
macro-step).
