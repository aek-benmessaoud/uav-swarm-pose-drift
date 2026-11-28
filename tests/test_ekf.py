"""Numerical and integration tests for the cooperative pose EKF."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from scipy.stats import chi2

from config import (
    ADAPTIVE_K, DEFAULT_FOV_RADIUS, DEFAULT_OBSTACLE_RATIO,
    SIGMA_P_M, SIGMA_PSI_RAD,
)
from env import GridEnv
from estimators import ekf
from experiments.localization import run_localization_episode
from experiments._runner import run_episode
from experiments.localization_calibration import calibrate_all_motion_noise
from policies.factory import build_policy
from utils.seed_manager import env_seed_for_run, policy_seed_for


def test_predict_increases_position_covariance():
    covariance = np.diag([0.01, 0.01, 0.001])
    _, predicted = ekf.predict(
        np.asarray([2.0, 3.0, 0.0]), covariance,
        np.asarray([5.0, 0.0]), 0.2, 0.25, 0.175, 5.0,
    )
    assert np.trace(predicted[:2, :2]) > np.trace(covariance[:2, :2])


def test_holonomic_state_jacobian_matches_finite_difference():
    state = np.asarray([2.0, 3.0, 0.37])
    control = np.asarray([3.2, -1.1])
    dt = 0.2
    jacobian = ekf.state_jacobian(state, control, dt)
    step = 1e-7
    shifted = state.copy()
    shifted[2] += step
    finite_difference = (
        ekf.motion_model(shifted, control, dt)
        - ekf.motion_model(state, control, dt)
    ) / step
    assert np.allclose(jacobian[:, 2], finite_difference, atol=1e-7)


def test_process_noise_is_zero_without_translation_command():
    covariance = ekf.process_covariance(
        np.asarray([1.0, 2.0, 0.8]), np.zeros(2), 0.05, 0.01, 5.0
    )
    assert np.array_equal(covariance, np.zeros((3, 3)))


def test_holonomic_predict_translates_cardinally_without_heading_change():
    state = np.asarray([2.0, 3.0, 0.4])
    predicted, _ = ekf.predict(
        state, np.zeros((3, 3)), np.asarray([5.0, 0.0]), 0.2,
        0.0, 0.0, 5.0,
    )
    expected = np.asarray([
        2.0 + math.cos(0.4), 3.0 + math.sin(0.4), 0.4
    ])
    assert np.allclose(predicted, expected)


def test_holonomic_motion_noise_calibration_meets_targets_and_shares():
    calibrations = calibrate_all_motion_noise()
    for epsilon, calibration in calibrations.items():
        target = epsilon * 100.0
        measured = calibration["combined_rms_by_distance_m"][100]
        assert abs(measured - target) <= 0.05 * target
        assert 0.4 <= calibration["translation_mse_share_100m"] <= 0.6
        assert 0.4 <= calibration["heading_mse_share_100m"] <= 0.6
        assert calibration["trajectory_count"] >= 1000
    assert calibrations[0.01]["sigma_p_m"] == pytest.approx(SIGMA_P_M)
    assert calibrations[0.01]["sigma_psi_rad"] == pytest.approx(SIGMA_PSI_RAD)

    assert (
        calibrations[0.03]["combined_rms_by_distance_m"][100]
        > calibrations[0.005]["combined_rms_by_distance_m"][100]
    )
    assert (
        calibrations[0.03]["combined_rms_by_distance_m"][400]
        > calibrations[0.005]["combined_rms_by_distance_m"][400]
    )


def test_range_update_reduces_variance_along_line_of_sight():
    state = np.asarray([2.0, 1.0, 0.2])
    covariance = np.diag([0.2, 0.1, 0.01])
    neighbor = np.asarray([0.0, 0.0, 0.0])
    neighbor_covariance = np.diag([0.03, 0.02, 0.005])
    direction = state[:2] - neighbor[:2]
    direction = direction / np.linalg.norm(direction)
    before = float(direction @ covariance[:2, :2] @ direction)
    updated_state, updated_covariance, _ = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance,
        measured_range=np.linalg.norm(state[:2] - neighbor[:2]),
        sigma_range=0.1,
    )
    after = float(direction @ updated_covariance[:2, :2] @ direction)
    assert after < before
    assert updated_state[2] == ekf.wrap_angle(updated_state[2])


def test_covariance_remains_positive_definite_over_predict_updates():
    state = np.asarray([3.0, 2.0, 0.3])
    covariance = np.diag([0.01, 0.02, 0.003])
    neighbor = np.asarray([0.0, 0.0, 0.0])
    neighbor_covariance = np.diag([0.02, 0.02, 0.004])
    for _ in range(40):
        state, covariance = ekf.predict(
            state, covariance, np.asarray([5.0, 0.0]), 0.2,
            0.25, 0.175, 5.0,
        )
        measured = np.linalg.norm(state[:2] - neighbor[:2]) + 0.02
        state, covariance, _ = ekf.update_range(
            state, covariance, neighbor, neighbor_covariance,
            measured, 0.1,
        )
        assert np.allclose(covariance, covariance.T, atol=1e-12)
        assert np.linalg.eigvalsh(covariance).min() > 0.0


def test_linear_gaussian_range_anees_is_within_95_percent_bounds():
    rng = np.random.default_rng(310)
    prior_variance = 0.5
    measurement_sigma = 0.2
    neighbor = np.zeros(3)
    neighbor_covariance = np.zeros((3, 3))
    squared_errors = []
    for _ in range(500):
        truth_x = 10.0
        state = np.asarray([
            truth_x + rng.normal(0.0, math.sqrt(prior_variance)), 0.0, 0.0
        ])
        covariance = np.diag([prior_variance, 1e-6, 1e-6])
        measurement = truth_x + rng.normal(0.0, measurement_sigma)
        updated, updated_covariance, _ = ekf.update_range(
            state, covariance, neighbor, neighbor_covariance,
            measurement, measurement_sigma,
        )
        squared_errors.append(
            (updated[0] - truth_x) ** 2 / updated_covariance[0, 0]
        )
    anees = float(np.mean(squared_errors))
    lower = chi2.ppf(0.025, 500) / 500
    upper = chi2.ppf(0.975, 500) / 500
    assert lower <= anees <= upper


def test_ci_selects_exact_joseph_trace_or_skips():
    state = np.asarray([2.0, 1.0, 0.1])
    covariance = np.diag([0.2, 0.1, 0.01])
    neighbor = np.asarray([0.0, 0.0, 0.0])
    neighbor_covariance = np.diag([0.1, 0.05, 0.02])
    distance = np.linalg.norm(state[:2] - neighbor[:2])
    inflation = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance,
        distance + 0.15, 0.1, variant="inflation",
    )
    ci = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance,
        distance + 0.15, 0.1, variant="ci",
    )
    assert ci[2] is not None
    assert 0.05 <= ci[2] <= 0.95
    assert np.trace(ci[1]) <= np.trace(covariance) + 1e-12
    assert np.trace(inflation[1]) < np.trace(covariance)
    assert np.allclose(ci[1], ci[1].T, atol=1e-12)

    zero = ekf.update_range(
        state, np.zeros((3, 3)), neighbor, np.zeros((3, 3)),
        distance + 0.15, 0.0, variant="ci",
    )
    assert zero[2] is None
    assert np.array_equal(zero[1], np.zeros((3, 3)))
    assert np.array_equal(zero[0], state)


def test_filter_variants_are_explicit_and_distinct():
    """Default CI is unchanged; ci_no_skip bypasses the gate; naive ignores CI."""
    state = np.asarray([0.0, 0.0, 0.0])
    neighbor = np.asarray([1.0, 0.0, 0.0])
    covariance = np.diag([1e-6, 1e-6, 1e-6])
    neighbor_covariance = np.diag([1e6, 1e6, 0.0])

    # This is a deterministic skip case: the best CI candidate does not
    # reduce the prior trace, so the default filter returns the prior.
    default = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance, 1.0, 0.01,
        variant="ci",
    )
    explicit = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance, 1.0, 0.01,
        variant="ci", filter="ci",
    )
    assert default[2] is None
    assert explicit[2] is None
    assert np.array_equal(default[0], explicit[0])
    assert np.array_equal(default[1], explicit[1])

    no_skip = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance, 1.0, 0.01,
        variant="ci", filter="ci_no_skip",
    )
    assert no_skip[2] is not None
    assert np.trace(no_skip[1]) >= np.trace(covariance)

    # Naive does not search CI and is independent of the nominal variant.
    cov_naive = np.diag([0.1, 0.1, 0.01])
    ncov_naive = np.diag([0.5, 0.5, 0.0])
    naive = ekf.update_range(
        state, cov_naive, neighbor, ncov_naive, 1.0, 0.05,
        variant="ci", filter="naive",
    )
    naive_alt = ekf.update_range(
        state, cov_naive, neighbor, ncov_naive, 1.0, 0.05,
        variant="inflation", filter="naive",
    )
    inflation = ekf.update_range(
        state, cov_naive, neighbor, ncov_naive, 1.0, 0.05,
        variant="inflation",
    )
    assert naive[2] == 1.0
    assert np.array_equal(naive[0], naive_alt[0])
    assert np.array_equal(naive[1], naive_alt[1])
    assert not np.allclose(naive[1], inflation[1], rtol=0.0, atol=1e-9)

    with pytest.raises(ValueError):
        ekf.update_range(
            state, covariance, neighbor, neighbor_covariance, 1.0, 0.01,
            variant="inflation", filter="ci_no_skip",
        )


def test_measurement_range_is_independent_of_communication_range():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(
        grid_size=100, num_agents=2, seed=432,
        info_model="comm_limited", comm_range=5,
    )
    world = _LocalizationWorld(
        base, 432, noise_scale=0.0, range_measurement_range_m=25.0
    )
    world.true_states[0][:2] = [20.5, 20.5]
    world.true_states[1][:2] = [40.5, 20.5]

    assert world._neighbors() == [[], []]
    assert world._measurement_neighbors() == [[1], [0]]
    assert world.fuse_true_neighbors() == 0


def test_fast_confined_agent_check_respects_reachable_unvisited_cells():
    from experiments.localization import count_confined_agents

    base = GridEnv(
        grid_size=100, num_agents=1, seed=434, info_model="comm_limited"
    )
    base.local_visit_count[0][:] = 1
    base.local_seen_mask[0][:] = True
    base.local_obstacle_map[0][:] = False
    base.local_obstacle_map[0][45, :] = True
    base.local_visit_count[0][40, 50] = 0
    start = (50, 50)

    assert count_confined_agents(base, [start]) == 1

    base.local_obstacle_map[0][45, 50] = False
    assert count_confined_agents(base, [start]) == 0


def test_localization_result_includes_belief_completion_and_filter_metrics():
    result = run_localization_episode(
        "Frontier", "comm_limited", 0, 433, "loc_ekf_dead",
        num_agents=1, max_steps=1, init_covariance=np.zeros((3, 3)),
        noise_scale=0.0, range_scale=0.0,
    )

    assert "steps_belief_done" in result
    assert "belief_done_censored" in result
    assert "final_coverage_true_at_belief_done" in result
    assert "steps_all_confined" in result
    assert "anees_mean" in result
    assert "anees_median" in result
    assert "nees_gt_chi2_99_frac" in result
    assert "rmse_xy_m" in result
    assert "rmse_xy_m_final" in result
    assert "trace_p_xy_final_m2" in result


def test_loc_perfect_uses_the_localization_simulation():
    result = run_episode(
        "Frontier", "comm_limited", 0, 433, fov_radius=5,
        num_agents=1, max_steps=2, loc="loc_perfect",
    )
    assert result["loc_condition"] == "loc_perfect"
    assert result["loc_error_epsilon"] is None
    assert result["sigma_p_m"] == 0.0
    assert result["sigma_psi_rad"] == 0.0
    assert result["rmse_xy_m"] == 0.0
    assert result["trace_p_xy_final_m2"] == 0.0
    assert result["anees_mean"] is None
    assert result["map_obstacle_rule"] == "V2"


def test_zero_covariance_exact_range_update_is_a_noop():
    state = np.asarray([2.0, 3.0, 0.4])
    covariance = np.zeros((3, 3))
    neighbor = np.asarray([0.0, 0.0, 0.0])
    neighbor_covariance = np.zeros((3, 3))
    updated, updated_covariance, _ = ekf.update_range(
        state, covariance, neighbor, neighbor_covariance,
        measured_range=math.sqrt(13.0), sigma_range=0.0,
    )

    assert np.array_equal(updated, state)
    assert np.array_equal(updated_covariance, covariance)


def test_angle_wrap_around_pi():
    assert -math.pi <= ekf.wrap_angle(math.pi + 0.01) < math.pi
    state = np.asarray([0.0, 0.0, math.pi - 0.01])
    predicted, _ = ekf.predict(
        state, np.eye(3) * 0.1, np.zeros(2), 0.2,
        0.0, 0.0, 5.0,
    )
    assert -math.pi <= predicted[2] < math.pi


def _grid_cells(method, seed, num_agents, steps, chao_variant=None):
    env = GridEnv(
        grid_size=100, num_agents=num_agents,
        obstacle_ratio=DEFAULT_OBSTACLE_RATIO, seed=seed,
        info_model="comm_limited", comm_range=DEFAULT_FOV_RADIUS,
    )
    policies = [
        build_policy(
            method, seed=policy_seed_for(seed, agent_id),
            fov_radius=DEFAULT_FOV_RADIUS, K=ADAPTIVE_K,
            chao_variant=chao_variant,
        )
        for agent_id in range(num_agents)
    ]
    trajectory = []
    coverage = [env.global_coverage()]
    for _ in range(steps):
        env.check_and_merge()
        actions = [
            policy.select_action(env, agent_id)[0]
            for agent_id, policy in enumerate(policies)
        ]
        env.step(actions)
        trajectory.append([tuple(position) for position in env.agent_positions])
        coverage.append(env.global_coverage())
    return trajectory, coverage


def test_zero_noise_controller_matches_grid_cells_and_coverage():
    steps = 40
    seed = env_seed_for_run(0)
    method_params = [
        ("Frontier", None),
        ("Least-Visited Greedy", None),
        ("Chao-U", "bias_cap"),
        ("Chao-U", "bias"),
        ("Chao-U", "pending"),
        ("Frontier-Revisit", None),
    ]
    for method, variant in method_params:
        reference_cells, reference_coverage = _grid_cells(
            method, seed, 3, steps, variant
        )
        result = run_localization_episode(
            method, "comm_limited", 0, seed, "loc_ekf_dense",
            chao_variant=variant, num_agents=3,
            max_steps=steps, init_covariance=np.zeros((3, 3)),
            noise_scale=0.0, range_scale=0.0,
        )
        assert result["cell_trajectory"] == reference_cells, method
        assert result["coverage_trajectory"] == reference_coverage, method


def test_holonomic_controller_moves_one_macro_step_without_turn_substeps():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=430,
                   info_model="comm_limited")
    base.obstacle_map[:] = False
    world = _LocalizationWorld(
        base, 430, init_covariance=np.zeros((3, 3)), noise_scale=0.0
    )
    world.true_states[0] = np.asarray([50.5, 49.5, 0.0])
    world.estimates[0] = np.asarray([50.5, 49.5, 0.0])
    world.covariances[0] = np.zeros((3, 3))

    world.move_macro_step([3], macro_step=1)

    assert np.allclose(world.true_states[0], [51.5, 49.5, 0.0])
    assert world.physical_time_s == pytest.approx(0.2)
    assert len(world.cell_trajectory) == 1


def test_heading_error_rotates_holonomic_true_displacement():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=431,
                   info_model="comm_limited")
    base.obstacle_map[:] = False
    world = _LocalizationWorld(
        base, 431, init_covariance=np.zeros((3, 3)), noise_scale=0.0
    )
    world.true_states[0] = np.asarray([50.5, 49.5, 0.1])
    world.estimates[0] = np.asarray([50.5, 49.5, 0.0])
    world.covariances[0] = np.zeros((3, 3))

    world.move_macro_step([3], macro_step=1)

    displacement = world.true_states[0][:2] - [50.5, 49.5]
    assert np.allclose(displacement, [math.cos(0.1), math.sin(0.1)])
    assert world.true_states[0][2] == pytest.approx(0.1)


def test_localization_frontier_acceleration_matches_legacy_bfs():
    from experiments.localization import _LocalizationWorld
    from policies._common import explore_action

    for seed in range(12):
        base = GridEnv(grid_size=100, num_agents=1, seed=seed,
                       info_model="comm_limited")
        world = _LocalizationWorld(base, seed, noise_scale=0.0)
        rng = np.random.default_rng(seed + 100)
        obstacles = rng.random((100, 100)) < 0.12
        known = rng.random((100, 100)) < 0.35
        visits = rng.integers(0, 2, (100, 100), dtype=np.int32)
        row, col = world.estimated_cells[0]
        obstacles[row, col] = False
        known[row, col] = True
        visits[row, col] = 1
        base.local_obstacle_map[0][:] = obstacles
        base.local_seen_mask[0][:] = known
        base.local_visit_count[0][:] = visits
        base.agent_positions[0] = [row, col]
        world.estimated_cells[0] = (row, col)

        legacy_action = explore_action(
            base, 0, np.random.default_rng(seed + 900)
        )[0]
        base.explore_exhausted[0] = False
        base.explore_exhausted_unvisited[0] = None
        base.explore_exhausted_obs[0] = None
        fast_action = explore_action(
            world.policy_view, 0, np.random.default_rng(seed + 900)
        )[0]

        assert fast_action == legacy_action, seed


def test_policy_view_does_not_expose_global_truth_arrays():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=3, seed=44,
                   info_model="comm_limited")
    world = _LocalizationWorld(base, 44)
    for forbidden in ("obstacle_map", "visit_count"):
        try:
            getattr(world.policy_view, forbidden)
        except AttributeError:
            pass
        else:
            raise AssertionError(f"policy view exposed {forbidden}")


def test_fov_reads_truth_at_true_pose_and_records_it_at_estimated_pose():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=44,
                   info_model="comm_limited")
    base.obstacle_map[:] = False
    world = _LocalizationWorld(base, 44)
    estimated_row, estimated_col = 60, 60
    world.true_states[0] = np.asarray([50.5, 49.5, 0.0])
    world.estimates[0] = np.asarray([60.5, 39.5, 0.0])
    world.refresh_estimated_cells()
    source_obstacle = (49, 52)
    believed_obstacle = (estimated_row - 1, estimated_col + 2)
    base.obstacle_map[source_obstacle] = True

    world.policy_view.update_local_memory(0, fov_radius=5)

    assert base.local_obstacle_map[0][believed_obstacle]
    assert not base.local_obstacle_map[0][source_obstacle]
    assert base.local_seen_mask[0][believed_obstacle]
    assert not base.obstacle_map[believed_obstacle]


def test_valid_action_mask_uses_local_obstacle_memory_only():
    from experiments.localization import _LocalizationWorld
    from policies._common import valid_neighbors_local

    base = GridEnv(grid_size=100, num_agents=1, seed=47,
                   info_model="comm_limited")
    world = _LocalizationWorld(base, 47)
    row, col = world.estimated_cells[0]
    target = (row - 1, col)
    base.local_obstacle_map[0][target] = True
    base.obstacle_map[target] = False
    first = valid_neighbors_local(
        world.policy_view, 0, row, col, include_stay=True
    )
    base.obstacle_map[target] = True
    second = valid_neighbors_local(
        world.policy_view, 0, row, col, include_stay=True
    )

    assert first == second
    assert all(action != 0 for action, _, _ in first)


def test_estimated_position_at_upper_boundary_clamps_to_last_cell():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=48,
                   info_model="comm_limited")
    world = _LocalizationWorld(base, 48)
    world.estimates[0][:2] = [100.0, 100.0]

    assert world.estimated_cell(0) == (0, 99)


def test_blocked_mark_is_cleared_by_later_free_fov_observation():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=45,
                   info_model="comm_limited")
    base.obstacle_map[:] = False
    target = (49, 50)
    base.obstacle_map[target] = True
    world = _LocalizationWorld(
        base, 45, init_covariance=np.zeros((3, 3)), noise_scale=0.0
    )
    world.true_states[0] = np.asarray([50.5, 49.5, 0.0])
    world.estimates[0] = np.asarray([50.5, 49.5, 0.0])
    world.covariances[0] = np.zeros((3, 3))
    world.refresh_estimated_cells()

    blocked = world.move_macro_step([0], macro_step=1)

    assert blocked == [True]
    assert base.local_obstacle_map[0][target]
    assert base.local_seen_mask[0][target]
    assert base.local_visit_count[0][target] == 0
    assert base.visit_count[target] == 0

    base.obstacle_map[target] = False
    world.current_macro_step = 2
    world.policy_view.update_local_memory(0, fov_radius=5)
    assert not base.local_obstacle_map[0][target]
    assert base.local_obstacle_time[0][target] == 2


def test_v1_contact_mark_survives_later_free_fov_observation():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=452,
                   info_model="comm_limited")
    base.obstacle_map[:] = False
    target = (49, 50)
    base.obstacle_map[target] = True
    world = _LocalizationWorld(
        base, 452, init_covariance=np.zeros((3, 3)), noise_scale=0.0,
        map_obstacle_rule="V1",
    )
    world.true_states[0] = np.asarray([50.5, 49.5, 0.0])
    world.estimates[0] = np.asarray([50.5, 49.5, 0.0])
    world.covariances[0] = np.zeros((3, 3))

    world.move_macro_step([0], macro_step=1)
    base.obstacle_map[target] = False
    world.current_macro_step = 2
    world.policy_view.update_local_memory(0, fov_radius=5)

    assert base.local_contact_map[0][target]
    assert base.local_obstacle_map[0][target]


def test_v1_fusion_preserves_contact_mark_against_free_observation():
    base = GridEnv(grid_size=100, num_agents=2, seed=454,
                   info_model="comm_limited")
    cell = (40, 40)
    base.local_seen_mask[0][cell] = True
    base.local_seen_mask[1][cell] = True
    base.local_obstacle_map[0][cell] = True
    base.local_contact_map[0][cell] = True
    base.local_obstacle_time[0][cell] = 2
    base.local_obstacle_map[1][cell] = False
    base.local_obstacle_time[1][cell] = 3

    base.merge_maps(0, 1, obstacle_rule="V1")

    assert base.local_obstacle_map[0][cell]
    assert base.local_obstacle_map[1][cell]
    assert base.local_contact_map[0][cell]
    assert base.local_contact_map[1][cell]


def test_v2_map_fusion_uses_latest_timestamp_and_conservative_ties():
    base = GridEnv(grid_size=100, num_agents=2, seed=453,
                   info_model="comm_limited")
    cell = (40, 40)
    base.local_seen_mask[0][cell] = True
    base.local_seen_mask[1][cell] = True
    base.local_obstacle_map[0][cell] = True
    base.local_obstacle_time[0][cell] = 2
    base.local_obstacle_map[1][cell] = False
    base.local_obstacle_time[1][cell] = 3

    base.merge_maps(0, 1, obstacle_rule="V2")
    assert not base.local_obstacle_map[0][cell]
    assert not base.local_obstacle_map[1][cell]
    assert base.local_obstacle_time[0][cell] == 3

    base.local_obstacle_map[0][cell] = True
    base.local_obstacle_time[0][cell] = 4
    base.local_obstacle_map[1][cell] = False
    base.local_obstacle_time[1][cell] = 4
    base.merge_maps(0, 1, obstacle_rule="V2")
    assert base.local_obstacle_map[0][cell]
    assert base.local_obstacle_map[1][cell]


def test_confined_agent_count_uses_reachable_local_frontiers():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=46,
                   info_model="comm_limited")
    world = _LocalizationWorld(base, 46)
    row, col = world.estimated_cells[0]

    assert world._confined_agent_count() == 1
    base.local_seen_mask[0][row, col + 1] = True
    assert world._confined_agent_count() == 0


def test_map_misregistration_fraction_measures_false_obstacle_marks():
    from experiments.localization import _LocalizationWorld

    base = GridEnv(grid_size=100, num_agents=1, seed=49,
                   info_model="comm_limited")
    world = _LocalizationWorld(base, 49)
    row, col = world.estimated_cells[0]
    target = (row, col + 1)
    base.obstacle_map[target] = False
    base.local_obstacle_map[0][target] = True
    assert world._map_misregistration_fraction() == 1.0

    base.obstacle_map[target] = True
    assert world._map_misregistration_fraction() == 0.0


def test_censored_localization_run_has_no_time_to_90():
    result = run_localization_episode(
        "Frontier", "comm_limited", 0, env_seed_for_run(0),
        "loc_ekf_dead", num_agents=1, max_steps=1,
    )

    assert result["censored"]
    assert result["t_phys_to_90_s"] is None
    assert result["t_phys_total_s"] > 0.0
    assert result["update_opportunities"] == 0
    assert result["updates_per_agent_step"] == 0.0


def test_loc_perfect_reference_exports_diagnostic_metrics():
    result = run_episode(
        "Frontier", "comm_limited", 0, env_seed_for_run(0),
        loc="loc_perfect", num_agents=1, max_steps=1,
    )

    assert result["loc_condition"] == "loc_perfect"
    assert result["final_coverage_true"] == result["final_coverage"]
    assert result["steps_executed"] == 1
    assert result["t_phys_total_s"] == pytest.approx(0.2)
    assert result["update_opportunities"] == 0
    assert result["map_obstacle_rule"] == "V2"


def test_policy_action_does_not_depend_on_covariance():
    actions = []
    for poison in (False, True):
        base = GridEnv(grid_size=100, num_agents=3, seed=44,
                       info_model="comm_limited")
        world = _world_for_policy_test(base, 44)
        if poison:
            world.covariances = [
                np.full((3, 3), np.nan) for _ in world.covariances
            ]
        policy = build_policy(
            "Frontier", seed=policy_seed_for(44, 0),
            fov_radius=DEFAULT_FOV_RADIUS,
        )
        actions.append(policy.select_action(world.policy_view, 0)[0])
    assert actions[0] == actions[1]


def _world_for_policy_test(base, seed):
    from experiments.localization import _LocalizationWorld

    return _LocalizationWorld(base, seed)


def test_range_updates_use_neighbor_estimate_snapshots():
    state_a = np.asarray([1.0, 0.0, 0.0])
    state_b = np.asarray([0.0, 0.0, 0.0])
    covariance_a = np.eye(3) * 0.1
    covariance_b = np.eye(3) * 0.1
    snapshot_a = state_a.copy()
    snapshot_b = state_b.copy()
    result_a = ekf.update_range(
        state_a, covariance_a, snapshot_b, covariance_b, 1.1, 0.1
    )
    result_b = ekf.update_range(
        state_b, covariance_b, snapshot_a, covariance_a, 1.1, 0.1
    )
    assert np.all(np.isfinite(result_a[0]))
    assert np.all(np.isfinite(result_b[0]))



def test_v1_v2_obstacle_merge_contradictory_timestamps():
    """V1 = union of contradictory obstacle marks; V2 = latest timestamp wins."""
    cell = (40, 40)
    # V1 union
    base = GridEnv(grid_size=100, num_agents=2, seed=453,
                   info_model="comm_limited")
    base.local_seen_mask[0][cell] = True
    base.local_seen_mask[1][cell] = True
    base.local_obstacle_map[0][cell] = True
    base.local_contact_map[0][cell] = True
    base.local_obstacle_time[0][cell] = 2
    base.local_obstacle_map[1][cell] = False
    base.local_obstacle_time[1][cell] = 3
    base.merge_maps(0, 1, obstacle_rule="V1")
    assert base.local_obstacle_map[0][cell] is True or base.local_obstacle_map[0][cell] == True
    assert base.local_obstacle_map[1][cell] is True or base.local_obstacle_map[1][cell] == True
    assert base.local_contact_map[0][cell]
    # V2 latest wins (agent 1 newer -> free)
    base2 = GridEnv(grid_size=100, num_agents=2, seed=453,
                    info_model="comm_limited")
    base2.local_seen_mask[0][cell] = True
    base2.local_seen_mask[1][cell] = True
    base2.local_obstacle_map[0][cell] = True
    base2.local_obstacle_time[0][cell] = 2
    base2.local_obstacle_map[1][cell] = False
    base2.local_obstacle_time[1][cell] = 3
    base2.merge_maps(0, 1, obstacle_rule="V2")
    assert not base2.local_obstacle_map[0][cell]
    assert not base2.local_obstacle_map[1][cell]
    assert base2.local_obstacle_time[0][cell] == 3
