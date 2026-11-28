"""Continuous holonomic localization simulation used by non-perfect loc modes."""

import math
import time

import numpy as np

from config import (
    CELL_SIZE_M, GRID_COLS, GRID_ROWS, INITIAL_POSE_COVARIANCE,
    LOCALIZATION_ERROR_EPSILON, LOCALIZATION_SIGMA_PAIRS,
    LOCALIZATION_DT_S, SIGMA_P_M, SIGMA_PSI_RAD, SIGMA_RANGE_M,
    V_PHYSICAL_MPS,
)
from env import GridEnv
from estimators import ekf
from metrics import coverage_percent, overlap_ratio, steps_to_threshold
from policies.factory import build_policy
from utils.seed_manager import policy_seed_for
from scipy.stats import chi2

ACTION_WORLD_DIRECTION = {
    0: np.asarray([0.0, 1.0]),
    1: np.asarray([0.0, -1.0]),
    2: np.asarray([-1.0, 0.0]),
    3: np.asarray([1.0, 0.0]),
}
CONDITIONS = (
    "loc_ekf_dense", "loc_ekf_sparse", "loc_ekf_dead", "loc_perfect",
)


def _rng(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([int(seed), *keys]))


def _world_to_cell(state):
    x, y = float(state[0]), float(state[1])
    col = math.floor(x / CELL_SIZE_M)
    north_row = math.floor(y / CELL_SIZE_M)
    row = GRID_ROWS - 1 - north_row
    if not (0 <= row < GRID_ROWS and 0 <= col < GRID_COLS):
        return None
    return int(row), int(col)


def _cell_center(row, col):
    return np.asarray([
        (col + 0.5) * CELL_SIZE_M,
        (GRID_ROWS - row - 0.5) * CELL_SIZE_M,
    ], dtype=np.float64)


def _pose_nees(state, true_state, covariance):
    """3-DoF NEES for one agent; NaN when the covariance is singular."""
    error = np.asarray(state, dtype=np.float64) - np.asarray(
        true_state, dtype=np.float64
    )
    error = error.copy()
    error[2] = ekf.wrap_angle(error[2])
    try:
        return float(error @ np.linalg.solve(covariance, error))
    except np.linalg.LinAlgError:
        return float("nan")


def _mean_finite(values):
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if finite.size else float("nan")


def confined_flags_per_agent(base, estimated_cells, component_cache=None):
    from scipy.ndimage import label
    structure = np.asarray(
        [[False, True, False],
         [True, True, True],
         [False, True, False]],
        dtype=bool,
    )
    flags = []
    for agent_id, (row, col) in enumerate(estimated_cells):
        unvisited = base.get_local_unvisited_mask(agent_id)
        free = ~base.get_obstacle_knowledge(agent_id).copy()
        free[row, col] = True
        free_key = free.tobytes()
        cached = component_cache.get(agent_id) if component_cache is not None else None
        if cached is None or cached[0] != free_key:
            components, _ = label(free, structure=structure)
            if component_cache is not None:
                component_cache[agent_id] = (free_key, components)
        else:
            components = cached[1]
        root_component = components[row, col]
        has_target = bool(unvisited[row, col] or np.any(unvisited & (components == root_component)))
        flags.append(bool(not has_target))
    return flags

def count_confined_agents(base, estimated_cells, component_cache=None):
    """Number of agents with no reachable belief-unvisited target.

    NOTE: "confined" is a planning state (no frontier target in the belief
    map), NOT physical immobility: a confined Chao-U agent keeps moving via
    its exploitation branch. Physical motion is tracked separately
    (``moving_*`` fields, true grid cell changed during the macro-step).
    """
    return int(sum(confined_flags_per_agent(
        base, estimated_cells, component_cache=component_cache)))


class _PolicyView:
    """Policy-facing environment view whose positions come only from beliefs."""

    __slots__ = (
        "_world", "grid_size", "agent_positions", "local_seen_mask",
        "local_obstacle_map", "local_visit_count", "agent_own_visit_count",
        "info_model", "explore_exhausted", "explore_exhausted_unvisited",
        "explore_exhausted_obs", "_frontier_graph_cache",
        "frontier_fallback_last",
    )

    def __init__(self, world):
        self._world = world
        base = world.base
        self.grid_size = base.grid_size
        self.agent_positions = world.estimated_cells
        self.local_seen_mask = base.local_seen_mask
        self.local_obstacle_map = base.local_obstacle_map
        self.local_visit_count = base.local_visit_count
        self.agent_own_visit_count = base.agent_own_visit_count
        self.info_model = base.info_model
        self.explore_exhausted = base.explore_exhausted
        self.explore_exhausted_unvisited = base.explore_exhausted_unvisited
        self.explore_exhausted_obs = base.explore_exhausted_obs
        self.frontier_fallback_last = base.frontier_fallback_last
        self._frontier_graph_cache = {}

    def get_position_trace(self, agent_id):
        P = self._world.covariances[agent_id]
        return float(P[0, 0] + P[1, 1])

    def get_visit_knowledge(self, agent_id):
        return self._world.base.get_visit_knowledge(agent_id)

    def get_known_mask(self, agent_id):
        return self._world.base.get_known_mask(agent_id)

    def get_obstacle_knowledge(self, agent_id):
        return self._world.base.get_obstacle_knowledge(agent_id)

    def get_local_info(self, agent_id):
        return self._world.base.get_local_info(agent_id)

    def get_local_unvisited_mask(self, agent_id):
        return self._world.base.get_local_unvisited_mask(agent_id)

    def get_true_unvisited_mask(self, agent_id):
        """Oracle accessor, only used by Frontier-TrueMap (see env.py)."""
        return self._world.base.get_true_unvisited_mask(agent_id)

    def get_true_free_mask(self):
        """Oracle accessor, only used by Frontier-TrueKnown (see env.py)."""
        return self._world.base.get_true_free_mask()

    def get_total_pending(self, agent_id):
        return self._world.base.get_total_pending(agent_id)

    # Backward-compatible alias (deprecated name).
    get_total_unknown = get_total_pending

    def get_fov_mask(self, row, col, fov_radius):
        return self._world.base.get_fov_mask(row, col, fov_radius)

    def fast_frontier_action(self, agent_id, row, col, unvisited, obstacles):
        # Count every frontier search (A* / BFS fallback entry).
        self._world.astar_calls = getattr(self._world, "astar_calls", 0) + 1
        import heapq
        from scipy.ndimage import distance_transform_cdt, label

        grid_size = self.grid_size
        cell_count = grid_size * grid_size
        root = row * grid_size + col
        obstacle_key = obstacles.tobytes()
        if obstacles[row, col]:
            obstacle_key += root.to_bytes(4, byteorder="little")
        cached = self._frontier_graph_cache.get(agent_id)
        if cached is None or cached[0] != obstacle_key:
            free = ~obstacles.copy()
            free[row, col] = True
            structure = np.asarray(
                [[False, True, False],
                 [True, True, True],
                 [False, True, False]],
                dtype=bool,
            )
            components, _ = label(free, structure=structure)
            self._frontier_graph_cache[agent_id] = (
                obstacle_key, free.ravel(), components
            )
            cached = self._frontier_graph_cache[agent_id]
        _, free_flat, components = cached

        component = components[row, col]
        target_mask = unvisited & (components == component)
        if not target_mask.any():
            return None
        targets_flat = target_mask.ravel()
        heuristic = distance_transform_cdt(
            ~target_mask, metric="taxicab"
        ).ravel()
        best_distance = np.full(
            cell_count, np.iinfo(np.int32).max, dtype=np.int32
        )
        best_first_action = np.full(cell_count, 5, dtype=np.int8)
        best_distance[root] = 0
        best_first_action[root] = 4
        queue = [(int(heuristic[root]), 0, 4, root)]
        shortest_target_distance = None
        best_target = None
        moves = ((0, -1, 0), (1, 1, 0), (2, 0, -1), (3, 0, 1))

        while queue:
            estimate, distance, first_action, current = heapq.heappop(queue)
            if (distance != best_distance[current]
                    or first_action != best_first_action[current]):
                continue
            if (shortest_target_distance is not None
                    and estimate > shortest_target_distance):
                break
            if targets_flat[current]:
                if shortest_target_distance is None:
                    shortest_target_distance = distance
                if distance == shortest_target_distance and (
                        best_target is None or current < best_target):
                    best_target = current
                continue
            if (shortest_target_distance is not None
                    and distance >= shortest_target_distance):
                continue

            current_row, current_col = divmod(current, grid_size)
            for action, dr, dc in moves:
                next_row = current_row + dr
                next_col = current_col + dc
                if not (0 <= next_row < grid_size
                        and 0 <= next_col < grid_size):
                    continue
                if not free_flat[next_row * grid_size + next_col]:
                    continue
                next_cell = next_row * grid_size + next_col
                next_distance = distance + 1
                next_first_action = (
                    action if current == root else first_action
                )
                if (next_distance > best_distance[next_cell]
                        or (next_distance == best_distance[next_cell]
                            and next_first_action
                            >= best_first_action[next_cell])):
                    continue
                best_distance[next_cell] = next_distance
                best_first_action[next_cell] = next_first_action
                heapq.heappush(
                    queue,
                    (
                        next_distance + int(heuristic[next_cell]),
                        next_distance,
                        next_first_action,
                        next_cell,
                    ),
                )

        if best_target is None:
            return None
        return int(best_first_action[best_target])

    def update_local_memory(self, agent_id, fov_radius):
        world = self._world
        true_cell = _world_to_cell(world.true_states[agent_id])
        if true_cell is None:
            raise RuntimeError("true agent position is outside the grid")
        true_row, true_col = true_cell
        estimate_row, estimate_col = world.estimated_cells[agent_id]
        source_fov = world.base.get_fov_mask(
            true_row, true_col, fov_radius
        )
        source_rows, source_cols = np.nonzero(source_fov)
        target_rows = estimate_row + source_rows - true_row
        target_cols = estimate_col + source_cols - true_col
        in_bounds = (
            (target_rows >= 0) & (target_rows < GRID_ROWS)
            & (target_cols >= 0) & (target_cols < GRID_COLS)
        )
        source_rows = source_rows[in_bounds]
        source_cols = source_cols[in_bounds]
        target_rows = target_rows[in_bounds]
        target_cols = target_cols[in_bounds]
        if world.base.p_miss > 0:
            visible = world.base.noise_rngs[agent_id].random(
                len(source_rows)
            ) > world.base.p_miss
            source_rows = source_rows[visible]
            source_cols = source_cols[visible]
            target_rows = target_rows[visible]
            target_cols = target_cols[visible]

        world.base.local_seen_mask[agent_id][target_rows, target_cols] = True
        sensed_obstacles = world.base.obstacle_map[source_rows, source_cols]
        local_obstacles = world.base.local_obstacle_map[agent_id]
        local_obstacles[target_rows, target_cols] = sensed_obstacles
        world.base.local_obstacle_time[agent_id][
            target_rows, target_cols
        ] = world.current_macro_step
        if world.map_obstacle_rule == "V1":
            local_obstacles |= world.base.local_contact_map[agent_id]
        else:
            world.base.local_contact_map[agent_id][
                target_rows, target_cols
            ] = False


def _rendezvous_action(world, agent_id, macro_step, cfg, st):
    """Uncertainty-triggered rendezvous (decentralized).

    Triggered when tr(P_xy) > tau: the agent heads for the last estimated
    position of the teammate that had the smallest position uncertainty at
    the last contact (memory updated on every range-measurement contact).
    Released when tr(P_xy) < tau/2, when a teammate is within measurement
    range, when the target cell is reached, or after ``timeout`` steps; then
    a cooldown applies. Returns an action, or None to keep the policy's one.
    """
    P = world.covariances[agent_id]
    tr = float(P[0, 0] + P[1, 1])
    a = st[agent_id]
    row, col = world.estimated_cells[agent_id]
    if a["active"]:
        near = len(world._measurement_neighbors()[agent_id]) > 0
        if (tr < 0.5 * cfg["tau"] or near
                or macro_step - a["start"] > cfg["timeout"]
                or abs(row - a["target"][0]) + abs(col - a["target"][1]) <= 1):
            a["active"] = False
            a["cooldown"] = macro_step + cfg["cooldown"]
            return None
    else:
        if tr <= cfg["tau"] or macro_step < a["cooldown"] or not a["contacts"]:
            return None
        nbr, (cell, ptr, t) = min(
            a["contacts"].items(),
            key=lambda kv: kv[1][1] + cfg["age_penalty"] * (macro_step - kv[1][2]))
        a.update(active=True, target=cell, start=macro_step)
        a["episodes"] += 1
    mask = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    r0, c0 = a["target"]
    mask[max(r0 - 1, 0):r0 + 2, max(c0 - 1, 0):c0 + 2] = True
    action = world.policy_view.fast_frontier_action(
        agent_id, row, col, mask, world.base.local_obstacle_map[agent_id])
    if action is None:
        a["active"] = False
        a["cooldown"] = macro_step + cfg["cooldown"]
        return None
    a["steps"] += 1
    return int(action)


def _rendezvous_record_contacts(world, macro_step, st):
    nbrs = world._measurement_neighbors()
    for i, lst in enumerate(nbrs):
        for j in lst:
            Pj = world.covariances[j]
            st[i]["contacts"][j] = (tuple(world.estimated_cells[j]),
                                    float(Pj[0, 0] + Pj[1, 1]), macro_step)


class _LocalizationWorld:
    def __init__(self, base, env_seed, init_covariance=None,
                 noise_scale=1.0, range_scale=1.0,
                 map_obstacle_rule="V2",
                 range_measurement_range_m=None,
                 sigma_p_m=None, sigma_psi_rad=None, heading_bias=0.0):
        if map_obstacle_rule not in ("V1", "V2"):
            raise ValueError("map_obstacle_rule must be 'V1' or 'V2'")
        self.base = base
        self.env_seed = int(env_seed)
        self.map_obstacle_rule = map_obstacle_rule
        self.range_measurement_range_m = (
            float(base.comm_range or 0.0) * CELL_SIZE_M
            if range_measurement_range_m is None
            else float(range_measurement_range_m)
        )
        if (not math.isfinite(self.range_measurement_range_m)
                or self.range_measurement_range_m < 0.0):
            raise ValueError(
                "range_measurement_range_m must be finite and non-negative"
            )
        self.current_macro_step = 0
        self.init_covariance = (
            np.diag(INITIAL_POSE_COVARIANCE)
            if init_covariance is None
            else np.asarray(init_covariance, dtype=np.float64)
        )
        self.noise_scale = float(noise_scale)
        self.range_scale = float(range_scale)
        self.sigma_p_m = (
            SIGMA_P_M * self.noise_scale
            if sigma_p_m is None else float(sigma_p_m)
        )
        self.sigma_psi_rad = (
            SIGMA_PSI_RAD * self.noise_scale
            if sigma_psi_rad is None else float(sigma_psi_rad)
        )
        # Unmodelled constant gyro bias (rad per unit command), per agent,
        # sign drawn per agent; kappa * sigma_psi / sqrt(4000) so that the
        # bias drift at 4000 steps equals kappa times the random-walk std.
        self.heading_bias = float(heading_bias)
        self._bias_rad = [
            (1.0 if _rng(self.env_seed, 41, a).random() < 0.5 else -1.0)
            * self.heading_bias * self.sigma_psi_rad / math.sqrt(4000.0)
            for a in range(self.base.num_agents)
        ]
        self.true_states = []
        self.estimates = []
        self.covariances = []
        self.estimated_cells = []
        self._confined_component_cache = {}
        self._agent_distance_cum = [0.0]*self.base.num_agents
        # Physical motion = true grid cell changed during the macro-step.
        self.moving_flags = [False] * self.base.num_agents
        self.n_moving_history = []
        # Scan-to-map position-fix counters
        self.mm_var_history = [[] for _ in range(self.base.num_agents)]
        self.mm_attempts = self.mm_accepts = self.mm_gated = 0
        self.mm_zero = self.mm_improved = 0
        self.mm_gain_sum = 0.0
        self._step_delta_distance = [0.0]*self.base.num_agents
        self._prev_true_states = None
        self._prev_trace_P_xy = [None]*self.base.num_agents
        self._initialise_agents()
        self.policy_view = _PolicyView(self)
        self.safety_stop_count = 0
        self.translation_count = 0
        self.physical_time_s = 0.0
        self.neighbor_counts = []
        self.update_count = 0
        self.ci_candidate_count = 0
        self.ci_applied_count = 0
        self.ci_skipped_count = 0
        self.ci_trace_ratios = []
        self.ci_step_trace_ratio = [None] * self.base.num_agents
        self.ci_step_applied = [0] * self.base.num_agents
        self.ci_journal = []
        self.neighbor_opportunities = 0
        self.trace = []
        self.cell_trajectory = []
        self.coverage_trajectory = [coverage_percent(base)]
        self.action_trajectory = []
        self.physical_time_trajectory = [0.0]
        self.edge_target_count = 0
        self.decision_count = 0
        self.fallback_decision_count = 0
        self.last_fallback_flags = [False] * self.base.num_agents
        self.relative_error_history = []
        self.condition_number_history = []

    def _initialise_agents(self):
        self.base.agent_own_visit_count = [
            np.zeros_like(values) for values in self.base.agent_own_visit_count
        ]
        self.base.local_visit_count = [
            np.zeros_like(values) for values in self.base.local_visit_count
        ]
        for agent_id, (row, col) in enumerate(self.base.agent_positions):
            xy = _cell_center(row, col)
            true_state = np.asarray([xy[0], xy[1], 0.0], dtype=np.float64)
            init_rng = _rng(self.env_seed, 11, agent_id)
            perturbation = init_rng.multivariate_normal(
                np.zeros(3), self.init_covariance
            )
            estimate = true_state + perturbation
            estimate[2] = ekf.wrap_angle(estimate[2])
            self.true_states.append(true_state)
            self.estimates.append(estimate)
            self.covariances.append(self.init_covariance.copy())
            estimate_cell = self.estimated_cell(agent_id)
            self.estimated_cells.append(estimate_cell)
            self.base.agent_own_visit_count[agent_id][estimate_cell] = 1
            self.base.local_visit_count[agent_id][estimate_cell] = 1

    def estimated_cell(self, agent_id):
        estimate = self.estimates[agent_id]
        max_x = np.nextafter(GRID_COLS * CELL_SIZE_M, 0.0)
        max_y = np.nextafter(GRID_ROWS * CELL_SIZE_M, 0.0)
        clamped = np.asarray([
            np.clip(estimate[0], 0.0, max_x),
            np.clip(estimate[1], 0.0, max_y),
            estimate[2],
        ])
        cell = _world_to_cell(clamped)
        if cell is None:
            raise RuntimeError("clamped estimated position is outside the grid")
        return cell

    def refresh_estimated_cells(self):
        self.estimated_cells[:] = [
            self.estimated_cell(agent_id)
            for agent_id in range(self.base.num_agents)
        ]

    def _predict(self, agent_id, control_body):
        self.estimates[agent_id], self.covariances[agent_id] = ekf.predict(
            self.estimates[agent_id],
            self.covariances[agent_id],
            control_body,
            LOCALIZATION_DT_S,
            self.sigma_p_m,
            self.sigma_psi_rad,
            V_PHYSICAL_MPS,
        )

    def _body_command(self, agent_id, action):
        direction = ACTION_WORLD_DIRECTION[action]
        theta = float(self.estimates[agent_id][2])
        cosine = math.cos(theta)
        sine = math.sin(theta)
        rotation_transpose = np.asarray(
            [[cosine, sine], [-sine, cosine]], dtype=np.float64
        )
        return rotation_transpose @ (direction * V_PHYSICAL_MPS)

    def _draw_motion_noise(self, agent_id, macro_step, control_body):
        command_scale = (
            float(np.linalg.norm(control_body)) / V_PHYSICAL_MPS
        )
        rng = _rng(self.env_seed, 23, agent_id, macro_step)
        return (
            rng.normal(
                0.0, self.sigma_p_m * command_scale, size=2
            ),
            rng.normal(
                0.0, self.sigma_psi_rad * command_scale
            ) + self._bias_rad[agent_id] * command_scale,
        )

    def _physical_translation_candidate(self, agent_id, macro_step,
                                        control_body):
        true_state = self.true_states[agent_id]
        translation_noise, heading_noise = self._draw_motion_noise(
            agent_id, macro_step, control_body
        )
        theta = float(true_state[2])
        cosine = math.cos(theta)
        sine = math.sin(theta)
        rotation = np.asarray(
            [[cosine, -sine], [sine, cosine]], dtype=np.float64
        )
        candidate = true_state.copy()
        candidate[:2] += rotation @ (
            control_body * LOCALIZATION_DT_S + translation_noise
        )
        candidate[2] = ekf.wrap_angle(theta + heading_noise)
        cell = _world_to_cell(candidate)
        if cell is None or self.base.obstacle_map[cell]:
            return true_state.copy(), True
        return candidate, False

    def move_macro_step(self, actions, macro_step):
        self.current_macro_step = int(macro_step)
        self._prev_true_states = [s[:2].copy() for s in self.true_states]
        commands = [
            self._body_command(agent_id, action) if action in ACTION_WORLD_DIRECTION
            else np.zeros(2, dtype=np.float64)
            for agent_id, action in enumerate(actions)
        ]
        self.translation_count += sum(
            action != 4 for action in actions
        )
        candidates = []
        blocked = []
        safety_stops = []
        for agent_id, action in enumerate(actions):
            if action == 4:
                candidates.append(self.true_states[agent_id].copy())
                blocked.append(False)
                safety_stops.append(False)
                continue
            candidate, is_blocked = self._physical_translation_candidate(
                agent_id, macro_step, commands[agent_id]
            )
            candidates.append(candidate)
            blocked.append(is_blocked)
            safety_stops.append(is_blocked)

        claimants = {}
        for agent_id, candidate in enumerate(candidates):
            cell = _world_to_cell(candidate)
            if not blocked[agent_id] and cell is not None:
                claimants.setdefault(cell, []).append(agent_id)
        for agents in claimants.values():
            if len(agents) > 1:
                winner = int(self.base.rng.choice(agents))
                for agent_id in agents:
                    if agent_id != winner and actions[agent_id] != 4:
                        blocked[agent_id] = True

        for agent_id, action in enumerate(actions):
            if action == 4:
                continue
            if blocked[agent_id]:
                self._predict(agent_id, np.zeros(2, dtype=np.float64))
                if safety_stops[agent_id]:
                    self.safety_stop_count += 1
            else:
                self.true_states[agent_id] = candidates[agent_id]
                self._predict(agent_id, commands[agent_id])

        self.refresh_estimated_cells()
        for _aid in range(self.base.num_agents):
            _delta = float(np.linalg.norm(self.true_states[_aid][:2] - self._prev_true_states[_aid]))
            self._agent_distance_cum[_aid] += _delta
            self._step_delta_distance[_aid] = _delta
        for agent_id, action in enumerate(actions):
            if not safety_stops[agent_id]:
                continue
            row, col = self.estimated_cells[agent_id]
            dr, dc = self.base.DELTAS[action]
            target_row, target_col = row + dr, col + dc
            if 0 <= target_row < GRID_ROWS and 0 <= target_col < GRID_COLS:
                self.base.local_seen_mask[agent_id][target_row, target_col] = True
                self.base.local_obstacle_map[agent_id][
                    target_row, target_col
                ] = True
                self.base.local_obstacle_time[agent_id][
                    target_row, target_col
                ] = macro_step
                if self.map_obstacle_rule == "V1":
                    self.base.local_contact_map[agent_id][
                        target_row, target_col
                    ] = True

        true_cells = [_world_to_cell(state) for state in self.true_states]
        prev_cells = [_world_to_cell(np.asarray([p[0], p[1], 0.0]))
                      for p in self._prev_true_states]
        self.moving_flags = [
            cell is not None and prev is not None and tuple(cell) != tuple(prev)
            for cell, prev in zip(true_cells, prev_cells)
        ]
        self.n_moving_history.append(int(sum(self.moving_flags)))
        for agent_id, true_cell in enumerate(true_cells):
            if true_cell is not None:
                self.base.visit_count[true_cell] += 1
            estimated_cell = self.estimated_cells[agent_id]
            self.base.agent_own_visit_count[agent_id][estimated_cell] += 1
            self.base.local_visit_count[agent_id][estimated_cell] += 1
        self.base.agent_positions = [
            list(cell) if cell is not None else self.base.agent_positions[i]
            for i, cell in enumerate(true_cells)
        ]
        self.cell_trajectory.append([
            tuple(cell) if cell is not None else None for cell in true_cells
        ])
        self.physical_time_s += LOCALIZATION_DT_S
        self.coverage_trajectory.append(coverage_percent(self.base))
        self.physical_time_trajectory.append(self.physical_time_s)
        return blocked

    def _map_misregistration_fraction(self):
        # This measures map-to-world misregistration, not obstacle detection error.
        believed_obstacles = np.logical_or.reduce(
            self.base.local_obstacle_map
        )
        marked_count = int(np.sum(believed_obstacles))
        if not marked_count:
            return 0.0
        phantom_count = int(np.sum(
            believed_obstacles & ~self.base.obstacle_map
        ))
        return phantom_count / marked_count

    def _confined_agent_count(self):
        return count_confined_agents(
            self.base, self.estimated_cells,
            component_cache=self._confined_component_cache,
        )

    def _neighbors(self):
        return self._neighbors_within(
            float(self.base.comm_range or 0.0) * CELL_SIZE_M
        )

    def _measurement_neighbors(self):
        return self._neighbors_within(self.range_measurement_range_m)

    def _neighbors_within(self, limit):
        neighbors = [[] for _ in range(self.base.num_agents)]
        for left in range(self.base.num_agents):
            for right in range(left + 1, self.base.num_agents):
                distance = np.linalg.norm(
                    self.true_states[left][:2] - self.true_states[right][:2]
                )
                if distance <= limit:
                    neighbors[left].append(right)
                    neighbors[right].append(left)
        return neighbors

    # Campaign path: fuse_true_neighbors() calls base.merge_maps(...,
    # obstacle_rule=self.map_obstacle_rule), whose default is "V2"
    # (run_localization_episode default map_obstacle_rule="V2"; env.py
    # merge_maps default is "V1"). local_obstacle_time is written in
    # update_local_memory (~line 319) and on collision (~line 569).
    def fuse_true_neighbors(self):
        if self.base.info_model != "comm_limited":
            return 0
        neighbors = self._neighbors()
        pairs = [
            (left, right)
            for left in range(self.base.num_agents)
            for right in neighbors[left]
            if left < right
        ]
        for left, right in pairs:
            self.base.merge_maps(
                left, right, obstacle_rule=self.map_obstacle_rule
            )
        self.base.last_rendezvous_pairs = len(pairs)
        return len(pairs)

    def map_match_update(self, macro_step, cfg):
        """Scan-to-map position fix (loop closure on revisits).

        The true FOV scan (obstacle / free per cell) is slid over the agent's
        belief obstacle map around its estimated cell, using only map cells
        last written at least ``min_age`` macro-steps ago (so the agent's own
        fresh writes cannot self-confirm). The best offset, if unique, well
        supported and inside the EKF gate, gives an absolute position fix in
        the map frame with covariance = pose variance when the matched cells
        were written + cell quantization. The map frame carries the error the
        pose had at mapping time, so the fix helps exactly when the agent
        revisits a region mapped earlier with a smaller error.
        """
        base = self.base
        for agent_id in range(base.num_agents):
            P = self.covariances[agent_id]
            self.mm_var_history[agent_id].append(0.5 * (P[0, 0] + P[1, 1]))
        if macro_step % cfg["every"] != 0:
            return
        W = int(cfg["window"])
        offs = np.array([(dr, dc) for dr in range(-W, W + 1)
                         for dc in range(-W, W + 1)])
        for agent_id in range(base.num_agents):
            self.mm_attempts += 1
            true_cell = _world_to_cell(self.true_states[agent_id])
            tr, tc = true_cell
            er, ec = self.estimated_cells[agent_id]
            fov = base.get_fov_mask(tr, tc, cfg["fov_radius"])
            sr, sc = np.nonzero(fov)
            scan_obs = base.obstacle_map[sr, sc]
            rel_r = sr - tr
            rel_c = sc - tc
            seen = base.local_seen_mask[agent_id]
            mobs = base.local_obstacle_map[agent_id]
            mtime = base.local_obstacle_time[agent_id]
            rows = er + rel_r[None, :] + offs[:, 0:1]
            cols = ec + rel_c[None, :] + offs[:, 1:2]
            inb = (rows >= 0) & (rows < GRID_ROWS) & (cols >= 0) & (cols < GRID_COLS)
            rr = np.clip(rows, 0, GRID_ROWS - 1)
            cc = np.clip(cols, 0, GRID_COLS - 1)
            t = mtime[rr, cc]
            usable = inb & seen[rr, cc] & (t >= 0) & (t <= macro_step - cfg["min_age"])
            m = mobs[rr, cc]
            so = np.broadcast_to(scan_obs[None, :], m.shape)
            tp = np.sum(usable & so & m, axis=1)
            fp = np.sum(usable & so & ~m, axis=1)
            fn = np.sum(usable & ~so & m, axis=1)
            overlap = np.sum(usable, axis=1)
            score = np.where(overlap >= cfg["min_overlap"], tp - fp - fn, -10**6)
            order = np.argsort(-score, kind="stable")
            best, second = order[0], order[1]
            if score[best] < cfg["min_tp"] or tp[best] < cfg["min_tp"]:
                continue
            if score[best] - score[second] < cfg["margin"]:
                continue
            dr, dc = int(offs[best, 0]), int(offs[best, 1])
            if dr == 0 and dc == 0:
                self.mm_zero += 1
            ages = t[best][usable[best]]
            t0 = int(np.median(ages))
            hist = self.mm_var_history[agent_id]
            v_map = hist[min(max(t0, 0), len(hist) - 1)]
            q = cfg["sigma_q"] ** 2
            Rm = np.eye(2) * (cfg.get("r_scale", 1.0) * (v_map + q))
            est = self.estimates[agent_id]
            z = np.array([est[0] + dc * CELL_SIZE_M, est[1] - dr * CELL_SIZE_M])
            innov = z - est[:2]
            S = P[:2, :2] + Rm
            d2 = float(innov @ np.linalg.solve(S, innov))
            if d2 > cfg["gate_chi2"]:
                self.mm_gated += 1
                continue
            err_before = float(np.linalg.norm(est[:2] - self.true_states[agent_id][:2]))
            self.estimates[agent_id], self.covariances[agent_id] = ekf.update_position(
                est, P, z, Rm)
            err_after = float(np.linalg.norm(
                self.estimates[agent_id][:2] - self.true_states[agent_id][:2]))
            self.mm_accepts += 1
            self.mm_gain_sum += err_before - err_after
            if err_after < err_before:
                self.mm_improved += 1
        self.refresh_estimated_cells()

    def range_update(self, macro_step, condition, variant="inflation",
                     log_journal=False, filter="ci"):
        # Per-step reset happens even on no-measurement early returns.
        self.ci_step_trace_ratio = [None] * self.base.num_agents
        self.ci_step_applied = [0] * self.base.num_agents
        if condition in ("loc_ekf_dead", "loc_perfect"):
            return [False] * self.base.num_agents
        if condition == "loc_ekf_sparse" and macro_step % 10 != 0:
            return [False] * self.base.num_agents
        ci_active = variant == "ci" and filter != "naive"
        effective_variant = "naive" if filter == "naive" else variant
        neighbors = self._measurement_neighbors()
        snapshot_states = [state.copy() for state in self.estimates]
        snapshot_covariances = [
            covariance.copy() for covariance in self.covariances
        ]
        self.ci_step_trace_ratio = [None] * self.base.num_agents
        self.ci_step_applied = [0] * self.base.num_agents
        step_ratios = [[] for _ in range(self.base.num_agents)]
        updated_agents = [False] * self.base.num_agents
        journal_nees = None
        if log_journal:
            journal_nees = [
                _pose_nees(
                    self.estimates[agent_id],
                    self.true_states[agent_id],
                    self.covariances[agent_id],
                )
                for agent_id in range(self.base.num_agents)
            ]
        for agent_id in range(self.base.num_agents):
            for neighbor_id in neighbors[agent_id]:
                distance = float(np.linalg.norm(
                    self.true_states[agent_id][:2]
                    - self.true_states[neighbor_id][:2]
                ))
                rng = _rng(
                    self.env_seed, 31, macro_step, agent_id, neighbor_id
                )
                measured = distance + rng.normal(
                    0.0, SIGMA_RANGE_M * self.range_scale
                )
                predicted_range = float(np.linalg.norm(
                    self.estimates[agent_id][:2]
                    - snapshot_states[neighbor_id][:2]
                ))
                innovation = float(measured) - predicted_range
                trace_ratio = None
                if ci_active:
                    trace_i = float(
                        np.trace(snapshot_covariances[agent_id])
                    )
                    trace_j = float(
                        np.trace(snapshot_covariances[neighbor_id])
                    )
                    trace_ratio = (
                        trace_i / trace_j if trace_j > 0.0 else float("inf")
                    )
                if log_journal:
                    trace_before = float(
                        np.trace(self.covariances[agent_id])
                    )
                    nees_before = journal_nees[agent_id]
                    mean_nees_before = _mean_finite(journal_nees)
                state, covariance, weight = ekf.update_range(
                    self.estimates[agent_id],
                    self.covariances[agent_id],
                    snapshot_states[neighbor_id],
                    snapshot_covariances[neighbor_id],
                    measured,
                    SIGMA_RANGE_M * self.range_scale,
                    variant=effective_variant,
                    filter=filter,
                )
                if log_journal:
                    nees_after = _pose_nees(
                        state, self.true_states[agent_id], covariance
                    )
                    journal_nees[agent_id] = nees_after
                    self.ci_journal.append({
                        "macro_step": int(macro_step),
                        "agent_id": int(agent_id),
                        "neighbor_id": int(neighbor_id),
                        "true_range_m": float(distance),
                        "estimated_range_m": float(predicted_range),
                        "measured_range_m": float(measured),
                        "innovation_m": float(innovation),
                        "trace_p_agent_before_m2": trace_before,
                        "trace_p_agent_after_m2": float(
                            np.trace(covariance)
                        ),
                        "nees_agent_before": float(nees_before),
                        "nees_agent_after": float(nees_after),
                        "mean_agent_nees_before": float(mean_nees_before),
                        "mean_agent_nees_after": float(
                            _mean_finite(journal_nees)
                        ),
                        "trace_ratio_i_over_j": (
                            "" if trace_ratio is None else float(trace_ratio)
                        ),
                        "omega_star": (
                            "" if weight is None or filter == "naive"
                            else float(weight)
                        ),
                        "applied": int(weight is not None),
                        "skip_reason": (
                            "" if weight is not None
                            else "no_candidate_reduces_trace"
                        ),
                    })
                if ci_active:
                    self.ci_candidate_count += 1
                    if weight is None:
                        self.ci_skipped_count += 1
                    else:
                        self.ci_applied_count += 1
                        self.ci_step_applied[agent_id] += 1
                        step_ratios[agent_id].append(trace_ratio)
                        self.ci_trace_ratios.append(trace_ratio)
                if weight is not None:
                    self.estimates[agent_id] = state
                    self.covariances[agent_id] = covariance
                    self.update_count += 1
                    updated_agents[agent_id] = True
        for agent_id, ratios in enumerate(step_ratios):
            if ratios:
                self.ci_step_trace_ratio[agent_id] = float(np.mean(ratios))
        self.refresh_estimated_cells()
        return updated_agents

    def log_macro_step(self, macro_step, neighbors, update_flags,
                       alpha_values, edge_targets, method_name, K,
                       chao_variant=None):
        coverage_true = coverage_percent(self.base)
        known = np.logical_or.reduce(self.base.local_seen_mask)
        obstacles = np.logical_or.reduce(self.base.local_obstacle_map)
        believed_visits = np.logical_or.reduce([
            values > 0 for values in self.base.local_visit_count
        ])
        known_traversable = known & ~obstacles
        coverage_belief = (
            100.0 * float(np.sum(known_traversable & believed_visits))
            / max(int(np.sum(known_traversable)), 1)
        )
        # Belief that the WHOLE grid is covered: unknown cells count as
        # traversable but unvisited until a local map marks them visited.
        believed_traversable = ~obstacles
        coverage_belief_whole = (
            100.0 * float(np.sum(believed_traversable & believed_visits))
            / max(int(np.sum(believed_traversable)), 1)
        )
        ci_skipped_frac = (
            self.ci_skipped_count / self.ci_candidate_count
            if self.ci_candidate_count else 0.0
        )
        alpha_max = 1.0 / (1.0 + K)
        sat_belief = (
            float(np.mean(np.asarray(alpha_values) >= 0.9 * alpha_max))
            if method_name == "Chao-U" and alpha_values else ""
        )
        sat_true = ""
        if method_name == "Chao-U":
            from estimators import richness

            true_known = ~self.base.obstacle_map
            total_pending = int(np.sum(
                true_known & (self.base.visit_count == 0)
            ))
            F1, F2 = richness.chao_u_components(
                self.base.visit_count, true_known, self.base.obstacle_map,
            )
            true_u = richness.chao_u(
                F1, F2, total_pending,
                variant=(chao_variant if chao_variant in ("bias", "bias_cap")
                         else "bias_cap"),
            )
            alpha_true = richness.alpha_from_U(
                true_u, richness.total_known(
                    true_known, self.base.obstacle_map
                ), K,
            )
            sat_true = float(alpha_true >= 0.9 * alpha_max)

        relative_errors = []
        for agent_id, agent_neighbors in enumerate(neighbors):
            for neighbor_id in agent_neighbors:
                if agent_id < neighbor_id:
                    estimated_relative = (
                        self.estimates[agent_id][:2]
                        - self.estimates[neighbor_id][:2]
                    )
                    true_relative = (
                        self.true_states[agent_id][:2]
                        - self.true_states[neighbor_id][:2]
                    )
                    relative_errors.append(
                        float(np.linalg.norm(estimated_relative - true_relative))
                    )
        relative_error = (
            float(np.mean(relative_errors)) if relative_errors else 0.0
        )
        self.relative_error_history.append(relative_error)
        mean_covariance = np.mean(self.covariances, axis=0)
        condition_number = float(np.linalg.cond(mean_covariance))
        self.condition_number_history.append(condition_number)
        edge_fraction = (
            float(np.mean(edge_targets)) if edge_targets else 0.0
        )
        map_misregistration_fraction = self._map_misregistration_fraction()
        confined_flags = confined_flags_per_agent(self.base, self.estimated_cells, component_cache=self._confined_component_cache)
        confined_agents = int(sum(confined_flags))
        measurement_neighbors = self._measurement_neighbors()
        for agent_id in range(self.base.num_agents):
            error = self.estimates[agent_id] - self.true_states[agent_id]
            error[2] = ekf.wrap_angle(error[2])
            covariance = self.covariances[agent_id]
            try:
                nees = float(error @ np.linalg.solve(covariance, error))
            except np.linalg.LinAlgError:
                nees = float("nan")
            _cur_tp = float(np.trace(covariance[:2, :2]))
            _prev_tp = self._prev_trace_P_xy[agent_id]
            _delta_tp = 0.0 if _prev_tp is None else (_cur_tp - _prev_tp)
            self._prev_trace_P_xy[agent_id] = _cur_tp
            self.trace.append({
                "macro_step": macro_step,
                "agent_id": agent_id,
                "trace_p_xy_m2": float(np.trace(covariance[:2, :2])),
                "var_theta_rad2": float(covariance[2, 2]),
                "sigma_theta_rad": float(np.sqrt(max(covariance[2, 2], 0.0))),
                "err_xy_m": float(np.linalg.norm(error[:2])),
                "err_theta_rad": float(error[2]),
                "nees": nees,
                "neighbor_count": len(neighbors[agent_id]),
                "measurement_neighbor_count": len(
                    measurement_neighbors[agent_id]
                ),
                "confined_agents": confined_agents,
                "is_confined": int(confined_flags[agent_id]),
                "is_mobile": int(not confined_flags[agent_id]),  # = not confined (planning state)
                "is_moving": int(self.moving_flags[agent_id]),  # true cell changed
                "pos_true_x": float(self.true_states[agent_id][0]),
                "pos_true_y": float(self.true_states[agent_id][1]),
                "pos_est_x": float(self.estimates[agent_id][0]),
                "pos_est_y": float(self.estimates[agent_id][1]),
                "err_xy": float(np.linalg.norm((self.estimates[agent_id]-self.true_states[agent_id])[:2])),
                "distance_cum": float(self._agent_distance_cum[agent_id]),
                "delta_distance": float(self._step_delta_distance[agent_id]),
                "trace_P_xy": _cur_tp,
                "delta_trace_P_xy": _delta_tp,
                "n_mobile": int(self.base.num_agents - confined_agents),
                "n_confined": int(confined_agents),
                "update_flag": int(update_flags[agent_id]),
                "coverage_true": coverage_true,
                "coverage_belief": coverage_belief,
                "coverage_belief_whole": coverage_belief_whole,
                "ci_skipped_frac": ci_skipped_frac,
                "ci_trace_ratio": (
                    self.ci_step_trace_ratio[agent_id]
                    if self.ci_step_trace_ratio[agent_id] is not None
                    else ""
                ),
                "ci_updates_applied": self.ci_step_applied[agent_id],
                "sat_frac_chao_belief": sat_belief,
                "sat_frac_chao_true": sat_true,
                "relative_error_inter_agents_m": relative_error,
                "map_misregistration_frac": map_misregistration_fraction,
                "edge_targeting_frac": edge_fraction,
                "frontier_fallback": int(
                    self.last_fallback_flags[agent_id]
                ),
                "safety_stop_frac": (
                    self.safety_stop_count / self.translation_count
                    if self.translation_count else 0.0
                ),
                "t_phys_total_s": self.physical_time_s,
                "cond_p_bar": condition_number,
            })


def run_localization_episode(method_name, info_model, run_index, env_seed,
                             loc_condition, fov_radius=5,
                             K=0.5, grid_size=100, num_agents=6,
                             obstacle_ratio=0.05, max_steps=10000,
                             comm_range=None,
                             chao_variant=None, decision="hyperbolic",
                             tau=None, range_variant="inflation",
                             filter="ci",
                             init_covariance=None, noise_scale=1.0,
                             range_scale=1.0, map_obstacle_rule="V2",
                             range_measurement_range_m=None,
                             loc_error_epsilon=None,
                             return_trace=True,
                             return_rmse_series=False,
                             return_ci_journal=False,
                             return_maps=False,
                             sample_signal_every=0,
                             map_match=None, rendezvous=None,
                             heading_bias=0.0):
    if loc_condition not in CONDITIONS:
        raise ValueError(
            f"loc_condition must be one of {', '.join(CONDITIONS)}"
        )
    if grid_size != GRID_ROWS or grid_size != GRID_COLS:
        raise ValueError("localization requires the configured 100x100 grid")
    perfect = loc_condition == "loc_perfect"
    if perfect:
        # Perfect-localization control: exact initial pose, zero process
        # noise, and no range updates. It uses the SAME localization
        # simulation and policy view as the EKF conditions.
        init_covariance = np.zeros((3, 3), dtype=np.float64)
        noise_scale = 0.0
        range_scale = 0.0
        sigma_p_m = 0.0
        sigma_psi_rad = 0.0
        epsilon_out = None
    elif loc_error_epsilon is not None:
        loc_error_epsilon = float(loc_error_epsilon)
        if not math.isfinite(loc_error_epsilon) or loc_error_epsilon <= 0:
            raise ValueError("loc_error_epsilon must be finite and positive")
        try:
            sigma_p_m, sigma_psi_rad = LOCALIZATION_SIGMA_PAIRS[
                loc_error_epsilon
            ]
        except KeyError as error:
            raise ValueError(
                "loc_error_epsilon must be one of "
                f"{sorted(LOCALIZATION_SIGMA_PAIRS)}"
            ) from error
        epsilon_out = loc_error_epsilon
    else:
        sigma_p_m = SIGMA_P_M * noise_scale
        sigma_psi_rad = SIGMA_PSI_RAD * noise_scale
        epsilon_out = LOCALIZATION_ERROR_EPSILON * noise_scale
    base = GridEnv(
        grid_size=grid_size, num_agents=num_agents,
        obstacle_ratio=obstacle_ratio, seed=env_seed,
        info_model=info_model,
        comm_range=fov_radius if comm_range is None else comm_range,
    )
    map_sha256 = __import__("hashlib").sha256(
        np.ascontiguousarray(base.obstacle_map, dtype=np.uint8).tobytes()
    ).hexdigest()
    world = _LocalizationWorld(
        base, env_seed, init_covariance=init_covariance,
        noise_scale=noise_scale, range_scale=range_scale,
        map_obstacle_rule=map_obstacle_rule,
        range_measurement_range_m=range_measurement_range_m,
        sigma_p_m=sigma_p_m, sigma_psi_rad=sigma_psi_rad,
        heading_bias=heading_bias,
    )
    policies = [
        build_policy(
            method_name,
            seed=policy_seed_for(env_seed, agent_id),
            fov_radius=fov_radius, K=K,
            chao_variant=chao_variant, decision=decision, tau=tau,
        )
        for agent_id in range(num_agents)
    ]

    coverage_history = [coverage_percent(base)]
    alpha_values = []
    rendezvous_steps = 0
    rmse_series = []
    distance_series = []
    fleet_distance_series = []
    series_steps = []
    rmse_square_sum = 0.0
    rmse_count = 0
    cumulative_distance = (
        np.zeros(num_agents, dtype=np.float64)
        if return_rmse_series else None
    )
    previous_true_xy = (
        [state[:2].copy() for state in world.true_states]
        if return_rmse_series else None
    )
    t0 = time.time()
    decision_time_s = 0.0
    signal_samples = []
    rv_cfg = None
    rv_state = None
    if rendezvous and loc_condition in ("loc_ekf_dense", "loc_ekf_sparse"):
        rv_cfg = dict(tau=16.0, timeout=150, cooldown=300, age_penalty=0.01)
        if isinstance(rendezvous, dict):
            rv_cfg.update(rendezvous)
    mm_cfg = None
    if map_match:
        mm_cfg = dict(every=5, window=8, min_age=200, min_overlap=40,
                      min_tp=3, margin=2, sigma_q=0.5, gate_chi2=13.8,
                      fov_radius=fov_radius)
        if isinstance(map_match, dict):
            mm_cfg.update(map_match)
    for macro_step in range(1, max_steps + 1):
        world.current_macro_step = macro_step
        rendezvous_steps += int(world.fuse_true_neighbors() > 0)
        world.refresh_estimated_cells()
        actions = []
        macro_alpha_values = []
        edge_targets = []
        fallback_flags = world.policy_view.frontier_fallback_last
        for flag_slot in range(len(fallback_flags)):
            fallback_flags[flag_slot] = False
        for agent_id, policy in enumerate(policies):
            _t_dec = time.perf_counter()
            action, _, _, alpha_value = policy.select_action(
                world.policy_view, agent_id
            )
            decision_time_s += time.perf_counter() - _t_dec
            if rv_cfg is not None:
                if rv_state is None:
                    rv_state = [dict(active=False, target=None, start=0,
                                     cooldown=0, contacts={}, episodes=0,
                                     steps=0)
                                for _ in range(world.base.num_agents)]
                rv_action = _rendezvous_action(
                    world, agent_id, macro_step, rv_cfg, rv_state)
                if rv_action is not None:
                    action = rv_action
            actions.append(action)
            if alpha_value is not None:
                alpha_values.append(float(alpha_value))
                macro_alpha_values.append(float(alpha_value))
            row, col = world.estimated_cells[agent_id]
            dr, dc = base.DELTAS[action]
            target_row, target_col = row + dr, col + dc
            edge_targets.append(
                action != 4
                and 0 <= target_row < GRID_ROWS
                and 0 <= target_col < GRID_COLS
                and (
                    target_row in (0, GRID_ROWS - 1)
                    or target_col in (0, GRID_COLS - 1)
                )
            )
        world.decision_count += len(actions)
        world.edge_target_count += sum(edge_targets)
        world.last_fallback_flags = [bool(flag) for flag in fallback_flags]
        world.fallback_decision_count += sum(world.last_fallback_flags)
        world.action_trajectory.append(list(actions))
        world.move_macro_step(actions, macro_step)
        if sample_signal_every and macro_step % sample_signal_every == 0:
            # Remaining-work signals vs truth (pure logging).
            from estimators import richness
            true_uncovered = (
                (100.0 - world.coverage_trajectory[-1]) / 100.0
                * world.base.traversable
            )
            for agent_id in range(world.base.num_agents):
                info = world.base.get_local_info(agent_id)
                pend = int(world.base.get_total_pending(agent_id))
                F1s, F2s = richness.chao_u_components(
                    info["visit"], info["known"], info["obs"])
                n_known = richness.total_known(info["known"], info["obs"])
                signal_samples.append({
                    "macro_step": macro_step, "agent_id": agent_id,
                    "coverage_true": world.coverage_trajectory[-1],
                    "true_uncovered": true_uncovered,
                    "n_known": n_known, "u_pending": pend,
                    "F1": F1s, "F2": F2s,
                    "u_chao_raw": F1s * (F1s - 1.0) / (2.0 * (F2s + 1.0)),
                })
        if return_rmse_series:
            current_true_xy = [
                state[:2].copy() for state in world.true_states
            ]
            cumulative_distance += np.asarray([
                np.linalg.norm(current - previous)
                for current, previous in zip(
                    current_true_xy, previous_true_xy
                )
            ])
            previous_true_xy = current_true_xy
        neighbors = world._neighbors()
        world.neighbor_opportunities += sum(
            len(agent_neighbors)
            for agent_neighbors in world._measurement_neighbors()
        )
        update_flags = world.range_update(
            macro_step, loc_condition, range_variant,
            log_journal=return_ci_journal, filter=filter,
        )
        if map_match and loc_condition != "loc_perfect":
            world.map_match_update(macro_step, mm_cfg)
        if rv_cfg is not None and rv_state is not None:
            _rendezvous_record_contacts(world, macro_step, rv_state)
        if not return_rmse_series:
            world.log_macro_step(
                macro_step, neighbors, update_flags, macro_alpha_values,
                edge_targets, method_name, K, chao_variant=chao_variant,
            )
        else:
            errors = np.asarray([
                np.linalg.norm(
                    world.estimates[agent_id][:2]
                    - world.true_states[agent_id][:2]
                )
                for agent_id in range(num_agents)
            ], dtype=np.float64)
            rmse_series.append(float(np.sqrt(np.mean(errors ** 2))))
            distance_series.append(float(np.mean(cumulative_distance)))
            fleet_distance_series.append(float(np.sum(cumulative_distance)))
            series_steps.append(int(macro_step))
            rmse_square_sum += float(np.sum(errors ** 2))
            rmse_count += int(errors.size)
        coverage_history.append(coverage_percent(base))
        if coverage_history[-1] >= 100.0:
            break

    wall_time = time.time() - t0
    # Threshold convention: coverage_history[k] is the true coverage
    # AFTER macro-step k, so steps_to_threshold already returns the first
    # macro-step at which the threshold is reached. The former "-1"
    # correction reported k-1 (verified on seed 0: trace 2296, CSV 2295)
    # and is removed. Locked CSVs keep their own convention (<=1 step).
    steps_90 = steps_to_threshold(coverage_history, 90)
    censored = steps_90 is None
    steps_95 = steps_to_threshold(coverage_history, 95)
    steps_99 = steps_to_threshold(coverage_history, 99)
    t_phys_to_90 = (
        world.physical_time_trajectory[int(steps_90)]
        if not censored else None
    )
    executed_steps = len(world.coverage_trajectory) - 1
    n_moving = np.asarray(world.n_moving_history, dtype=np.float64)
    t90_index = (int(steps_90) if not censored else len(n_moving))
    v6_fields = {
        "filter": filter,
        "threshold_convention": "first_macro_step_v6",
        "moving_n_final": (float(n_moving[-1]) if n_moving.size else None),
        "moving_n_last100": (float(np.mean(n_moving[-100:]))
                             if n_moving.size else None),
        "moving_agent_step_frac": (float(np.mean(n_moving)) / num_agents
                                   if n_moving.size else None),
        "moving_frac_post_t90": (
            float(np.mean(n_moving[t90_index:])) / num_agents
            if n_moving[t90_index:].size else None),
        "fallback_frac": (world.fallback_decision_count / world.decision_count
                          if world.decision_count else None),
        # Computational cost
        "decision_time_s": decision_time_s,
        "decision_time_us": (1e6 * decision_time_s / world.decision_count
                             if world.decision_count else None),
        "astar_calls": int(getattr(world, "astar_calls", 0)),
        "astar_per_decision": (
            getattr(world, "astar_calls", 0) / world.decision_count
            if world.decision_count else None),
        "signal_samples": signal_samples if sample_signal_every else None,
        # Scan-to-map position fix
        "map_match": bool(map_match),
        "rendezvous": rv_cfg is not None,
        "rv_episodes": (sum(a["episodes"] for a in rv_state) if rv_state else 0),
        "rv_step_frac": (sum(a["steps"] for a in rv_state) / world.decision_count
                         if rv_state and world.decision_count else 0.0),
        "mm_attempts": world.mm_attempts, "mm_accepts": world.mm_accepts,
        "mm_gated": world.mm_gated, "mm_zero_shift": world.mm_zero,
        "mm_improved": world.mm_improved,
        "mm_mean_gain_m": (world.mm_gain_sum / world.mm_accepts
                           if world.mm_accepts else None),
    }
    if return_rmse_series:
        return {
            "method": method_name,
            "info_model": info_model,
            "run": run_index,
            "env_seed": env_seed,
            "steps_90": max_steps if censored else int(steps_90),
            "steps_95": max_steps if steps_95 is None else int(steps_95),
            "steps_99": max_steps if steps_99 is None else int(steps_99),
            "censored": censored,
            "steps_executed": executed_steps,
            "final_coverage": coverage_history[-1],
            "final_coverage_true": coverage_history[-1],
            "loc_condition": loc_condition,
            "localization_variant": range_variant,
            "map_obstacle_rule": map_obstacle_rule,
            "loc_error_epsilon": epsilon_out,
            "range_measurement_range_m": world.range_measurement_range_m,
            "num_agents": num_agents,
            "wall_time_s": wall_time,
            "rmse_xy_m": (
                float(np.sqrt(rmse_square_sum / rmse_count))
                if rmse_count else None
            ),
            "step_series": series_steps,
            "rmse_series": rmse_series,
            "distance_series": distance_series,
            "fleet_distance_series": fleet_distance_series,
            "ci_journal": world.ci_journal if return_ci_journal else None,
            **v6_fields,
        }
    errors = np.asarray([
        [row["err_xy_m"], row["err_theta_rad"]]
        for row in world.trace
    ], dtype=np.float64)
    nees_values = np.asarray([
        row["nees"] for row in world.trace
    ], dtype=np.float64)
    finite_nees = nees_values[np.isfinite(nees_values)]
    if return_maps:
        globals()["_LAST_FINAL_MAPS"] = {
            i: (base.local_seen_mask[i].copy(),
                base.local_obstacle_map[i].copy(),
                base.local_visit_count[i].copy())
            for i in range(num_agents)
        }
        globals()["_LAST_TRAVERSABLE"] = int(base.traversable)
        globals()["_LAST_TRUE_VISITED"] = (base.visit_count > 0).copy()
    return {
        "method": method_name,
        "info_model": info_model,
        "run": run_index,
        "env_seed": env_seed,
        "steps_90": max_steps if censored else steps_90,
        "steps_95": max_steps if steps_95 is None else steps_95,
        "steps_99": max_steps if steps_99 is None else steps_99,
        "censored": censored,
        "success_90": 0.0 if censored else 100.0,
        "overlap": overlap_ratio(base),
        "final_U": float(np.sum(base.visit_count[~base.obstacle_map] == 0)),
        "final_coverage": coverage_history[-1],
        "alpha_mean": float(np.mean(alpha_values)) if alpha_values else None,
        "alpha_sat_frac": (
            float(np.mean(np.asarray(alpha_values) >= 0.9 / (1.0 + K)))
            if method_name == "Chao-U" and alpha_values else None
        ),
        "chao_version": (chao_variant if chao_variant else ("bias_cap" if method_name == "Chao-U" else "")),
        "decision": decision,
        "fov_radius": float(fov_radius),
        "obstacle_ratio": float(obstacle_ratio),
        "num_agents": num_agents,
        "comm_range": base.comm_range,
        "p_miss": 0.0,
        "sigma_loc": 0.0,
        "map_sha256": map_sha256,
        "fusion_events": base.fusion_events_count,
        "rendezvous_steps": rendezvous_steps,
        "wall_time_s": wall_time,
        "loc_condition": loc_condition,
        "localization_variant": range_variant,
        "steps_executed": executed_steps,
        "final_coverage_true": coverage_history[-1],
        "final_coverage_belief": (
            world.trace[-1]["coverage_belief"] if world.trace else 0.0
        ),
        "map_obstacle_rule": map_obstacle_rule,
        "loc_error_epsilon": epsilon_out,
        "sigma_p_m": sigma_p_m,
        "sigma_psi_rad": sigma_psi_rad,
        "heading_bias_kappa": float(heading_bias),
        "range_measurement_range_m": world.range_measurement_range_m,
        "safety_stop_frac": (
            world.safety_stop_count / world.translation_count
            if world.translation_count else 0.0
        ),
        "t_phys_total_s": world.physical_time_s,
        "t_phys_to_90_s": (
            float(t_phys_to_90) if t_phys_to_90 is not None else None
        ),
        "rmse_xy_m": float(np.sqrt(np.mean(errors[:, 0] ** 2)))
        if errors.size else 0.0,
        "rmse_xy_m_final": float(np.sqrt(np.mean(
            np.square([
                np.linalg.norm(
                    world.estimates[agent_id][:2]
                    - world.true_states[agent_id][:2]
                )
                for agent_id in range(num_agents)
            ])
        ))),
        "trace_p_xy_final_m2": float(np.mean([
            np.trace(covariance[:2, :2])
            for covariance in world.covariances
        ])),
        "anees_mean": (
            float(np.mean(finite_nees)) if finite_nees.size else None
        ),
        "anees_median": (
            float(np.median(finite_nees)) if finite_nees.size else None
        ),
        "nees_gt_chi2_99_frac": (
            float(np.mean(finite_nees > chi2.ppf(0.99, df=3)))
            if finite_nees.size else None
        ),
        "steps_belief_done": next((
            int(row["macro_step"]) for row in world.trace
            if row["coverage_belief"] >= 99.9
        ), None),
        "belief_done_censored": int(not any(
            row["coverage_belief"] >= 99.9 for row in world.trace
        )),
        "final_coverage_true_at_belief_done": next((
            float(row["coverage_true"]) for row in world.trace
            if row["coverage_belief"] >= 99.9
        ), None),
        "steps_all_confined": next((
            int(row["macro_step"]) for row in world.trace
            if row["confined_agents"] == num_agents
        ), None),
        "rmse_theta_rad": float(np.sqrt(np.mean(errors[:, 1] ** 2)))
        if errors.size else 0.0,
        "update_rate": (
            world.update_count / world.neighbor_opportunities
            if world.neighbor_opportunities else 0.0
        ),
        "update_opportunities": world.neighbor_opportunities,
        "updates_per_agent_step": (
            world.update_count / world.decision_count
            if world.decision_count else 0.0
        ),
        "mean_neighbors": (
            float(np.mean([row["neighbor_count"] for row in world.trace]))
            if world.trace else 0.0
        ),
        "mean_measurement_neighbors": (
            float(np.mean([
                row["measurement_neighbor_count"] for row in world.trace
            ])) if world.trace else 0.0
        ),
        "localization_trace": world.trace if return_trace else None,
        "ci_journal": world.ci_journal if return_ci_journal else None,
        "cell_trajectory": world.cell_trajectory,
        "coverage_trajectory": world.coverage_trajectory,
        "action_trajectory": world.action_trajectory,
        "coverage_belief": (
            world.trace[-1]["coverage_belief"] if world.trace else 0.0
        ),
        "coverage_belief_whole": (
            world.trace[-1]["coverage_belief_whole"] if world.trace else 0.0
        ),
        "ci_skipped_frac": (
            world.ci_skipped_count / world.ci_candidate_count
            if world.ci_candidate_count else 0.0
        ),
        "ci_trace_ratio_n": len(world.ci_trace_ratios),
        "ci_trace_ratio_mean": (
            float(np.mean(world.ci_trace_ratios))
            if world.ci_trace_ratios else None
        ),
        "ci_trace_ratio_median": (
            float(np.median(world.ci_trace_ratios))
            if world.ci_trace_ratios else None
        ),
        "map_misregistration_frac": world._map_misregistration_fraction(),
        "confined_agents": world._confined_agent_count(),
        "sat_frac_chao_true": (
            float(np.mean([
                row["sat_frac_chao_true"] for row in world.trace
                if row["sat_frac_chao_true"] != ""
            ])) if method_name == "Chao-U" else None
        ),
        "edge_targeting_frac": (
            world.edge_target_count / world.decision_count
            if world.decision_count else 0.0
        ),
        "relative_error_inter_agents_m": (
            float(np.mean(world.relative_error_history))
            if world.relative_error_history else 0.0
        ),
        "cond_p_bar_max": (
            max(world.condition_number_history)
            if world.condition_number_history else 0.0
        ),
        **v6_fields,
    }
