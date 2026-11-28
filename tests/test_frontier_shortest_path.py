"""The fast frontier search (A*) moves along a shortest path to the nearest
believed-unvisited cell, as the reference breadth-first search would."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import GridEnv
from experiments.localization import _LocalizationWorld
from policies.factory import build_policy
from utils.seed_manager import policy_seed_for

MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}


def distance_to_target(start, targets, obstacles):
    """Breadth-first distance from start to the nearest target cell (-1 if none)."""
    if targets[start]:
        return 0
    rows, cols = targets.shape
    seen = np.zeros_like(targets)
    seen[start] = True
    frontier = [start]
    depth = 0
    while frontier:
        depth += 1
        nxt = []
        for r, c in frontier:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols and not seen[rr, cc] \
                        and not obstacles[rr, cc]:
                    if targets[rr, cc]:
                        return depth
                    seen[rr, cc] = True
                    nxt.append((rr, cc))
        frontier = nxt
    return -1


def test_frontier_step_is_on_a_shortest_path():
    checked = 0
    for map_seed in range(4):
        env_seed = 1000 * map_seed
        base = GridEnv(grid_size=100, num_agents=6, obstacle_ratio=0.05,
                       seed=env_seed, info_model="comm_limited", comm_range=5)
        world = _LocalizationWorld(
            base, env_seed, init_covariance=np.zeros((3, 3)), noise_scale=0.0,
            range_scale=0.0, sigma_p_m=0.0, sigma_psi_rad=0.0,
            map_obstacle_rule="V2")
        view = world.policy_view
        policies = [build_policy("Frontier", seed=policy_seed_for(env_seed, a),
                                 fov_radius=5) for a in range(6)]
        for step in range(1, 61):
            world.current_macro_step = step
            world.fuse_true_neighbors()
            world.refresh_estimated_cells()
            actions = []
            for agent, policy in enumerate(policies):
                action, _, mode, _ = policy.select_action(view, agent)
                actions.append(action)
                if agent != 0 or mode != "explore":
                    continue
                targets = view.get_local_unvisited_mask(0)
                obstacles = view.get_obstacle_knowledge(0)
                r, c = view.agent_positions[0]
                d0 = distance_to_target((r, c), targets, obstacles)
                if d0 <= 0:
                    continue
                dr, dc = MOVES[action]
                assert distance_to_target((r + dr, c + dc), targets,
                                          obstacles) == d0 - 1
                checked += 1
            world.move_macro_step(actions, step)
    assert checked > 50
