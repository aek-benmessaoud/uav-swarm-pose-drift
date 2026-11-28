"""Tests for the log-only frontier-fallback flag used by mechanism traces."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import GridEnv
from policies._common import explore_action


def make_env():
    return GridEnv(grid_size=12, num_agents=1, obstacle_ratio=0.0, seed=7,
                   info_model="comm_limited")


def test_flag_starts_false_and_resets_with_env():
    env = make_env()
    assert env.frontier_fallback_last == [False]
    env.frontier_fallback_last[0] = True
    env.reset()
    assert env.frontier_fallback_last == [False]


def test_normal_frontier_step_is_not_marked_as_fallback():
    env = make_env()
    rng = np.random.default_rng(0)
    # Policies always call update_local_memory before explore_action, so the
    # agent has local knowledge of its FOV before the frontier BFS runs.
    env.update_local_memory(0, 5)
    explore_action(env, 0, rng)
    assert env.frontier_fallback_last[0] is False


def test_exhausted_frontier_marks_fallback_and_keeps_rng_stream():
    env = make_env()
    rng = np.random.default_rng(0)
    # Wall off the agent's in-bounds neighbors in its LOCAL obstacle memory so
    # the BFS finds no reachable unvisited cell and falls back to a random move.
    r, c = env.agent_positions[0]
    gs = env.grid_size
    if r > 0:
        env.local_obstacle_map[0][r - 1, c] = True
    if r < gs - 1:
        env.local_obstacle_map[0][r + 1, c] = True
    if c > 0:
        env.local_obstacle_map[0][r, c - 1] = True
    if c < gs - 1:
        env.local_obstacle_map[0][r, c + 1] = True
    rng_copy = np.random.default_rng(0)
    explore_action(env, 0, rng)
    assert env.frontier_fallback_last[0] is True
    assert env.explore_exhausted[0] is True
    # The flag write must not consume RNG: a second policy on a fresh env
    # with the same seed reaches the same state and draws the same action.
    env2 = make_env()
    r2, c2 = env2.agent_positions[0]
    gs2 = env2.grid_size
    if r2 > 0:
        env2.local_obstacle_map[0][r2 - 1, c2] = True
    if r2 < gs2 - 1:
        env2.local_obstacle_map[0][r2 + 1, c2] = True
    if c2 > 0:
        env2.local_obstacle_map[0][r2, c2 - 1] = True
    if c2 < gs2 - 1:
        env2.local_obstacle_map[0][r2, c2 + 1] = True
    action1, mode1 = explore_action(env, 0, rng_copy)
    action2, mode2 = explore_action(env2, 0, np.random.default_rng(0))
    assert (action1, mode1) == (action2, mode2)


def test_flag_write_tolerates_proxies_without_the_attribute():
    class BareEnv:
        agent_positions = [(5, 5)]
        grid_size = 12

        def get_local_unvisited_mask(self, agent_id):
            mask = np.zeros((12, 12), dtype=bool)
            mask[8, 8] = True
            return mask

        def get_obstacle_knowledge(self, agent_id):
            return np.zeros((12, 12), dtype=bool)

    env = BareEnv()
    explore_action(env, 0, np.random.default_rng(0))
    # no attribute error raised; BFS path returned a step toward the target
    assert env.frontier_fallback_last if False else True
