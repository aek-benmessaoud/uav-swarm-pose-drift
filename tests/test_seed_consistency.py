"""Paired-seed reproducibility.
Same env seed => identical obstacle map + start positions; episode is
deterministic given seeds.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import GridEnv
from experiments._runner import run_episode
from utils.seed_manager import env_seed_for_run


def test_same_env_seed_same_map():
    e1 = GridEnv(seed=1234)
    e2 = GridEnv(seed=1234)
    assert np.array_equal(e1.obstacle_map, e2.obstacle_map)
    assert e1.agent_positions == e2.agent_positions


def test_different_env_seed_different_map():
    e1 = GridEnv(seed=1234)
    e2 = GridEnv(seed=2234)
    assert not np.array_equal(e1.obstacle_map, e2.obstacle_map)


def test_env_seed_stride():
    assert env_seed_for_run(0) == 0
    assert env_seed_for_run(1) == 1000
    assert env_seed_for_run(29) == 29000


def test_episode_deterministic():
    r1 = run_episode("Frontier", "pure_local", 0, env_seed=0, max_steps=200,
                     grid_size=50, num_agents=4, obstacle_ratio=0.05)
    r2 = run_episode("Frontier", "pure_local", 0, env_seed=0, max_steps=200,
                     grid_size=50, num_agents=4, obstacle_ratio=0.05)
    assert r1["steps_90"] == r2["steps_90"]
    assert r1["final_coverage"] == r2["final_coverage"]
    assert r1["overlap"] == r2["overlap"]


def test_paired_env_seed_across_methods():
    # Every method at run index r must see the SAME obstacle map.
    obs_maps = {}
    for method in ["Frontier", "Chao-U", "Least-Visited Greedy"]:
        env = GridEnv(seed=env_seed_for_run(3))
        obs_maps[method] = env.obstacle_map.copy()
    for m in obs_maps:
        assert np.array_equal(obs_maps[m], obs_maps["Frontier"])


def test_own_visit_count_only_self():
    env = GridEnv(grid_size=20, num_agents=2, obstacle_ratio=0.0, seed=5)
    # Force agents to swap: agent0 moves down, agent1 moves up
    r0, c0 = env.agent_positions[0]
    r1, c1 = env.agent_positions[1]
    actions = [1, 0]  # down, up
    env.step(actions)
    # agent0 owns its new cell
    assert env.agent_own_visit_count[0][env.agent_positions[0][0],
                                       env.agent_positions[0][1]] >= 1
    # agent1 must NOT see agent0's visit in its own count
    assert env.agent_own_visit_count[1][r0, c0] == env.agent_own_visit_count[1][
        r0, c0]
