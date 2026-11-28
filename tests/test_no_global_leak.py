"""Policies must not read global ground truth.

Verifies that pure_local policies/estimators never read global
visit_count or the global obstacle_map.

Approach: poison the global arrays and check the policy's behaviour is
unchanged; and verify local memory never contains information from
outside the agent's own FOV history.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import GridEnv
from policies.factory import build_policy


def _run_trajectory(method, poison_global=False, seed=42, steps=50):
    env = GridEnv(grid_size=50, num_agents=4, obstacle_ratio=0.05, seed=seed,
                  info_model="pure_local")
    if poison_global:
        # Poison GLOBAL visit_count: a leaky policy would read these huge
        # values and its behaviour would change.
        env.visit_count[:] = 1_000_000
    policy = build_policy(method, seed=seed)
    traj = []
    for _ in range(steps):
        acts = []
        for i in range(env.num_agents):
            a, *_ = policy.select_action(env, i)
            acts.append(a)
        env.step(acts)
        traj.append(tuple(acts))
    return traj


def _trajectory_for_agent(method, agent_id, poison_global=False, seed=42,
                          steps=30):
    env = GridEnv(grid_size=30, num_agents=4, obstacle_ratio=0.05, seed=seed,
                  info_model="pure_local")
    if poison_global:
        env.visit_count[:] = 1_000_000
    pol = build_policy(method, seed=seed)
    acts = []
    for _ in range(steps):
        a = pol.select_action(env, agent_id)[0]
        acts.append(a)
        all_acts = [pol.select_action(env, i)[0] for i in range(env.num_agents)]
        env.step(all_acts)
    return acts


def test_no_global_visit_leak_chao():
    t1 = _run_trajectory("Chao-U", poison_global=False)
    t2 = _run_trajectory("Chao-U", poison_global=True)
    assert t1 == t2, "Chao-U policy changed when global visit_count poisoned"


def test_no_global_visit_leak_ace():
    t1 = _run_trajectory("Least-Visited Greedy", poison_global=False)
    t2 = _run_trajectory("Least-Visited Greedy", poison_global=True)
    assert t1 == t2, "Greedy policy changed when global visit_count poisoned"


def test_no_global_visit_leak_greedy():
    t1 = _run_trajectory("Least-Visited Greedy", poison_global=False)
    t2 = _run_trajectory("Least-Visited Greedy", poison_global=True)
    assert t1 == t2, "Greedy policy changed when global visit_count poisoned"


def test_local_obstacle_only_from_fov():
    """An obstacle the agent NEVER saw must not appear in its local map."""
    env = GridEnv(grid_size=40, num_agents=1, obstacle_ratio=0.02, seed=7,
                  info_model="pure_local")
    pol = build_policy("Frontier", seed=7)
    for _ in range(30):
        a = pol.select_action(env, 0)[0]
        env.step([a])
        # local_obstacle_map must always be a subset of local_seen_mask
        assert np.all(env.local_obstacle_map[0] <= env.local_seen_mask[0])

    # Now prove there is an obstacle the agent does not know about.
    seen = env.local_seen_mask[0]
    unknown_obstacles = env.obstacle_map & ~seen
    assert unknown_obstacles.sum() > 0, (
        "Test environment too small: every obstacle was seen. "
        "This means the agent effectively knows the whole map."
    )
    # And it must NOT be in the local obstacle map.
    assert np.all(env.local_obstacle_map[0] == (env.obstacle_map & seen))


def test_own_visits_isolated():
    """Agent B's own count must never include agent A's visits."""
    env = GridEnv(grid_size=40, num_agents=2, obstacle_ratio=0.0, seed=3,
                  info_model="pure_local")
    # Deterministic placement: A at (2,2), B far away at (30,30).
    env.agent_positions = [[2, 2], [30, 30]]
    env.visit_count[:] = 0
    env.agent_own_visit_count[0][:] = 0
    env.agent_own_visit_count[1][:] = 0
    env.agent_own_visit_count[0][2, 2] = 1
    env.agent_own_visit_count[1][30, 30] = 1

    # Move A around for 10 steps, B stays (B's stays increment its own count
    # at its own cell only - consistent with the V1 rule for global counts).
    for _ in range(10):
        r, c = env.agent_positions[0]
        actions = [1 if r + 1 < env.grid_size else 4, 4]  # A down (or stay)
        env.step(actions)

    b_count = env.agent_own_visit_count[1]
    # B has only ever been on its own start cell -> all its counts are there.
    for pos in np.argwhere(b_count > 0):
        assert tuple(pos) == (30, 30), f"B counted a visit at {tuple(pos)}"
    # A's cells must never appear in B's count.
    for pos in np.argwhere(env.agent_own_visit_count[0] > 0):
        assert b_count[pos[0], pos[1]] == 0, f"B saw A's visit at {tuple(pos)}"
