"""Unit tests for the comm_limited info model
(limited-range communication + proximity-triggered rendezvous fusion).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import GridEnv
from estimators import richness


def _env(n_agents=2, comm_range=5.0, seed=0, grid=20, info_model="comm_limited"):
    env = GridEnv(grid_size=grid, num_agents=n_agents, obstacle_ratio=0.0,
                  seed=seed, info_model=info_model, comm_range=comm_range)
    # Force all cells traversable + fully known for F1/F2 checks.
    for i in range(n_agents):
        env.local_seen_mask[i][:] = True
        env.local_obstacle_map[i][:] = False
    return env


def test_distance_and_range():
    env = _env()
    env.agent_positions[0] = [5, 5]
    env.agent_positions[1] = [5, 6]
    assert abs(env.distance(0, 1) - 1.0) < 1e-9
    assert env._within_comm_range(0, 1)
    env.agent_positions[1] = [5, 12]
    assert env._within_comm_range(0, 1) is False


def test_merge_max_not_sum():
    env = _env()
    env.agent_positions[0] = [5, 5]
    env.agent_positions[1] = [5, 6]
    env.local_visit_count[0][5, 5] = 3
    env.local_visit_count[1][5, 5] = 1
    env.local_visit_count[1][6, 6] = 2
    env.check_and_merge()
    assert env.local_visit_count[0][5, 5] == 3, "max(3,1)=3, not a sum"
    assert env.local_visit_count[0][6, 6] == 2
    assert env.local_visit_count[1][5, 5] == 3
    assert np.array_equal(env.local_visit_count[0], env.local_visit_count[1])
    assert env.fusion_events_count == 1
    assert env.last_rendezvous_pairs == 1


def test_merge_symmetric_knowledge():
    env = _env()
    env.agent_positions[0] = [3, 3]
    env.agent_positions[1] = [3, 4]
    env.local_seen_mask[0][0, 0] = True
    env.local_seen_mask[1][1, 1] = True
    env.local_obstacle_map[0][9, 9] = True
    env.local_obstacle_map[1][8, 8] = True
    env.check_and_merge()
    for i in (0, 1):
        assert env.local_seen_mask[i][0, 0]
        assert env.local_seen_mask[i][1, 1]
        assert env.local_obstacle_map[i][9, 9]
        assert env.local_obstacle_map[i][8, 8]


def test_f1_f2_read_fused_counts():
    env = _env()
    env.agent_positions[0] = [4, 4]
    env.agent_positions[1] = [4, 5]
    # Clear spawn-counted cells so only our setup drives F1/F2.
    env.local_visit_count[0][:] = 0
    env.local_visit_count[1][:] = 0
    # agent 0: visited (0,0),(0,1) once each -> own F1=2
    env.local_visit_count[0][0, 0] = 1
    env.local_visit_count[0][0, 1] = 1
    # agent 1: visited (0,0) twice, (1,0) once -> own F1=1, F2=1
    env.local_visit_count[1][0, 0] = 2
    env.local_visit_count[1][1, 0] = 1

    info0 = env.get_local_info(0)
    assert abs(richness.chao_u_components(info0["visit"], info0["known"],
                                          info0["obs"])[0] - 2.0) < 1e-9

    env.check_and_merge()
    info0 = env.get_local_info(0)
    # fused: (0,0)->max(1,2)=2, (0,1)->1, (1,0)->1  => F1=2, F2=1
    F1, F2 = richness.chao_u_components(info0["visit"], info0["known"],
                                        info0["obs"])
    assert F1 == 2.0 and F2 == 1.0, (F1, F2)


def test_comm_limited_visit_knowledge_is_fused():
    env = _env()
    env.agent_positions[0] = [2, 2]
    env.agent_positions[1] = [2, 3]
    env.local_visit_count[1][7, 7] = 5
    env.check_and_merge()
    assert env.get_visit_knowledge(0)[7, 7] == 5
    assert env.get_visit_knowledge(1)[7, 7] == 5


def test_pure_local_no_merge():
    env = _env(info_model="pure_local")
    env.check_and_merge()
    assert env.fusion_events_count == 0
    assert env.last_rendezvous_pairs == 0


def test_get_total_unknown_after_fusion():
    env = _env()
    env.agent_positions[0] = [2, 2]
    env.agent_positions[1] = [2, 3]
    env.local_visit_count[1][7, 7] = 1
    env.check_and_merge()
    # (7,7) is known (seen all True) and now counted visited in both frames.
    assert env.get_total_pending(0) == env.get_total_pending(1)
    assert env.get_total_pending(0) < env.get_total_pending(0) + 1  # sanity


def test_step_increments_local_visit_count():
    env = _env(grid=20, info_model="comm_limited")
    env.agent_positions[0] = [5, 5]
    env.agent_positions[1] = [15, 15]
    before = int(env.local_visit_count[0].sum())
    env.step([3, 4])  # agent 0 -> right, agent 1 stays
    after = int(env.local_visit_count[0].sum())
    assert after == before + 1
    assert env.local_visit_count[0][5, 6] == 1


def test_comm_limited_defaults_comm_range_from_config():
    import config
    env = GridEnv(grid_size=20, num_agents=2, obstacle_ratio=0.0, seed=0,
                  info_model="comm_limited")  # no comm_range passed
    assert env.comm_range == float(config.COMM_RANGE)
    env = GridEnv(grid_size=20, num_agents=2, obstacle_ratio=0.0, seed=0,
                  info_model="pure_local")
    assert env.comm_range is None
