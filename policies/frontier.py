"""
Frontier exploration (BFS to the nearest locally-unvisited cell) and its
variants: revisit fallback, uncertainty-aware revisits, and oracle ablations.
"""

import numpy as np
from policies._common import explore_action, exploit_action


class FrontierPolicy:
    def __init__(self, seed=None, fov_radius=5):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        action, mode = explore_action(env, agent_id, self.rng)
        return action, "frontier", mode, None


class FrontierTrueMapPolicy:
    """Oracle ablation of FrontierPolicy: identical except that the frontier
    target set is the TRUE unvisited mask instead of the belief one.

    Everything else - estimated pose, belief obstacle map, BFS, random-walk
    fallback, EKF, map fusion - is unchanged, so any behavioural difference is
    attributable to the visit map alone.
    """

    def __init__(self, seed=None, fov_radius=5):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        unvisited = env.get_true_unvisited_mask(agent_id)
        # explore_action's "stay if my own cell is unvisited" shortcut assumes
        # the cell reference is the agent's true cell. Under this oracle the
        # reference is the EKF estimate, so leaving the shortcut active
        # paralyses an agent whose estimate drifts onto a cell the true map
        # still counts as unvisited. Clear only that entry.
        row, col = env.agent_positions[agent_id]
        unvisited[row, col] = False
        action, mode = explore_action(env, agent_id, self.rng,
                                      unvisited=unvisited)
        return action, "frontier-truemap", mode, None


class FrontierTrueKnownPolicy:
    """Oracle ablation of the belief-completeness stop condition.

    Identical to FrontierPolicy except that the target set is
    "truly traversable cells that my belief still counts as unvisited" instead
    of "cells I know about and believe unvisited". The agent therefore knows the
    map extent (the remaining ~4% exists) but keeps its belief visit counts, its
    estimated pose and the same BFS/fallback.
    """

    def __init__(self, seed=None, fov_radius=5):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        free_truth = env.get_true_free_mask()
        visit_belief = env.get_visit_knowledge(agent_id)
        unvisited = free_truth & (visit_belief == 0)
        action, mode = explore_action(env, agent_id, self.rng,
                                      unvisited=unvisited)
        return action, "frontier-trueknown", mode, None


class FrontierLedgerRepairPolicy:
    """Oracle ablation of the visit ledger.

    A cell counts as *done* only when the belief visit map and the true visit
    map agree; a cell the belief has mis-booked as visited therefore re-enters
    the target set, while cells that are truly visited are never re-admitted.
    Targeting stays in the agent's own (estimated) frame, so this isolates the
    bookkeeping repair from any pose oracle.

    Observed behaviour (dense, epsilon = 1 %, seeds 0-29): degenerate, not a
    valid control. Final true coverage 13.0-23.8 % (median 18.4 %), 0/30 runs
    reach 90 %. A mis-booked cell lies in the estimated frame; the agent can
    only "enter" it at its estimated pose, which is never the true cell, so
    the cell stays a target forever and the agent loops around it. The
    ledger error cannot be repaired independently of the pose error.
    Per-run results: results/v6/ledger_repair_runs.csv.
    """

    def __init__(self, seed=None, fov_radius=5):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        info = env.get_local_info(agent_id)
        true_unvisited = env.get_true_unvisited_mask(agent_id)
        done = (~true_unvisited) & (info["visit"] > 0)
        unvisited = info["known"] & ~info["obs"] & ~done
        row, col = env.agent_positions[agent_id]
        unvisited[row, col] = False
        action, mode = explore_action(env, agent_id, self.rng,
                                      unvisited=unvisited)
        return action, "frontier-ledger", mode, None


class FrontierRevisitPolicy:
    """Nearest frontier whose random-walk fallback (no reachable
    belief-unvisited cell) is replaced by the least-visited known neighbour
    step. A frontier rule with revisits and no richness signal.
    """

    def __init__(self, seed=None, fov_radius=5):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        action, mode = explore_action(env, agent_id, self.rng)
        flags = getattr(env, "frontier_fallback_last", None)
        if flags is not None and flags[agent_id]:
            action, _ = exploit_action(env, agent_id, self.rng)
            return action, "frontier-revisit", "exploit", None
        return action, "frontier-revisit", mode, None


class FrontierUncertaintyPolicy:
    """Uncertainty-aware frontier (Frontier-UA). Nearest frontier while the
    agent's position-covariance trace is below ``tau_m2``; above it, the
    agent switches to revisiting (least-visited known neighbour) to collect
    re-observations of mapped terrain, until the trace falls below
    ``tau_m2/2`` or ``max_revisit`` steps elapse (then ``cooldown`` steps of
    frontier). A simple active-localization baseline; uses no richness signal.
    """

    def __init__(self, seed=None, fov_radius=5, tau_m2=25.0, max_revisit=100,
                 cooldown=200):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius
        self.tau = float(tau_m2); self.max_revisit = int(max_revisit)
        self.cooldown = int(cooldown)
        self.mode_revisit = False; self.count = 0; self.cool = 0

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        tr = env.get_position_trace(agent_id) if hasattr(env, "get_position_trace") else 0.0
        if self.mode_revisit:
            self.count += 1
            if tr < 0.5 * self.tau or self.count >= self.max_revisit:
                self.mode_revisit = False; self.cool = self.cooldown
        elif self.cool > 0:
            self.cool -= 1
        elif tr > self.tau:
            self.mode_revisit = True; self.count = 0
        action, mode = explore_action(env, agent_id, self.rng)
        flags = getattr(env, "frontier_fallback_last", None)
        fallback = flags is not None and flags[agent_id]
        if self.mode_revisit or fallback:
            action, _ = exploit_action(env, agent_id, self.rng)
            return action, "frontier-ua", "exploit", None
        return action, "frontier-ua", mode, None
