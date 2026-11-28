"""Chao-U: adaptive explore/exploit rule driven by the agent's own Chao estimate.

At every decision the agent explores (nearest frontier) with probability
alpha and otherwise exploits (least-visited known neighbour). alpha is
computed from the agent's local visit counts only (see estimators/richness.py).

Variants
--------
bias      unbounded Chao estimate (the estimator of the paper)
bias_cap  Chao estimate capped at the number of pending cells
pending   U = number of known-but-unvisited cells (no (F1, F2) signal)
"""

import numpy as np

from estimators import richness
from policies._common import explore_action, exploit_action


class ChaoUPolicy:

    def __init__(self, K=0.5, seed=None, fov_radius=5, variant="bias_cap",
                 decision="hyperbolic", tau=None):
        self.K = K
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius
        if variant not in ("bias", "bias_cap", "pending"):
            raise ValueError(
                "ChaoUPolicy: variant must be 'pending', 'bias' or 'bias_cap', got %r"
                % (variant,)
            )
        self.variant = variant
        self.decision = decision
        self.tau = tau if tau is not None else 0.1

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        info = env.get_local_info(agent_id)
        total_pending = env.get_total_pending(agent_id)
        if self.variant == "pending":
            U = float(total_pending)
        else:
            F1, F2 = richness.chao_u_components(info["visit"], info["known"], info["obs"])
            U = richness.chao_u(F1, F2, total_pending, variant=self.variant)
        total_known = richness.total_known(info["known"], info["obs"])
        if self.decision == "threshold":
            alpha, norm = richness.alpha_threshold_from_U(U, total_known,
                                                          self.K, self.tau)
        else:
            alpha = richness.alpha_from_U(U, total_known, self.K)
        if self.rng.random() < alpha:
            action, mode = explore_action(env, agent_id, self.rng)
        else:
            action, mode = exploit_action(env, agent_id, self.rng)
        return action, "chao_u", mode, alpha
