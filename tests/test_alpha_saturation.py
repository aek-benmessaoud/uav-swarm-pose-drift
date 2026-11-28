"""Alpha saturation diagnostic: alpha stays in [0, 1], adapts over a
mission, and the saturation metric of the runner is reported."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import GridEnv
from policies.factory import build_policy


def _collect_alpha(env, policy, agent_id, steps):
    alphas = []
    for _ in range(steps):
        _, _, _, a = policy.select_action(env, agent_id)
        if a is not None:
            alphas.append(float(a))
        acts = [policy.select_action(env, i)[0] for i in range(env.num_agents)]
        env.step(acts)
    return alphas


def test_alpha_in_range():
    env = GridEnv(grid_size=40, num_agents=4, obstacle_ratio=0.05, seed=11,
                  info_model="pure_local")
    for variant in ["bias", "bias_cap", "pending"]:
        method = f"Chao-U@{variant}"
        pol = build_policy("Chao-U", seed=11, chao_variant=variant)
        alphas = _collect_alpha(env, pol, 0, steps=20)
        assert alphas, f"{method}: no alpha collected"
        assert all(0.0 <= a <= 1.0 for a in alphas), method


def test_alpha_never_pinned_at_max():
    """alpha_max = 1/(1+K) = 1/1.5 ~ 0.667. Over a full mission alpha must
    adapt (drop as the agent covers its local area), not sit at the maximum
    on almost all steps."""
    env = GridEnv(grid_size=60, num_agents=4, obstacle_ratio=0.05, seed=13,
                  info_model="pure_local")
    for method in ["Chao-U"]:
        pol = build_policy(method, seed=13, K=0.5, chao_variant="bias_cap")
        alphas = np.array(_collect_alpha(env, pol, 0, steps=500))
        assert len(alphas) > 100, method
        alpha_max = 1.0 / 1.5
        thr = 0.9 * alpha_max
        late = alphas[2 * len(alphas) // 3:]
        sat_late = float(np.mean(late >= thr))
        # The failure mode is PINNING near the ceiling for the whole
        # mission. Late-mission saturation must stay well below that.
        assert sat_late < 0.5, (
            f"{method}: late alpha saturated on {sat_late:.2f} of steps")
        # Alpha must actually be adaptive (vary), not constant.
        assert alphas.max() - alphas.min() > 1e-3, (
            f"{method}: alpha is constant ({alphas.min():.3f})")


def test_chao_saturation_diagnostic():
    """Records the saturation fraction of the unbounded estimator (F1^2/2F2
    can be large when F2 ~ 0) without asserting a value."""
    env = GridEnv(grid_size=100, num_agents=6, obstacle_ratio=0.05, seed=13,
                  info_model="pure_local")
    pol = build_policy("Chao-U", seed=13, K=0.5, chao_variant="bias")
    alphas = np.array(_collect_alpha(env, pol, 0, steps=300))
    alpha_max = 1.0 / 1.5
    sat = float(np.mean(alphas >= 0.9 * alpha_max))
    assert 0.0 <= sat <= 1.0
    print(f"\n[diagnostic] Chao-U pure_local saturation fraction: {sat:.3f} "
          f"(alarm threshold 0.70)")


def test_saturation_metric_works():
    from experiments._runner import run_episode
    res = run_episode("Chao-U", "pure_local", 0, env_seed=0, chao_variant="bias",
                      fov_radius=5, K=0.5, grid_size=40, num_agents=4,
                      obstacle_ratio=0.05, max_steps=150)
    assert res["alpha_mean"] is not None
    assert 0.0 <= res["alpha_sat_frac"] <= 1.0
