"""Regression tests: factory, threshold convention, motion metric, and the
explicit-variant guards of the runner."""
import os
import subprocess
import sys

import pytest

from config import METHOD_FRONTIER_LEDGER
from policies.factory import build_policy
from policies.frontier import FrontierLedgerRepairPolicy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_factory_builds_ledger_repair():
    policy = build_policy(METHOD_FRONTIER_LEDGER, seed=1)
    assert isinstance(policy, FrontierLedgerRepairPolicy)


@pytest.fixture(scope="module")
def short_episode():
    from experiments.localization import run_localization_episode
    return run_localization_episode(
        "Frontier", "comm_limited", 0, 0, "loc_ekf_dense",
        range_variant="ci", map_obstacle_rule="V2",
        range_measurement_range_m=5.0, loc_error_epsilon=0.01,
        max_steps=2600, return_trace=False,
    )


def test_threshold_is_first_macro_step(short_episode):
    traj = short_episode["coverage_trajectory"]
    first = next((k for k, c in enumerate(traj) if c >= 90.0), None)
    if first is None:
        assert short_episode["censored"]
    else:
        assert short_episode["steps_90"] == first
    assert short_episode["threshold_convention"] == "first_macro_step_v6"


def test_motion_metric_present_and_bounded(short_episode):
    frac = short_episode["moving_agent_step_frac"]
    assert frac is not None and 0.0 < frac <= 1.0
    assert 0.0 <= short_episode["moving_n_last100"] <= 6.0
    assert 0.0 <= short_episode["fallback_frac"] <= 1.0
    assert short_episode["filter"] == "ci"


def _cli(*extra):
    import tempfile
    out_dir = tempfile.mkdtemp()
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "experiments", "run_baseline.py"),
         "--limit", "1", "--out-dir", out_dir, *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )


def test_cli_requires_explicit_localization_variant():
    proc = _cli("--method", "Frontier", "--loc", "ekf_dense")
    assert proc.returncode == 2
    assert "--localization-variant" in proc.stderr


def test_cli_requires_explicit_chao_variant():
    proc = _cli("--method", "Chao-U", "--loc", "ekf_dense",
                "--localization-variant", "ci")
    assert proc.returncode == 2
    assert "--chao-bias" in proc.stderr


def test_update_position_reduces_uncertainty():
    import numpy as np
    from estimators import ekf
    x = np.array([10.0, 20.0, 0.1]); P = np.diag([4.0, 4.0, 0.01])
    x2, P2 = ekf.update_position(x, P, np.array([11.0, 19.0]), np.eye(2))
    assert np.trace(P2[:2, :2]) < np.trace(P[:2, :2])
    assert 10.0 < x2[0] < 11.0 and 19.0 < x2[1] < 20.0
    assert np.allclose(P2, P2.T)


def test_map_match_runs_and_is_off_by_default(short_episode):
    from experiments.localization import run_localization_episode
    assert short_episode["map_match"] is False
    assert short_episode["mm_accepts"] == 0
    r = run_localization_episode(
        "Chao-U", "comm_limited", 0, 0, "loc_ekf_dense", chao_variant="bias",
        range_variant="ci", map_obstacle_rule="V2",
        range_measurement_range_m=5.0, loc_error_epsilon=0.01,
        max_steps=1500, return_trace=False,
        map_match={"every": 1, "min_age": 100, "margin": 2})
    assert r["map_match"] is True and r["mm_attempts"] > 0


def test_factory_builds_frontier_revisit():
    from config import METHOD_FRONTIER_REVISIT
    from policies.frontier import FrontierRevisitPolicy
    assert isinstance(build_policy(METHOD_FRONTIER_REVISIT, seed=1),
                      FrontierRevisitPolicy)
