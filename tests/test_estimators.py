"""Unit tests for the Chao estimate and the adaptive rule."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from estimators import richness


def _info(visit, known=None, obs=None):
    return {
        "visit": np.asarray(visit),
        "known": known if known is not None else np.ones_like(np.asarray(visit), dtype=bool),
        "obs": obs if obs is not None else np.zeros_like(np.asarray(visit), dtype=bool),
    }


def test_obstacles_excluded():
    # Cells behind obstacles must never count.
    visit = np.array([1, 1, 1, 1, 99])
    known = np.array([True, True, True, True, True])
    obs = np.array([False, False, False, False, True])
    F1, F2 = richness.chao_u_components(visit, known, obs)
    assert (F1, F2) == (4.0, 0.0), (F1, F2)
    assert richness.total_known(known, obs) == 4


def test_u_norm_and_alpha():
    norm = richness.u_norm(10.0, 100.0)
    alpha = richness.alpha_from_U(U=10.0, total_known=100.0, K=0.5)
    assert abs(norm - 0.1) < 1e-9
    assert abs(alpha - 0.1 / 0.6) < 1e-9

    norm = richness.u_norm(1e9, 10.0)
    alpha = richness.alpha_from_U(U=1e9, total_known=10.0, K=0.5)
    assert abs(norm - 1.0) < 1e-9
    assert abs(alpha - 1.0 / 1.5) < 1e-9


def test_alpha_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        U = float(rng.integers(0, 50))
        a = richness.alpha_from_U(U, 50.0, K=0.5)
        assert 0.0 <= a <= 1.0
