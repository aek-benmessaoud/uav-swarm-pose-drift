"""Tests for the threshold-regime crossover analysis."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from analysis.threshold_crossover import (
    MAIN_B,
    cliffs_delta_two_sample,
    load_runs,
    mcnemar_exact,
    reached_final,
    survival_curve,
    time_to_theta,
)
from config import MAX_STEPS


def make_row(final_cov, steps_95=None, steps_99=None):
    return {
        "final_coverage_true": str(final_cov),
        "steps_90": "100",
        "steps_95": "" if steps_95 is None else str(steps_95),
        "steps_99": "" if steps_99 is None else str(steps_99),
    }


def test_success_is_exact_from_final_coverage():
    row = make_row(final_cov=95.3, steps_95=5000)
    assert reached_final(row, 95.0)
    assert not reached_final(row, 96.0)


def test_logged_theta_returns_logged_time():
    rows = [make_row(final_cov=96.0, steps_95=5000)]
    times, reached = time_to_theta(rows, 95.0)
    assert reached[0]
    assert times[0] == 5000.0


def test_unlogged_theta_gives_nan_time_but_exact_success():
    rows = [make_row(final_cov=98.0)]
    times, reached = time_to_theta(rows, 97.0)
    assert reached[0]
    assert np.isnan(times[0])


def test_censored_run_gets_tmax_and_failure():
    rows = [make_row(final_cov=94.0, steps_95="")]
    times, reached = time_to_theta(rows, 95.0)
    assert not reached[0]
    assert times[0] == float(MAX_STEPS)


def test_survival_curve_keeps_failures_in_risk_set():
    times = np.array([100.0, 200.0, float(MAX_STEPS)])
    grid = np.array([0.0, 150.0, float(MAX_STEPS) - 1.0])
    s = survival_curve(times, grid)
    np.testing.assert_allclose(s, [1.0, 2 / 3, 1 / 3])


def test_mcnemar_extremes():
    assert mcnemar_exact(16, 0) < 0.001
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) > 0.05


def test_cliffs_delta_extremes_and_null():
    assert cliffs_delta_two_sample([2, 3, 4], [0, 1]) == 1.0
    assert cliffs_delta_two_sample([1, 2], [1, 2]) == 0.0
    assert cliffs_delta_two_sample([0, 1], [2, 3, 4]) == -1.0


def test_main_b_has_30_paired_runs_per_condition():
    if not MAIN_B.exists():
        pytest.skip("campaign aggregate not present")
    runs = load_runs()
    for cond in ("perfect", "dense", "sparse", "dead"):
        for method in ("Frontier", "Chao-U"):
            cell = runs[(cond, method)]
            assert len(cell) == 30
            seeds = [int(r["env_seed"]) for r in cell]
            assert seeds == [run * 1000 for run in range(30)]
