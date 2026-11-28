"""Regression tests for incremental CSV writes and experiment resumption."""

import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import _runner
from experiments import run_baseline


def _result(run):
    return {
        "method": "Frontier",
        "info_model": "pure_local",
        "run": run,
        "env_seed": run * 1000,
        "steps_90": 10 + run,
        "steps_95": 12 + run,
        "steps_99": 14 + run,
        "censored": False,
        "success_90": 100.0,
        "overlap": 0.0,
        "final_U": 1.0,
        "final_coverage": 100.0,
        "alpha_mean": None,
        "alpha_sat_frac": None,
        "chao_version": "",
        "fov_radius": 5.0,
        "obstacle_ratio": 0.05,
        "num_agents": 1,
        "comm_range": "",
        "p_miss": 0.0,
        "sigma_loc": 0.0,
        "map_sha256": "test-map-hash",
        "fusion_events": 0,
        "rendezvous_steps": 0,
        "wall_time_s": 0.1,
        "policy_cpu_s": None,
        "ms_per_decision": None,
    }


def _read_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames == _runner.RAW_CSV_FIELDS
    return rows


def test_run_experiment_set_resume_does_not_duplicate_runs():
    calls = []

    def fake_run_episode(method, info_model, run, env_seed, **kwargs):
        calls.append(run)
        return _result(run)

    original_run_episode = _runner.run_episode
    _runner.run_episode = fake_run_episode
    try:
        with tempfile.TemporaryDirectory() as out_dir:
            first = _runner.run_experiment_set(
                "Frontier", "pure_local", 1, out_dir
            )
            second = _runner.run_experiment_set(
                "Frontier", "pure_local", 2, out_dir
            )
            path = os.path.join(out_dir, "raw_pure_local__Frontier.csv")
            rows = _read_rows(path)
    finally:
        _runner.run_episode = original_run_episode

    assert calls == [0, 1]
    assert [int(row["run"]) for row in rows] == [0, 1]
    assert len(first) == 1
    assert len(second) == 2


def test_baseline_append_row_supports_resume_without_duplicates():
    with tempfile.TemporaryDirectory() as out_dir:
        path = os.path.join(out_dir, "raw_test.csv")
        run_baseline._append_row(path, _runner._row_for_csv(_result(0)))
        done = run_baseline._load_done(path)
        if 1 not in done:
            run_baseline._append_row(path, _runner._row_for_csv(_result(1)))
        rows = _read_rows(path)

    assert [int(row["run"]) for row in rows] == [0, 1]
