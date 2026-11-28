"""Sanity checks on the protocol constants."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ADAPTIVE_K, BASE_SEED, DEFAULT_FOV_RADIUS, GRID_SIZE, MAX_STEPS,
    METHOD_ORDER, NUM_AGENTS, NUM_RUNS, NUM_WORKERS, SEED_STRIDE,
)
from policies.factory import AVAILABLE_METHODS


def test_protocol_constants():
    assert GRID_SIZE == 100
    assert NUM_AGENTS == 6
    assert MAX_STEPS == 10000
    assert NUM_RUNS == 30
    assert BASE_SEED == 0
    assert SEED_STRIDE == 1000
    assert DEFAULT_FOV_RADIUS == 5
    assert ADAPTIVE_K == 0.5
    assert NUM_WORKERS >= 1


def test_method_order_is_buildable():
    assert set(METHOD_ORDER) <= set(AVAILABLE_METHODS)
    for method in ("Frontier", "Frontier-Revisit", "Frontier-Utility",
                   "Frontier-UA", "Least-Visited Greedy", "Chao-U"):
        assert method in METHOD_ORDER
