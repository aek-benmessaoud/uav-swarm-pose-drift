"""Unit tests for steps_to_threshold on synthetic histories."""
import pytest

from metrics import steps_to_threshold


def test_threshold_at_initial_state():
    # coverage already >= 90 at step 0 (initial state)
    hist = [95.0, 96.0, 97.0]
    assert steps_to_threshold(hist, 90.0) == 0


def test_threshold_at_first_step():
    hist = [80.0, 92.0, 95.0]
    assert steps_to_threshold(hist, 90.0) == 1


def test_threshold_at_last_step():
    hist = [80.0, 85.0, 90.0]
    assert steps_to_threshold(hist, 90.0) == 2


def test_threshold_never_reached():
    hist = [80.0, 85.0, 88.0]
    assert steps_to_threshold(hist, 90.0) is None


def test_threshold_empty_history():
    assert steps_to_threshold([], 90.0) is None


def test_threshold_exact_boundary():
    hist = [89.9, 90.0]
    assert steps_to_threshold(hist, 90.0) == 1
