import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from estimators import richness


def test_alpha_zero_when_no_pending():
    """Paper spec: U_pending=0 -> alpha=0 (random walk)."""
    assert richness.alpha_from_U(U=0, total_known=100) == 0.0


def test_alpha_positive_when_pending():
    """Paper spec: U_pending>=1 -> alpha > 0."""
    U = richness.chao_u(F1=2, F2=0, total_pending=5)
    assert U >= 1.0
    assert richness.alpha_from_U(U, total_known=100) > 0


def test_cap_on_pending():
    """U capped by U_pending, not by global unknown."""
    U = richness.chao_u(F1=10, F2=0, total_pending=3)
    assert U == 3.0


def test_floor_only_when_pending():
    """Floor applies only when exploration is still possible."""
    assert richness.chao_u(F1=1, F2=0, total_pending=0) == 0.0
    assert richness.chao_u(F1=1, F2=0, total_pending=5) == 1.0


def test_invalid_variant():
    """Only 'bias' / 'bias_cap' variants are accepted."""
    try:
        richness.chao_u(F1=2, F2=0, total_pending=5, variant="original")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid variant")
    try:
        richness.chao_u(F1=2, F2=0, total_pending=5, variant="cap")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid variant")
    # valid variants do not raise
    assert richness.chao_u(F1=2, F2=0, total_pending=5, variant="bias") >= 1.0
    assert richness.chao_u(F1=2, F2=0, total_pending=5, variant="bias_cap") >= 1.0


def test_forced_pending_zero():
    """Forced edge case: no pending cells -> U=0 and alpha=0."""
    assert richness.chao_u(F1=0, F2=0, total_pending=0) == 0.0
    assert richness.alpha_from_U(U=0, total_known=100) == 0.0
    assert richness.chao_u(F1=5, F2=2, total_pending=0) == 0.0
    assert richness.alpha_from_U(U=0, total_known=50) == 0.0
