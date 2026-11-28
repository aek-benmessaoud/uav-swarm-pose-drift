"""Chao-type estimate of the remaining revisit work, and the adaptive rule.

Each agent computes, on the traversable cells it knows about, the number of
cells it believes were visited exactly once (F1) and exactly twice (F2). The
bias-corrected Chao estimate

    U_raw = F1 (F1 - 1) / (2 (F2 + 1))

is normalized by the number of known traversable cells, and the exploration
probability is alpha = U_norm / (U_norm + K).
"""

import numpy as np


def chao_u(F1, F2, total_pending, variant='bias_cap'):
    """Bias-corrected Chao estimate U.

    ``variant='bias'`` is the unbounded estimator of the paper;
    ``variant='bias_cap'`` caps U_raw at ``total_pending`` (the agent's
    known-but-unvisited cells). The result is floored at 1 while
    ``total_pending > 0`` and is 0 otherwise.
    """
    if variant not in ('bias', 'bias_cap'):
        raise ValueError(
            "chao_u: variant must be 'bias' or 'bias_cap', got %r" % (variant,)
        )
    U_raw = (F1 * (F1 - 1)) / (2.0 * (F2 + 1))
    if variant == 'bias_cap':
        U_raw = min(U_raw, float(max(total_pending, 0)))
    if total_pending > 0:
        return max(float(U_raw), 1.0)
    return 0.0


def chao_u_components(visit, known, obs):
    """Return (F1, F2) over the known traversable cells."""
    vc = visit[known & ~obs]
    return float(np.count_nonzero(vc == 1)), float(np.count_nonzero(vc == 2))


def total_known(known, obs):
    """Number of known traversable cells (normalization denominator)."""
    return int(np.sum(known & ~obs))


def u_norm(U, total_known):
    return min(float(U) / max(float(total_known), 1.0), 1.0)


def alpha_from_U(U, total_known, K=0.5):
    """Hyperbolic rule alpha = U_norm / (U_norm + K); 0 when U <= 0."""
    if U <= 0:
        return 0.0
    norm = u_norm(U, total_known)
    return norm / (norm + K)


def alpha_threshold_from_U(U, total_known, K=0.5, tau=0.1, U_max=1.0):
    """Threshold rule: alpha = 0 below tau, linear ramp above it."""
    norm = u_norm(U, total_known)
    if norm < tau:
        return 0.0, norm
    span = max(float(U_max) - float(tau), 1e-9)
    return float(np.clip((norm - tau) / span, 0.0, 1.0)), norm
