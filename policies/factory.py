"""Build a policy from its canonical method name.

All runners and tests construct policies through `build_policy`, so a method
name always maps to the same class and constructor arguments.
"""

from config import (
    ADAPTIVE_K,
    METHOD_CHAO_U,
    METHOD_FRONTIER,
    METHOD_FRONTIER_LEDGER,
    METHOD_FRONTIER_REVISIT,
    METHOD_FRONTIER_TRUEKNOWN,
    METHOD_FRONTIER_TRUEMAP,
    METHOD_FRONTIER_UA,
    METHOD_FRONTIER_UTILITY,
    METHOD_GREEDY,
)
from policies.chao_u import ChaoUPolicy
from policies.frontier import (
    FrontierLedgerRepairPolicy,
    FrontierPolicy,
    FrontierRevisitPolicy,
    FrontierTrueKnownPolicy,
    FrontierTrueMapPolicy,
    FrontierUncertaintyPolicy,
)
from policies.frontier_utility import FrontierUtilityPolicy
from policies.greedy import GreedyPolicy

CHAO_VARIANTS = ("original", "bias_cap", "cap", "bias", "pending")

_SIMPLE_POLICIES = {
    METHOD_FRONTIER: FrontierPolicy,
    METHOD_GREEDY: GreedyPolicy,
    METHOD_FRONTIER_REVISIT: FrontierRevisitPolicy,
    METHOD_FRONTIER_UA: FrontierUncertaintyPolicy,
    METHOD_FRONTIER_UTILITY: FrontierUtilityPolicy,
    METHOD_FRONTIER_TRUEMAP: FrontierTrueMapPolicy,
    METHOD_FRONTIER_TRUEKNOWN: FrontierTrueKnownPolicy,
    METHOD_FRONTIER_LEDGER: FrontierLedgerRepairPolicy,
}

AVAILABLE_METHODS = (METHOD_CHAO_U,) + tuple(_SIMPLE_POLICIES)


def build_policy(method_name, seed=None, fov_radius=5, K=ADAPTIVE_K,
                 chao_variant=None, decision="hyperbolic", tau=None):
    """Return a new policy instance for one agent.

    Parameters
    ----------
    method_name : str
        One of `AVAILABLE_METHODS`.
    seed : int or None
        Seed of the agent's policy RNG (tie-breaking, random fallback).
    fov_radius : int
        Sensing radius in cells.
    K, chao_variant, decision, tau
        Chao-U only: adaptive constant, estimator variant, decision law and
        threshold (``tau`` is valid only with ``decision="threshold"``).
    """
    if tau is not None and decision != "threshold":
        raise ValueError("tau is only valid when decision='threshold'")
    if chao_variant not in (None, "") and chao_variant not in CHAO_VARIANTS:
        raise ValueError(f"invalid chao_variant: {chao_variant}")
    if method_name == METHOD_CHAO_U:
        variant = chao_variant if chao_variant not in (None, "") else "bias_cap"
        return ChaoUPolicy(K=K, seed=seed, fov_radius=fov_radius,
                           variant=variant, decision=decision, tau=tau)
    if method_name in _SIMPLE_POLICIES:
        return _SIMPLE_POLICIES[method_name](seed=seed, fov_radius=fov_radius)
    raise ValueError(f"Unknown method: {method_name}")
