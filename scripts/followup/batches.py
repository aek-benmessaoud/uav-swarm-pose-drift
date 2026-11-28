"""Registry of the follow-up batches (exploratory, outside the analysis plan).

Each batch calls experiments.localization.run_localization_episode directly
and stores one JSON line per run in results/followup/<batch>/runs.jsonl.
Batches that sample the stopping signals also write signals.jsonl.gz (one
line per agent and sampled macro-step).

All batches share the main-campaign settings: comm_limited information
model, CI range updates with skip, V2 obstacle rule, 5 m range sensor,
epsilon = 1 %, environment seed = 1000 x seed.
"""

COND = {"dense": "loc_ekf_dense", "sparse": "loc_ekf_sparse",
        "dead": "loc_ekf_dead"}
CHAO = ("Chao-U", "bias")
PENDING = ("Chao-U", "pending")
FRONTIER = ("Frontier", None)
GREEDY = ("Least-Visited Greedy", None)
REVISIT = ("Frontier-Revisit", None)
UTILITY = ("Frontier-Utility", None)
UA = ("Frontier-UA", None)

# Scan-to-map position fix. Uncalibrated: measurement covariance r_scale = 1.
FIX_UNCALIBRATED = {"every": 1, "min_age": 100, "margin": 2}
FIX = {"every": 1, "min_age": 100, "margin": 2, "r_scale": 8.0}

ENVIRONMENTS = {
    "obs20": {"obstacle_ratio": 0.20},
    "obs20_n12": {"obstacle_ratio": 0.20, "num_agents": 12},
    "maze": {"obstacle_ratio": 0.0, "max_steps": 20000},  # indoor floor plan
}


def _grid(policies, conditions, seeds, **kw):
    return [dict(policy=p, cond=c, seed=s, **kw)
            for s in seeds for c in conditions for p in policies]


def _specs(name):
    """List of run specifications of a batch.

    A spec holds: policy (method, chao variant), cond, seed, and optional
    map_match, heading_bias, rendezvous, env and record tags.
    """
    if name == "reproduction":
        return _grid([CHAO, FRONTIER], COND, range(30))
    if name == "signal_sampling":
        return _grid([CHAO, FRONTIER, GREEDY, PENDING], COND, range(10))
    if name == "family_extension":
        return _grid([GREEDY, PENDING], COND, range(10, 60))
    if name == "signal_extension":
        return (_grid([CHAO, FRONTIER, PENDING], COND, range(10, 30))
                + _grid([REVISIT], COND, range(30)))
    if name == "fix_uncalibrated":
        return _grid([CHAO, FRONTIER], COND, range(30),
                     map_match=FIX_UNCALIBRATED)
    if name == "fix_calibrated":
        return _grid([CHAO, FRONTIER], COND, range(30), map_match=FIX)
    if name == "frontier_baselines":
        return _grid([REVISIT, UTILITY], COND, range(30))
    if name == "frontier_revisit_fix":
        return _grid([REVISIT], COND, range(30), map_match=FIX)
    if name == "frontier_ua":
        return _grid([UA], COND, range(30), map_match=FIX)
    if name == "fix_scale_sweep":
        return [dict(policy=CHAO, cond=c, seed=s,
                     map_match=dict(FIX, r_scale=r), record={"r_scale": r})
                for s in range(60, 65) for c in COND
                for r in (1.0, 2.0, 4.0, 8.0, 16.0)]
    if name in ("heading_bias_k4", "heading_bias_k1"):
        kappa = 4.0 if name.endswith("k4") else 1.0
        return [dict(policy=p, cond=c, seed=s, heading_bias=kappa,
                     map_match=(FIX if fix else None), record={"fix": fix})
                for s in range(10) for c in ("dense", "dead")
                for p in (CHAO, REVISIT, FRONTIER) for fix in (False, True)]
    if name == "environments":
        return [dict(policy=p, cond="dense", seed=s, env=e,
                     record={"env": e})
                for e in ENVIRONMENTS for s in range(20)
                for p in (CHAO, FRONTIER, REVISIT, PENDING)]
    if name == "ledger_repair":
        return (_grid([("Frontier-LedgerRepair", None)], ["dense"], range(30))
                + _grid([("Frontier-LedgerRepair", None)], ["sparse"], range(15)))
    if name == "fix_scale_pilot":
        return [dict(policy=p, cond=c, seed=s, map_match=dict(FIX, r_scale=r),
                     record={"r_scale": r})
                for s in range(5) for c in ("dense", "dead")
                for r in (3.0, 8.0) for p in (CHAO, FRONTIER)]
    if name == "rendezvous_pilot":
        return [dict(policy=CHAO, cond=c, seed=s, map_match=FIX,
                     rendezvous={"tau": t}, record={"tau": t})
                for s in range(5) for c in ("dense", "sparse")
                for t in (9.0, 25.0)]
    raise KeyError(name)


# Batch name -> signal sampling interval in macro-steps (0: no sampling).
BATCHES = {
    "reproduction": 0,
    "ledger_repair": 0,
    "signal_sampling": 50,
    "family_extension": 0,
    "signal_extension": 50,
    "fix_uncalibrated": 0,
    "fix_calibrated": 0,
    "frontier_baselines": 0,
    "frontier_revisit_fix": 0,
    "frontier_ua": 0,
    "fix_scale_sweep": 0,
    "heading_bias_k4": 0,
    "heading_bias_k1": 0,
    "environments": 50,
    "fix_scale_pilot": 0,
    "rendezvous_pilot": 0,
}


def specs(name):
    if name not in BATCHES:
        raise KeyError(f"unknown batch {name!r}; known: {', '.join(BATCHES)}")
    return _specs(name)
