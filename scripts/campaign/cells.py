"""Registry of every simulation cell behind the per-run CSVs in results/.

A cell is one call of experiments/run_baseline.py: a set of methods run on
paired seeds under one localization condition. Cells are grouped by the
batch names used in the campaign table of the paper.

    python scripts/campaign/run_cells.py --list
    python scripts/campaign/run_cells.py --batch main --workers 4

`expected_csv(cell, method)` returns the CSV path a cell writes, so the
registry can be checked against the shipped data (tests/test_cells.py).
"""

from dataclasses import dataclass, field

CONDITIONS = ("dense", "sparse", "dead")


@dataclass(frozen=True)
class Cell:
    name: str
    batch: str
    out_dir: str                      # relative to the repository root
    methods: tuple                    # e.g. ("Frontier", "Chao-U@bias")
    loc: str                          # ekf_dense | ekf_sparse | ekf_dead | loc_perfect
    run_start: int = 0
    n_runs: int = 30
    epsilon: float = 0.01
    map_rule: str = "V2"
    variant: str = "ci"               # ci | inflation
    filter: str = "ci"                # ci | naive | ci_no_skip
    range_m: float | None = 5.0       # --range-measurement-range-m (None: not passed)
    adaptive_k: float | None = None   # --adaptive-k (None: default 0.5)
    extra: tuple = field(default_factory=tuple)
    in_archive: bool = True           # False: listed for completeness, data not shipped


def _split(method):
    name, _, variant = method.partition("@")
    return name, (variant or None)


def command(cell, method, workers=4, python="python"):
    """run_baseline.py command line for one method of a cell."""
    name, variant = _split(method)
    cmd = [python, "experiments/run_baseline.py",
           "--info-model", "comm_limited",
           "--method", name,
           "--loc", cell.loc,
           "--map-obstacle-rule", cell.map_rule,
           "--run-start", str(cell.run_start),
           "--limit", str(cell.n_runs),
           "--workers", str(workers),
           "--out-dir", cell.out_dir]
    if variant is not None:
        cmd.append(f"--chao-{variant.replace('_', '-')}")
    if cell.loc != "loc_perfect":
        cmd += ["--localization-variant", cell.variant,
                "--loc-error-epsilon", f"{cell.epsilon:g}"]
        if cell.filter != "ci":
            cmd += ["--filter", cell.filter]
    if cell.range_m is not None:
        cmd += ["--range-measurement-range-m", f"{cell.range_m:g}"]
    if cell.adaptive_k is not None:
        cmd += ["--adaptive-k", f"{cell.adaptive_k:g}"]
    cmd += list(cell.extra)
    return cmd


def cell_tag(cell):
    """File-name tag, built with the same rules as run_baseline.py."""
    if cell.loc == "loc_perfect":
        return "comm_limited@loc_perfect"
    tag = (f"comm_limited@{cell.loc}"
           f"@eps{cell.epsilon * 100:g}pct_{cell.map_rule}")
    if cell.variant != "inflation":
        tag += f"@filter-{cell.filter}"
    elif cell.filter != "ci":
        tag += f"@filter-{cell.filter}"
    if cell.range_m is not None:
        tag += f"@range{cell.range_m:g}m"
    if cell.adaptive_k is not None and abs(cell.adaptive_k - 0.5) > 1e-12:
        tag += f"@K{cell.adaptive_k:g}"
    return tag


def expected_csv(cell, method):
    name, variant = _split(method)
    safe = name.replace(" ", "_")
    if variant is not None:
        safe += f"@{variant}"
    return f"{cell.out_dir}/raw_{cell_tag(cell)}__{safe}.csv"


def _loc(condition):
    return "loc_perfect" if condition == "perfect" else f"ekf_{condition}"


CAMP = "results/localization/campaign"
CELLS = []

# Main campaign (analysis plan), Chao-U with the bounded estimator, seeds 0-29.
for c in CONDITIONS + ("perfect",):
    CELLS.append(Cell(f"main_B_{c}", "main", f"{CAMP}/main_B",
                      ("Frontier", "Chao-U@bias_cap"), _loc(c)))
for eps, sub in ((0.005, "sensitivity_0p5"), (0.03, "sensitivity_3")):
    for c in CONDITIONS:
        CELLS.append(Cell(f"{sub}_{c}", "main", f"{CAMP}/{sub}",
                          ("Frontier", "Chao-U@bias_cap"), _loc(c), epsilon=eps))
CELLS.append(Cell("v1_ablation_dense", "main", f"{CAMP}/v1_ablation",
                  ("Frontier", "Chao-U@bias_cap"), "ekf_dense", map_rule="V1"))
CELLS.append(Cell("a_optimistic_dense", "main", f"{CAMP}/a_optimistic",
                  ("Frontier", "Chao-U@bias_cap"), "ekf_dense", variant="inflation"))

# Confirmatory block, seeds 30-59.
for c in CONDITIONS + ("perfect",):
    CELLS.append(Cell(f"confirmatory_{c}", "confirmatory", f"{CAMP}/p30_{c}",
                      ("Frontier", "Chao-U@bias", "Chao-U@bias_cap"), _loc(c),
                      run_start=30))
for c in CONDITIONS:
    CELLS.append(Cell(f"confirmatory_eps3_{c}", "confirmatory",
                      f"{CAMP}/confirmatory_eps3",
                      ("Frontier", "Chao-U@bias_cap", "Chao-U@bias"), _loc(c),
                      run_start=30, epsilon=0.03))

# Unbounded estimator and revisit family on seeds 0-29.
for c in ("dense", "dead"):
    CELLS.append(Cell(f"controls_{c}", "revisit_family", f"{CAMP}/controls_{c}",
                      ("Chao-U@bias", "Chao-U@pending", "Least-Visited Greedy"),
                      _loc(c)))
for c in ("sparse", "perfect"):
    CELLS.append(Cell(f"controls_{c}", "revisit_family", f"{CAMP}/controls_{c}",
                      ("Frontier", "Chao-U@bias", "Chao-U@pending",
                       "Least-Visited Greedy"), _loc(c)))
for c in CONDITIONS:
    CELLS.append(Cell(f"sensitivity_0p5_family_{c}", "revisit_family",
                      f"{CAMP}/sensitivity_0p5",
                      ("Chao-U@bias", "Chao-U@pending", "Least-Visited Greedy"),
                      _loc(c), epsilon=0.005))
    CELLS.append(Cell(f"sensitivity_3_bias_{c}", "revisit_family",
                      f"{CAMP}/sensitivity_3", ("Chao-U@bias",), _loc(c),
                      epsilon=0.03))
for c in ("dense", "dead"):
    CELLS.append(Cell(f"family_30_59_{c}", "revisit_family",
                      f"{CAMP}/ablation_p30/{c}",
                      ("Chao-U@pending", "Least-Visited Greedy"), _loc(c),
                      run_start=30))
for c in CONDITIONS:
    CELLS.append(Cell(f"family_eps3_{c}", "revisit_family",
                      f"results/localization/eps3_family/ekf_{c}",
                      ("Chao-U@pending", "Least-Visited Greedy"), _loc(c),
                      epsilon=0.03, range_m=None))
CELLS.append(Cell("eps3_sparse_rerun", "revisit_family",
                  "results/localization/eps3_family/ekf_sparse",
                  ("Frontier", "Chao-U@bias", "Chao-U@bias_cap"), "ekf_sparse",
                  epsilon=0.03, range_m=None))

# Information-gain frontier.
for eps in (0.01, 0.03):
    for c in CONDITIONS:
        CELLS.append(Cell(f"frontier_utility_{c}_eps{eps * 100:g}",
                          "frontier_utility",
                          f"results/localization/frontier_utility/ekf_{c}",
                          ("Frontier-Utility",), _loc(c), epsilon=eps,
                          range_m=None))

# Filter ablation. The naive update ignores the neighbour covariance and does
# not depend on the nominal variant; those runs were made with the inflation
# variant, which is the value recorded in their CSV rows.
for flt, var in (("naive", "inflation"), ("ci_no_skip", "ci")):
    for c in ("dense", "dead"):
        CELLS.append(Cell(f"filter_{flt}_{c}", "filter_ablation",
                          f"results/localization/filter_ablation/{flt}_{c}",
                          ("Chao-U@bias",), _loc(c), variant=var, filter=flt))

# K sensitivity, seeds 30-59 (K = 0.5 is the confirmatory block).
for k in (0.1, 0.25, 1.0, 2.0):
    for c in CONDITIONS:
        CELLS.append(Cell(f"k_sweep_K{k:g}_{c}", "k_sweep",
                          f"results/k_sensitivity/raw/K{k:g}",
                          ("Chao-U@bias",), _loc(c), run_start=30, adaptive_k=k))

# Oracle: frontier that knows the true traversable extent.
for start, sub in ((0, "oracle_trueknown_0_29"), (30, "oracle_trueknown_30_59")):
    for c in CONDITIONS:
        CELLS.append(Cell(f"{sub}_{c}", "oracle", f"results/diagnostics/{sub}",
                          ("Frontier-TrueKnown",), _loc(c), run_start=start))

# Visit-ledger diagnostics: final belief/true maps saved per run.
_MAPS = ("--no-traces", "--save-final-maps",
         "--maps-dir", "results/diagnostics/ledger/maps")
LEDGER = "results/diagnostics/ledger/raw"
CELLS += [
    Cell("ledger_dense_frontier", "ledger", f"{LEDGER}/dense", ("Frontier",),
         "ekf_dense", n_runs=10, extra=_MAPS),
    Cell("ledger_dense_greedy", "ledger", f"{LEDGER}/dense",
         ("Least-Visited Greedy",), "ekf_dense", n_runs=5, extra=_MAPS),
    Cell("ledger_dead_frontier", "ledger", f"{LEDGER}/dead", ("Frontier",),
         "ekf_dead", n_runs=5, extra=_MAPS),
    Cell("ledger_dense_bias", "ledger", f"{LEDGER}/dense_bias",
         ("Chao-U@bias",), "ekf_dense", n_runs=5, extra=_MAPS),
    Cell("ledger_dense_pending", "ledger", f"{LEDGER}/dense_pending",
         ("Chao-U@pending",), "ekf_dense", n_runs=5, extra=_MAPS),
]

BATCHES = tuple(dict.fromkeys(c.batch for c in CELLS))
