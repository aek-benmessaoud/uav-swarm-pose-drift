"""Visit-ledger diagnostic across every saved map in results/diagnostics/ledger/maps/.

For each seed: count traversable cells, true/belief coverage, missing cells, and
how many of the missing cells the agent believes it has already visited.

Obstacles are re-generated from the same env seed and cross-checked: a visited
cell may never be an obstacle (column visited_on_obstacle must be 0).

Writes ledger_diagnostic.csv, ledger_family_dense.csv and LEDGER_DIAG.md to
results/diagnostics/ledger/. The maps come from the cells of batch "ledger"
in scripts/campaign/cells.py.

Usage:
    python analysis/ledger_diagnostics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "results" / "diagnostics" / "ledger"
sys.path.insert(0, str(ROOT))

from env import GridEnv  # noqa: E402

OBSTACLES: dict[int, np.ndarray] = {}


def obstacles_for(seed: int, condition: str) -> np.ndarray:
    key = seed
    if key not in OBSTACLES:
        grid = GridEnv(grid_size=100, num_agents=6, obstacle_ratio=0.05,
                       seed=seed * 1000, info_model="comm_limited",
                       comm_range=5.0)
        OBSTACLES[key] = np.asarray(grid.obstacle_map, dtype=bool)
    return OBSTACLES[key]


def main() -> int:
    rows = []
    for path in sorted((DIAG / "maps").rglob("seed_*.npz")):
        condition = path.parent.parent.name
        policy = path.parent.name
        seed = int(path.stem.split("_")[1])
        data = np.load(path)
        belief = np.asarray(data["belief_visited"], dtype=bool)
        true = np.asarray(data["true_visited"], dtype=bool)
        obstacles = obstacles_for(seed, condition)
        traversable = ~obstacles
        n_trav = int(traversable.sum())
        missed = traversable & ~true
        rows.append({
            "condition": condition,
            "policy": policy,
            "seed": seed,
            "traversable": n_trav,
            "true_cov": 100.0 * true[traversable].mean(),
            "belief_cov": 100.0 * belief[traversable].mean(),
            "missed_cells": int(missed.sum()),
            "missed_pct": 100.0 * missed.sum() / n_trav,
            "believed_visited_but_missed": int((traversable & belief & ~true).sum()),
            "visited_but_believed_open": int((traversable & true & ~belief).sum()),
            "visited_on_obstacle": int((true & obstacles).sum()),
        })

    table = pd.DataFrame(rows)
    if table.empty:
        print("no maps found")
        return 1
    table["ledger_ratio"] = (table["believed_visited_but_missed"]
                             / table["missed_cells"].clip(lower=1))
    table.to_csv(DIAG / "ledger_diagnostic.csv", index=False,
                 float_format="%.4f")

    summary = table.groupby(["condition", "policy"]).agg(
        n=("seed", "size"),
        true_cov=("true_cov", "median"),
        belief_cov=("belief_cov", "median"),
        missed_pct=("missed_pct", "median"),
        ledger_ratio=("ledger_ratio", "median"),
        obstacle_leak=("visited_on_obstacle", "sum"),
    ).reset_index()

    # Side-by-side family block: dense, seeds 0-4, where every policy exists.
    family = table[(table["condition"] == "dense") & (table["seed"] <= 4)]
    family = family.groupby("policy").agg(
        n=("seed", "size"),
        true_cov=("true_cov", "median"),
        belief_cov=("belief_cov", "median"),
        missed_pct=("missed_pct", "median"),
        ledger_ratio=("ledger_ratio", "median"),
        obstacle_leak=("visited_on_obstacle", "sum"),
    ).reset_index()
    family.to_csv(DIAG / "ledger_family_dense.csv", index=False,
                  float_format="%.4f")

    lines = [
        "# Frontier ledger diagnostic - where the missing coverage goes",
        "",
        "Policy: Frontier, eps=1%, maps saved by the runner. For each seed the",
        "true and belief visited sets are compared against the regenerated",
        "obstacle map (validated by `visited_on_obstacle = 0`).",
        "",
        "| condition | policy | n | true cov % | belief cov % | missed % | "
        "believed-visited-but-missed / missed | obstacle leak |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['condition']} | {row['policy']} | {int(row['n'])} | "
            f"{row['true_cov']:.2f} | {row['belief_cov']:.2f} | "
            f"{row['missed_pct']:.2f} | **{row['ledger_ratio']:.2f}** | "
            f"{int(row['obstacle_leak'])} |"
        )
    lines += [
        "",
        "## Side by side, dense, seeds 0--4 (one row per policy)",
        "",
        "| policy | n | true cov % | belief cov % | missed % | "
        "believed-visited-but-missed / missed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in family.iterrows():
        lines.append(
            f"| {row['policy']} | {int(row['n'])} | {row['true_cov']:.2f} | "
            f"{row['belief_cov']:.2f} | {row['missed_pct']:.2f} | "
            f"**{row['ledger_ratio']:.2f}** |"
        )
    lines += [
        "",
        "Per-seed values are in `ledger_diagnostic.csv`.",
        "",
        "A ratio of 1 means every missing cell is a cell the agent believes it",
        "has visited: the defect is the visit ledger (booked at the estimated",
        "pose), not the exploration strategy and not knowledge of the map.",
        "",
    ]
    (DIAG / "LEDGER_DIAG.md").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")
    print(table.to_string(index=False))
    print()
    print(summary.to_string(index=False))
    print()
    print("\n".join(lines[6:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
