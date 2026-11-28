"""Final maps of one paired seed: cells booked as visited but never entered.

Nearest-frontier and Chao-U, dense EKF, epsilon = 1 %, seed 0. Obstacles are
regenerated from the environment seed as in analysis/ledger_diagnostics.py.

Inputs: results/diagnostics/ledger/maps/dense/{Frontier,Chao-U@bias}/seed_0.npz

Usage:
    python scripts/figures/fig_ledger_maps.py [--seed 0]
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MAPS = ROOT / "results" / "diagnostics" / "ledger" / "maps" / "dense"
OUT = ROOT / "figures"

_spec = importlib.util.spec_from_file_location(
    "ledger_diagnostics", ROOT / "analysis" / "ledger_diagnostics.py")
ledger = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ledger)

POLICIES = (("Frontier", "Nearest-frontier"), ("Chao-U@bias", "Chao-U"))
COLOURS = {"obstacle": "0.25", "visited": "#cfe3f3",
           "booked_missed": "#d62728", "entered_unbooked": "#1f77b4"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    seed = parser.parse_args().seed

    plt.rcParams.update({"font.family": "serif", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    cmap = ListedColormap([COLOURS["obstacle"], COLOURS["visited"],
                           COLOURS["booked_missed"], COLOURS["entered_unbooked"]])
    obstacles = ledger.obstacles_for(seed, "dense")
    traversable = ~obstacles

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.75))
    for ax, (policy, label) in zip(axes, POLICIES):
        data = np.load(MAPS / policy / f"seed_{seed}.npz")
        true, belief = data["true_visited"], data["belief_visited"]
        booked_missed = traversable & belief & ~true
        image = np.ones(true.shape, dtype=int)
        image[obstacles] = 0
        image[booked_missed] = 2
        image[traversable & true & ~belief] = 3
        ax.imshow(image.T, origin="lower", cmap=cmap, vmin=0, vmax=3,
                  interpolation="nearest")
        missed = int((traversable & ~true).sum())
        ax.set_title(f"{label}: true {100 * true[traversable].mean():.1f}%, "
                     f"belief {100 * belief[traversable].mean():.2f}%\n"
                     f"{missed} cells missed, {int(booked_missed.sum())} of "
                     f"them booked as visited", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [Patch(color=COLOURS["visited"], label="truly visited"),
               Patch(color=COLOURS["booked_missed"], label="booked, never entered"),
               Patch(color=COLOURS["entered_unbooked"], label="entered, not booked"),
               Patch(color=COLOURS["obstacle"], label="obstacle")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig_ledger_maps.pdf"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
