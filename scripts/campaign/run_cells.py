"""Run campaign cells from scripts/campaign/cells.py.

Run from the repository root. Each cell is resumable: seeds already present
in the output CSV are skipped, so the command can be interrupted and
restarted. Per-step traces are written next to the CSVs (about 28 MB per
run) unless --no-traces is given.

Examples:
    python scripts/campaign/run_cells.py --list
    python scripts/campaign/run_cells.py --cell main_B_dense --workers 4
    python scripts/campaign/run_cells.py --batch main --workers 4 --no-traces
    python scripts/campaign/run_cells.py --cell main_B_dense --dry-run
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "campaign"))

from cells import BATCHES, CELLS, command, expected_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--cell", action="append", default=[],
                     help="cell name (repeatable)")
    sel.add_argument("--batch", choices=BATCHES)
    sel.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true", help="list cells and exit")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands without running them")
    args = ap.parse_args()

    if args.list:
        for cell in CELLS:
            flag = "" if cell.in_archive else "  (not in archive)"
            seeds = f"{cell.run_start}-{cell.run_start + cell.n_runs - 1}"
            print(f"{cell.batch:16s} {cell.name:32s} seeds {seeds:6s} "
                  f"{', '.join(cell.methods)}{flag}")
        return 0

    if args.cell:
        known = {c.name: c for c in CELLS}
        unknown = [n for n in args.cell if n not in known]
        if unknown:
            ap.error(f"unknown cell(s): {', '.join(unknown)}")
        selected = [known[n] for n in args.cell]
    elif args.batch:
        selected = [c for c in CELLS if c.batch == args.batch]
    elif args.all:
        selected = list(CELLS)
    else:
        ap.error("choose --cell, --batch, --all or --list")

    env = dict(os.environ)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env.setdefault(var, "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    for cell in selected:
        for method in cell.methods:
            cmd = command(cell, method, workers=args.workers,
                          python=sys.executable)
            if args.no_traces and "--no-traces" not in cmd:
                cmd.append("--no-traces")
            print(f"[{cell.name}] {method} -> {expected_csv(cell, method)}",
                  flush=True)
            if args.dry_run:
                print("  " + " ".join(cmd[1:]), flush=True)
                continue
            completed = subprocess.run(cmd, cwd=ROOT, env=env)
            if completed.returncode != 0:
                print(f"FAILED: {cell.name} {method}", flush=True)
                return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
