"""Run one follow-up batch from scripts/followup/batches.py.

Run from the repository root:

    python scripts/followup/run_batch.py --list
    python scripts/followup/run_batch.py --batch fix_calibrated --workers 4

Results go to results/followup/<batch>/runs.jsonl (one JSON line per run)
and, for batches that sample the stopping signals, signals.jsonl.gz. The
two pilot batches write a CSV with a reduced set of columns
(results/followup/fix_pilots/fix_scale_pilot.csv,
results/followup/rendezvous_pilot/pilot.csv). A batch is resumable: runs
already present in runs.jsonl are skipped.
"""

import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batches import BATCHES, COND, ENVIRONMENTS, specs  # noqa: E402

PILOT_FIELDS = {
    "fix_scale_pilot": ["final_coverage_true", "rmse_xy_m", "rmse_xy_m_final",
                        "anees_mean", "mm_accepts"],
    "rendezvous_pilot": ["final_coverage_true", "steps_90", "rmse_xy_m",
                         "rmse_xy_m_final", "anees_mean", "rv_episodes",
                         "rv_step_frac", "ci_skipped_frac"],
}
PILOT_OUTPUT = {
    "fix_scale_pilot": ("fix_pilots", "fix_scale_pilot.csv"),
    "rendezvous_pilot": ("rendezvous_pilot", "pilot.csv"),
}


def _set_environment(maze):
    """Select the grid class used by the localization episode.

    maze=True installs the indoor floor plan (walls replace the random
    obstacles); maze=False restores the default GridEnv, so a worker process
    that ran a floor-plan job never carries it over to the next job.
    """
    import numpy as np
    from scipy.ndimage import label

    import experiments.localization as loc
    from env import GridEnv, build_maze_obstacles

    if not maze:
        loc.GridEnv = GridEnv
        return

    class MazeGridEnv(GridEnv):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.obstacle_map = build_maze_obstacles(
                self.grid_size, self.seed, wall_spacing=25, gap_size=9)
            self.reset()
            lab, _ = label(~self.obstacle_map)
            ids = {lab[p[0], p[1]] for p in self.agent_positions} - {0}
            # Coverage is measured on the free cells reachable by the agents.
            self.traversable = int(np.isin(lab, list(ids)).sum())

    loc.GridEnv = MazeGridEnv


def _key(record):
    return json.dumps({k: record[k] for k in sorted(record)
                       if k in ("method", "policy", "cond", "env", "seed",
                                "variant", "r_scale", "fix", "tau")},
                      sort_keys=True)


def job(args):
    batch, spec, every = args
    from experiments.localization import run_localization_episode
    method, variant = spec["policy"]
    env = spec.get("env")
    extra = {}
    _set_environment(env == "maze")
    if env is not None:
        extra.update(ENVIRONMENTS[env])
    if spec.get("map_match") is not None:
        extra["map_match"] = spec["map_match"]
    if spec.get("rendezvous") is not None:
        extra["rendezvous"] = spec["rendezvous"]
    if spec.get("heading_bias"):
        extra["heading_bias"] = spec["heading_bias"]
    seed = spec["seed"]
    result = run_localization_episode(
        method, "comm_limited", seed, seed * 1000, COND[spec["cond"]],
        chao_variant=variant, range_variant="ci", map_obstacle_rule="V2",
        range_measurement_range_m=5.0, loc_error_epsilon=0.01,
        return_trace=False, sample_signal_every=every, **extra)
    samples = result.pop("signal_samples", None) or []
    tag = method + ("@" + variant if variant else "")
    if batch in PILOT_FIELDS:
        row = {"policy": method, "cond": spec["cond"], **spec.get("record", {}),
               "seed": seed}
        if batch == "rendezvous_pilot":
            row = {"cond": spec["cond"], **spec["record"], "seed": seed}
        row.update({k: result.get(k) for k in PILOT_FIELDS[batch]})
        return row, []
    row = {k: x for k, x in result.items()
           if isinstance(x, (int, float, str, bool)) or x is None}
    if batch in ("reproduction", "ledger_repair"):
        row.update(method=method, cond=spec["cond"], seed=seed,
                   variant=variant or "")
        labels = {}
    elif env is not None:
        labels = dict(policy=tag, env=env, seed=seed)
        row.update(labels)
    else:
        labels = dict(policy=tag, cond=spec["cond"], seed=seed)
        row.update(labels, **spec.get("record", {}))
    for sample in samples:
        sample.update(labels)
        if env is not None:
            sample["traversable"] = None
    return row, samples


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--batch", choices=list(BATCHES))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.list or not args.batch:
        for name in BATCHES:
            print(f"{name:22s} {len(specs(name)):4d} runs"
                  f"{'  (signals)' if BATCHES[name] else ''}")
        return 0

    every = BATCHES[args.batch]
    todo = specs(args.batch)

    if args.batch in PILOT_FIELDS:
        import pandas as pd
        folder, name = PILOT_OUTPUT[args.batch]
        out = ROOT / "results" / "followup" / folder / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with Pool(args.workers) as pool:
            rows = [r for r, _ in pool.map(
                job, [(args.batch, s, every) for s in todo])]
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"wrote {out} ({len(rows)} runs)")
        return 0

    out_dir = ROOT / "results" / "followup" / args.batch
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_path = out_dir / "runs.jsonl"
    done = set()
    if runs_path.exists():
        with runs_path.open(encoding="utf-8") as stream:
            done = {_key(json.loads(line)) for line in stream if line.strip()}

    def spec_key(spec):
        method, variant = spec["policy"]
        rec = {"seed": spec["seed"], **spec.get("record", {})}
        if args.batch in ("reproduction", "ledger_repair"):
            rec.update(method=method, cond=spec["cond"], variant=variant or "")
        elif spec.get("env") is not None:
            rec.update(policy=method + ("@" + variant if variant else ""),
                       env=spec["env"])
        else:
            rec.update(policy=method + ("@" + variant if variant else ""),
                       cond=spec["cond"])
        return _key(rec)

    todo = [s for s in todo if spec_key(s) not in done]
    print(f"{args.batch}: {len(todo)} runs to do ({len(done)} already done)",
          flush=True)
    if not todo:
        return 0
    started = time.time()
    signals_path = out_dir / "signals.jsonl.gz"
    with Pool(args.workers) as pool, runs_path.open("a", encoding="utf-8") as runs:
        signals = gzip.open(signals_path, "at", encoding="utf-8") if every else None
        try:
            for i, (row, samples) in enumerate(pool.imap_unordered(
                    job, [(args.batch, s, every) for s in todo]), start=1):
                runs.write(json.dumps(row) + "\n")
                runs.flush()
                if signals is not None:
                    for sample in samples:
                        signals.write(json.dumps(sample) + "\n")
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  {time.time() - started:.0f} s",
                          flush=True)
        finally:
            if signals is not None:
                signals.close()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    raise SystemExit(main())
