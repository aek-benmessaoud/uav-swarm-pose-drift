"""Jaccard batch: belief vs true visited cells for Chao-U@bias and Frontier.

Runs the 3 EKF conditions x 2 policies x 30 seeds (180 runs) with
--save-final-maps, then computes

    J = |belief_visited & true_visited| / |belief_visited | true_visited|

Outputs:

  results/diagnostics/jaccard/raw/*.csv
  results/localization/campaign/maps_bias/<condition>/<policy>/seed_<N>.npz
  results/diagnostics/jaccard/jaccard_final.csv
  results/metrics/jaccard_final_b6_bias.csv
  results/diagnostics/jaccard/manifest.json
  results/diagnostics/jaccard/SHA256SUMS.txt

The runner is resumable: run_baseline.py skips seeds already in the CSV. Map
files are written before each CSV row, so a seed present in the CSV always
has its map.

Usage:
    python experiments/run_jaccard_maps.py [--workers 4]
    python experiments/run_jaccard_maps.py --analyze-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JACCARD_ROOT = ROOT / "results" / "diagnostics" / "jaccard"
RAW_DIR = JACCARD_ROOT / "raw"
MAPS_DIR = ROOT / "results" / "localization" / "campaign" / "maps_bias"
LOCAL_JACCARD = JACCARD_ROOT / "jaccard_final.csv"
METRICS_JACCARD = ROOT / "results" / "metrics" / "jaccard_final_b6_bias.csv"
LOG_PATH = JACCARD_ROOT / "jaccard.log"
MANIFEST_PATH = JACCARD_ROOT / "manifest.json"
SHA_PATH = JACCARD_ROOT / "SHA256SUMS.txt"
STATUS_PATH = JACCARD_ROOT / "status.log"

CONDITIONS = [("dense", "ekf_dense"), ("sparse", "ekf_sparse"),
              ("dead", "ekf_dead")]
POLICIES = ["Chao-U@bias", "Frontier"]
SEEDS = list(range(30))
MAP_KEYS = {"belief_visited", "true_visited"}


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def already_complete() -> bool:
    if not MANIFEST_PATH.exists():
        return False
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return manifest.get("status") == "COMPLETE"


def write_status(text: str) -> None:
    JACCARD_ROOT.mkdir(parents=True, exist_ok=True)
    with STATUS_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"{utc_now()} {text}\n")


def run_command(command: list[str], log_stream) -> int:
    log_stream.write("\n$ " + " ".join(command) + "\n")
    log_stream.flush()
    completed = subprocess.run(
        command, cwd=str(ROOT), stdout=log_stream, stderr=subprocess.STDOUT,
        text=True,
    )
    log_stream.write(f"# exit={completed.returncode}\n")
    log_stream.flush()
    return int(completed.returncode)


def raw_csvs(loc: str) -> list[Path]:
    stem = f"raw_comm_limited@{loc}@eps1pct_V2@filter-ci@range5m__"
    return sorted(RAW_DIR.glob(stem + "*.csv"))


def read_runs(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as stream:
        return {int(row["run"]) for row in csv.DictReader(stream)}


def condition_sanity(condition: str, loc: str) -> dict:
    files = raw_csvs(loc)
    by_policy = {path.name: len(read_runs(path)) for path in files}
    missing_rows = {}
    for path in files:
        missing = sorted(set(SEEDS) - read_runs(path))
        if missing:
            missing_rows[path.name] = missing
    missing_maps = {}
    for policy in POLICIES:
        directory = MAPS_DIR / condition / policy
        missing = [seed for seed in SEEDS
                   if not (directory / f"seed_{seed}.npz").exists()]
        if missing:
            missing_maps[policy] = missing
    return {
        "condition": condition,
        "raw_files": by_policy,
        "raw_rows_total": sum(by_policy.values()),
        "missing_rows": missing_rows,
        "missing_maps": missing_maps,
        "ok": not missing_rows and not missing_maps,
    }


def jaccard_for(path: Path) -> tuple[float, int, int, int]:
    with np.load(path) as archive:
        if set(archive.files) != MAP_KEYS:
            raise ValueError(f"{path}: keys={archive.files}, expected {MAP_KEYS}")
        belief = np.asarray(archive["belief_visited"])
        truth = np.asarray(archive["true_visited"])
    if belief.shape != (100, 100) or truth.shape != (100, 100):
        raise ValueError(
            f"{path}: shapes belief={belief.shape}, true={truth.shape}"
        )
    if belief.dtype != np.bool_ or truth.dtype != np.bool_:
        raise ValueError(
            f"{path}: dtypes belief={belief.dtype}, true={truth.dtype}"
        )
    intersection = int(np.count_nonzero(belief & truth))
    union = int(np.count_nonzero(belief | truth))
    value = float(intersection / union) if union else 1.0
    return value, int(belief.sum()), int(truth.sum()), union


def compute_jaccard() -> dict:
    rows = []
    validation = {}
    for policy in POLICIES:
        for condition, _ in CONDITIONS:
            values = []
            for seed in SEEDS:
                path = MAPS_DIR / condition / policy / f"seed_{seed}.npz"
                if not path.exists():
                    raise FileNotFoundError(path)
                value, n_belief, n_true, union = jaccard_for(path)
                rows.append((policy, condition, seed, value))
                values.append(value)
                validation[f"{condition}/{policy}/seed_{seed}"] = {
                    "jaccard": value,
                    "belief_cells": n_belief,
                    "true_cells": n_true,
                    "union_cells": union,
                }
            if not all(0.0 <= value <= 1.0 for value in values):
                raise ValueError(f"Jaccard out of [0,1] for {condition}/{policy}")
    header = ["policy", "condition", "seed", "jaccard"]
    for path in (LOCAL_JACCARD, METRICS_JACCARD):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for policy, condition, seed, value in rows:
                writer.writerow([policy, condition, seed, f"{value:.17g}"])
    values = [row[3] for row in rows]
    per_condition = {}
    for condition, _ in CONDITIONS:
        subset = [row[3] for row in rows if row[1] == condition]
        per_condition[condition] = {
            "n": len(subset),
            "min": float(np.min(subset)),
            "median": float(np.median(subset)),
            "max": float(np.max(subset)),
        }
    return {
        "rows": len(rows),
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
        "per_condition": per_condition,
        "validation": validation,
    }


def write_hashes(extra: list[Path]) -> dict:
    entries = []
    paths = list(RAW_DIR.glob("*.csv")) + list(MAPS_DIR.rglob("*.npz"))
    paths += [LOCAL_JACCARD, METRICS_JACCARD, *extra]
    seen = set()
    for path in sorted(paths, key=lambda item: str(item).lower()):
        if not path.exists() or path in seen:
            continue
        seen.add(path)
        entries.append((path, sha256_file(path)))
    maps_entries = [(path, digest) for path, digest in entries
                    if path.suffix == ".npz"]
    raw_entries = [(path, digest) for path, digest in entries
                   if path.parent == RAW_DIR]
    with SHA_PATH.open("w", encoding="utf-8") as stream:
        for path, digest in entries:
            stream.write(f"{digest}  {path.relative_to(ROOT)}\n")
        stream.write(
            "MAPS_BUNDLE_SHA256  "
            + hashlib.sha256(
                "\n".join(f"{p.relative_to(ROOT)}:{d}"
                          for p, d in maps_entries).encode("utf-8")
            ).hexdigest()
            + "\n"
        )
        stream.write(
            "RAW_BUNDLE_SHA256  "
            + hashlib.sha256(
                "\n".join(f"{p.relative_to(ROOT)}:{d}"
                          for p, d in raw_entries).encode("utf-8")
            ).hexdigest()
            + "\n"
        )
    return {
        "files": len(entries),
        "maps": len(maps_entries),
        "raw_csvs": len(raw_entries),
        "sha256sums": sha256_file(SHA_PATH),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--analyze-only", action="store_true",
                        help="skip runs; validate maps and recompute Jaccard")
    parser.add_argument("--force", action="store_true",
                        help="proceed even if a COMPLETE manifest exists")
    args = parser.parse_args()

    if not args.analyze_only and not args.force and already_complete():
        print(json.dumps({
            "status": "ALREADY_COMPLETE",
            "manifest": str(MANIFEST_PATH),
        }, indent=2))
        return 0

    JACCARD_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    write_status("Jaccard batch START")
    started = utc_now()
    commands = []
    conditions_sanity = []
    error = None

    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write("\n" + "=" * 78 + "\n")
        log.write(f"{started} Jaccard batch start workers={args.workers} "
                  f"analyze_only={args.analyze_only}\n")
        log.flush()
        try:
            for condition, loc in CONDITIONS:
                command = [
                    sys.executable, "-X", "utf8",
                    str(ROOT / "experiments" / "run_baseline.py"),
                    "--info-model", "comm_limited",
                    "--methods", "Frontier,Chao-U",
                    "--run-start", "0",
                    "--limit", "30",
                    "--workers", str(args.workers),
                    "--range-measurement-range-m", "5",
                    "--chao-bias",
                    "--loc", loc,
                    "--loc-error-epsilon", "0.01",
                    "--map-obstacle-rule", "V2",
                    "--localization-variant", "ci",
                    "--out-dir", str(RAW_DIR),
                    "--save-final-maps",
                    "--maps-dir", str(MAPS_DIR),
                    "--no-traces",
                ]
                commands.append(command)
                if not args.analyze_only:
                    code = run_command(command, log)
                    if code != 0:
                        raise RuntimeError(
                            f"run_baseline.py failed for {condition}: exit={code}"
                        )
                sanity = condition_sanity(condition, loc)
                conditions_sanity.append(sanity)
                log.write(
                    f"{utc_now()} {condition} sanity: "
                    f"raw_rows={sanity['raw_rows_total']} ok={sanity['ok']}\n"
                )
                log.flush()
                if not sanity["ok"]:
                    raise RuntimeError(
                        f"{condition} incomplete: {sanity}"
                    )

            jaccard = compute_jaccard()
            log.write(
                f"{utc_now()} Jaccard: rows={jaccard['rows']} "
                f"min={jaccard['min']:.6f} median={jaccard['median']:.6f} "
                f"max={jaccard['max']:.6f}\n"
            )
            log.flush()
        except Exception as exc:  # noqa: BLE001 - batch status must persist
            error = f"{type(exc).__name__}: {exc}"
            log.write(f"{utc_now()} Jaccard batch FAILED: {error}\n")
            log.flush()

    if error is not None:
        write_status(f"Jaccard batch FAILED {error}")
        manifest = {
            "batch": "Jaccard batch",
            "status": "FAILED",
            "started_utc": started,
            "finished_utc": utc_now(),
            "error": error,
            "conditions": [name for name, _ in CONDITIONS],
            "policies": POLICIES,
            "seeds": [SEEDS[0], SEEDS[-1]],
            "commands": commands,
            "sanity": conditions_sanity,
        }
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return 1

    manifest = {
        "batch": "Jaccard batch",
        "status": "COMPLETE",
        "started_utc": started,
        "finished_utc": utc_now(),
        "conditions": [name for name, _ in CONDITIONS],
        "policies": POLICIES,
        "seeds": [SEEDS[0], SEEDS[-1]],
        "runs_expected": len(CONDITIONS) * len(POLICIES) * len(SEEDS),
        "commands": commands,
        "sanity": conditions_sanity,
        "jaccard": {
            "rows": jaccard["rows"],
            "min": jaccard["min"],
            "median": jaccard["median"],
            "max": jaccard["max"],
            "per_condition": jaccard["per_condition"],
        },
        "notes": [
            "belief_visited = fleet union of local_visit_count > 0",
            "true_visited = global ground-truth visit_count > 0",
            "J = |belief & true| / |belief | true|; empty union -> 1.0",
            "Chao-U variant = bias (not bias_cap).",
        ],
    }
    manifest["hashes"] = write_hashes([Path(__file__)])
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Final SHA file also covers the manifest itself.
    write_hashes([Path(__file__), MANIFEST_PATH])
    write_status("Jaccard batch COMPLETE")
    print(json.dumps({
        "status": manifest["status"],
        "runs": manifest["runs_expected"],
        "jaccard_rows": jaccard["rows"],
        "jaccard_median": jaccard["median"],
        "manifest": str(MANIFEST_PATH),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
