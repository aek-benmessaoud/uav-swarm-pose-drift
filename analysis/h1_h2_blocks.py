"""H1/H2 (AUC of coverage, drift regret) for Chao-U@bias vs Frontier, per seed block.

The metrics are not reimplemented here: the script calls
analysis/coverage_metrics.py (AUC and drift regret, from per-step traces) and
analysis/h1_h2_tests.py (Wilcoxon, Holm, Cliff's delta, bootstrap) as
subprocesses, pools seeds 0-29 and 30-59, and checks that the 0-29 block
reproduces the reference tables in results/metrics/.

Outputs (results/summary/h1_h2/):
    auc_0_29.csv / auc_30_59.csv / auc_pooled.csv
    regret_0_29.csv / regret_30_59.csv / regret_pooled.csv
    tests_0_29.csv / tests_30_59.csv / tests_pooled.csv
    tests_by_block.csv          27 rows (9 tests x 3 blocks)
    sanity.txt                  reproduction check of the 0-29 block

Requires the per-step traces of the campaign (not shipped; see README).

Usage:
    python analysis/h1_h2_blocks.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary" / "h1_h2"
PY = sys.executable

CONDITIONS = ("dense", "sparse", "dead")
HORIZONS = (6000, 10000)

CAMPAIGNS = {"0-29": "bias_core", "30-59": "bias_p30"}

REFERENCE = {
    "auc": ROOT / "results/metrics/auc_coverage_bias.csv",
    "regret": ROOT / "results/metrics/drift_regret_bias.csv",
    "tests": ROOT / "results/metrics/h1_h2_bias_tests.csv",
}


def run(script: str, *args: str) -> None:
    command = [PY, str(ROOT / script), *args]
    print("+", " ".join(command[1:]))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:])
        print(result.stderr[-4000:])
        raise SystemExit(f"FAILED: {script}")
    for line in result.stdout.strip().splitlines():
        print("   ", line)


def metrics_for(block: str) -> tuple[Path, Path]:
    auc = OUT / f"auc_{block.replace('-', '_')}.csv"
    regret = OUT / f"regret_{block.replace('-', '_')}.csv"
    run(
        "analysis/coverage_metrics.py",
        "--campaign", CAMPAIGNS[block],
        "--auc-out", str(auc),
        "--regret-out", str(regret),
    )
    return auc, regret


def pool(auc_paths: list[Path], regret_paths: list[Path]) -> tuple[Path, Path]:
    auc = pd.concat([pd.read_csv(p) for p in auc_paths], ignore_index=True)
    regret = pd.concat([pd.read_csv(p) for p in regret_paths], ignore_index=True)
    auc["seed"] = auc["seed"].astype(int)
    regret["seed"] = regret["seed"].astype(int)
    auc = auc.sort_values(["policy", "condition", "T", "seed"]).reset_index(drop=True)
    regret = regret.sort_values(["policy", "condition", "seed"]).reset_index(drop=True)
    if auc.duplicated(["policy", "condition", "T", "seed"]).any():
        raise SystemExit("duplicate AUC rows after pooling")
    if regret.duplicated(["policy", "condition", "seed"]).any():
        raise SystemExit("duplicate regret rows after pooling")
    auc_path = OUT / "auc_pooled.csv"
    regret_path = OUT / "regret_pooled.csv"
    auc.to_csv(auc_path, index=False)
    regret.to_csv(regret_path, index=False)
    print(f"pooled: {len(auc)} AUC rows, {len(regret)} regret rows")
    return auc_path, regret_path


def tests_for(block: str, auc: Path, regret: Path) -> Path:
    out = OUT / f"tests_{block.replace('-', '_')}.csv"
    run(
        "analysis/h1_h2_tests.py",
        "--auc", str(auc),
        "--regret", str(regret),
        "--out", str(out),
        "--chao-policy", "Chao-U@bias",
        "--frontier-policy", "Frontier",
        "--bootstrap", "10000",
        "--bootstrap-seed", "20261025",
    )
    return out


def assemble(block_paths: dict[str, Path]) -> Path:
    frames = []
    for block, path in block_paths.items():
        frame = pd.read_csv(path)
        frame.insert(0, "block", block)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    order = {"0-29": 0, "30-59": 1, "pooled": 2}
    combined["_o"] = combined["block"].map(order)
    combined = (
        combined.sort_values(["_o", "hypothesis", "condition", "horizon_T"])
        .drop(columns="_o")
        .reset_index(drop=True)
    )
    path = OUT / "tests_by_block.csv"
    combined.to_csv(path, index=False, float_format="%.12g")
    return path


def compare_frames(left: pd.DataFrame, right: pd.DataFrame,
                   keys: list[str], value: str) -> tuple[int, float]:
    merged = left.merge(right, on=keys, suffixes=("_new", "_ref"), how="outer",
                        indicator=True)
    if (merged["_merge"] != "both").any():
        missing = merged.loc[merged["_merge"] != "both", keys + ["_merge"]]
        raise SystemExit(f"row mismatch on {keys}:\n{missing.head()}")
    gap = (merged[f"{value}_new"].astype(float)
           - merged[f"{value}_ref"].astype(float)).abs()
    return len(merged), float(gap.max())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: list[str] = []
    metrics = {block: metrics_for(block) for block in CAMPAIGNS}
    auc_pooled, regret_pooled = pool(
        [metrics[b][0] for b in CAMPAIGNS],
        [metrics[b][1] for b in CAMPAIGNS],
    )
    blocks = {
        "0-29": metrics["0-29"],
        "30-59": metrics["30-59"],
        "pooled": (auc_pooled, regret_pooled),
    }
    test_paths = {block: tests_for(block, auc, regret)
                  for block, (auc, regret) in blocks.items()}
    combined_path = assemble(test_paths)

    # ---- sanity 1: AUC and regret tables reproduce the locked bias artifacts
    n_auc, gap_auc = compare_frames(
        pd.read_csv(metrics["0-29"][0]), pd.read_csv(REFERENCE["auc"]),
        ["policy", "condition", "T", "seed"], "auc",
    )
    n_reg, gap_reg = compare_frames(
        pd.read_csv(metrics["0-29"][1]), pd.read_csv(REFERENCE["regret"]),
        ["policy", "condition", "seed"], "regret",
    )

    # ---- sanity 2: the 0-29 test table reproduces h1_h2_bias_tests.csv
    new_tests = pd.read_csv(test_paths["0-29"])
    ref_tests = pd.read_csv(REFERENCE["tests"])
    gaps = {}
    for column in ("wilcoxon_p", "holm_p", "median_chao", "median_frontier",
                   "median_diff", "cliff_delta", "cliff_ci_low", "cliff_ci_high"):
        _, gaps[column] = compare_frames(
            new_tests, ref_tests,
            ["hypothesis", "condition", "horizon_T"], column,
        )
    same_shape = new_tests.shape[0] == ref_tests.shape[0]

    report.append("Sanity - reproduction of the reference bias tables (seeds 0-29)")
    report.append("=" * 62)
    report.append(f"AUC rows compared      : {n_auc}  (ref {len(pd.read_csv(REFERENCE['auc']))})")
    report.append(f"  max |new - ref|      : {gap_auc:.3e}")
    report.append(f"regret rows compared   : {n_reg}  (ref {len(pd.read_csv(REFERENCE['regret']))})")
    report.append(f"  max |new - ref|      : {gap_reg:.3e}")
    report.append(f"H1/H2 test rows        : {len(new_tests)} (ref {len(ref_tests)}), "
                  f"shape_match={same_shape}")
    for column, gap in gaps.items():
        report.append(f"  max |new - ref| {column:<16}: {gap:.3e}")
    ok = (
        gap_auc < 1e-9 and gap_reg < 1e-8 and same_shape
        and all(v < 1e-12 for v in gaps.values())
    )
    report.append("")
    report.append(f"VERDICT: {'PASS' if ok else 'FAIL'}")
    report.append("")
    report.append("Holm family sizes: H1 = 6 tests, H2 = 3 tests, computed")
    report.append("separately inside each block (0-29, 30-59, pooled). No")
    report.append("cross-block correction, no Bonferroni over 27 rows.")
    report.append("Pooled block = union of seeds 0-59 (60 pairs); AUC and regret")
    report.append("are per-run quantities, so pooling is a row union, not a")
    report.append("recomputation.")

    text = "\n".join(report) + "\n"
    (OUT / "sanity.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    table = pd.read_csv(combined_path)
    print(table.to_string(index=False, max_colwidth=14))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
