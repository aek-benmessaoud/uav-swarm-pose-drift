"""The campaign registry names exactly the CSV files written by the runner,
and every shipped per-run CSV of a campaign folder belongs to a cell."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "campaign"))

from cells import CELLS, command, expected_csv  # noqa: E402


def test_cell_names_are_unique():
    names = [c.name for c in CELLS]
    assert len(names) == len(set(names))


def test_runner_writes_the_registered_file(tmp_path):
    cell = next(c for c in CELLS if c.name == "filter_naive_dense")
    method = cell.methods[0]
    cmd = command(cell, method, workers=1, python=sys.executable)
    out_index = cmd.index("--out-dir") + 1
    cmd[out_index] = str(tmp_path)
    cmd[cmd.index("--limit") + 1] = "1"
    cmd.append("--no-traces")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    # 200-step smoke run: patch MAX_STEPS through a tiny wrapper.
    wrapper = tmp_path / "short.py"
    wrapper.write_text(
        "import sys, runpy\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import experiments.run_baseline as rb\n"
        "rb.MAX_STEPS = 200\n"
        "sys.argv = sys.argv[1:]\n"
        "rb.main()\n")
    subprocess.run([sys.executable, str(wrapper)] + cmd[1:], cwd=ROOT,
                   env=env, check=True, capture_output=True)
    expected = Path(expected_csv(cell, method)).name
    assert (tmp_path / expected).exists(), sorted(p.name for p in tmp_path.iterdir())


@pytest.mark.skipif(not (ROOT / "results" / "localization" / "campaign" /
                         "main_B").exists(), reason="results/ not populated")
def test_registry_matches_shipped_csvs():
    expected = {expected_csv(c, m) for c in CELLS if c.in_archive
                for m in c.methods}
    missing = sorted(p for p in expected if not (ROOT / p).exists())
    assert not missing, missing[:5]
    roots = ["results/localization", "results/k_sensitivity/raw",
             "results/diagnostics/ledger/raw",
             "results/diagnostics/oracle_trueknown_0_29",
             "results/diagnostics/oracle_trueknown_30_59"]
    shipped = set()
    for root in roots:
        for path in (ROOT / root).rglob("raw_*.csv"):
            if "traces" not in path.parts:
                shipped.add(path.relative_to(ROOT).as_posix())
    unregistered = sorted(shipped - expected)
    assert not unregistered, unregistered[:5]
