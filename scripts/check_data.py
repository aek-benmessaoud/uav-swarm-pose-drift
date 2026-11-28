"""Verify the shipped data against results/SHA256SUMS.txt.

Usage (from the repository root):
    python scripts/check_data.py
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    sums = ROOT / "results" / "SHA256SUMS.txt"
    bad = missing = 0
    lines = [l for l in sums.read_text(encoding="utf-8").splitlines() if l.strip()]
    for line in lines:
        digest, rel = line.split(maxsplit=1)
        path = ROOT / rel
        if not path.exists():
            missing += 1
            print(f"missing  {rel}")
        elif sha256(path) != digest:
            bad += 1
            print(f"changed  {rel}")
    print(f"{len(lines)} files listed, {missing} missing, {bad} changed")
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
