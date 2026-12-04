#!/usr/bin/env python3
"""Download the public 500-pair English-Indonesian PubMed QA benchmark and verify its checksum.

The benchmark is published separately, under CC BY-NC 4.0:
    https://github.com/krisnaparahita/pubmed-enid-medqa-benchmark

This script fetches `data/pubmed_enid_qa_500_items.csv` (one row per item, the layout `remus` reads) into
`data/benchmarks/pubmed_enid/` and checks its sha256 against the published SHA256SUMS. Standard library only.

    python scripts/fetch_benchmark.py                 # into data/benchmarks/pubmed_enid/
    python scripts/fetch_benchmark.py --dest other/   # elsewhere; update evaluation.dataset_path accordingly
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "krisnaparahita/pubmed-enid-medqa-benchmark"
BRANCH = "main"
FILE = "data/pubmed_enid_qa_500_items.csv"
EXPECTED_SHA256 = "f189b59823d3ee8d0b270db3bf975853335d213a40dc70f4a88731347333f303"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{FILE}"
ROOT = Path(__file__).resolve().parents[1]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=ROOT / "data/benchmarks/pubmed_enid", help="destination folder")
    parser.add_argument("--force", action="store_true", help="re-download even if the file is present and correct")
    args = parser.parse_args()

    destination = args.dest / Path(FILE).name
    if destination.exists() and not args.force:
        if sha256(destination.read_bytes()) == EXPECTED_SHA256:
            print(f"{destination} already present with the expected sha256.")
            return 0
        print(f"{destination} exists but its sha256 differs from the published one; re-downloading.")

    print(f"Downloading {RAW_URL} ...")
    with urllib.request.urlopen(RAW_URL, timeout=60) as response:  # noqa: S310 -- fixed https URL
        data = response.read()
    digest = sha256(data)
    if digest != EXPECTED_SHA256:
        print(f"sha256 mismatch: got {digest}, expected {EXPECTED_SHA256}. Nothing written.", file=sys.stderr)
        return 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    rows = data.decode("utf-8-sig").count("\n")
    print(f"Wrote {destination} ({len(data):,} bytes, sha256 verified). Expect 1,000 items (500 pairs); raw line count {rows} includes multi-line fields.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
