#!/usr/bin/env python3
"""Write a seeded sample of the benchmark (whole question pairs, both languages) for smoke tests.

    python scripts/sample_benchmark.py --pairs 25
    -> data/benchmarks/pubmed_enid_sample25/pubmed_enid_qa_sample25_items.csv

Pairs are drawn per task type in proportion to the full set, so the sample keeps the three task groups.
Point `evaluation.dataset_path` at the output (and use a separate `experiment.output_dir`) to try the
pipeline end to end before a full run. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "data/benchmarks/pubmed_enid/pubmed_enid_qa_500_items.csv")
    parser.add_argument("--pairs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dest", type=Path, default=None, help="default: data/benchmarks/pubmed_enid_sample<N>/")
    args = parser.parse_args()

    csv.field_size_limit(10_000_000)
    with args.source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        rows = list(reader)
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"]].append(row)
    pairs_by_task: dict[str, list[str]] = defaultdict(list)
    for pair_id, items in by_pair.items():
        pairs_by_task[items[0]["task_type"]].append(pair_id)

    rng = random.Random(args.seed)
    total = len(by_pair)
    chosen: list[str] = []
    for task_type, pair_ids in sorted(pairs_by_task.items()):
        share = max(1, round(args.pairs * len(pair_ids) / total))
        chosen += rng.sample(sorted(pair_ids), min(share, len(pair_ids)))
    chosen = chosen[: args.pairs]
    # proportional rounding can land one short of the request; top up from the remaining pairs
    remaining = sorted(set(by_pair) - set(chosen))
    if len(chosen) < args.pairs and remaining:
        chosen += rng.sample(remaining, min(args.pairs - len(chosen), len(remaining)))

    dest_dir = args.dest or ROOT / f"data/benchmarks/pubmed_enid_sample{len(chosen)}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    destination = dest_dir / f"pubmed_enid_qa_sample{len(chosen)}_items.csv"
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for pair_id in sorted(chosen):
            for row in by_pair[pair_id]:
                writer.writerow(row)
    print(f"Wrote {destination}: {len(chosen)} pairs, {sum(len(by_pair[p]) for p in chosen)} items.")


if __name__ == "__main__":
    main()
