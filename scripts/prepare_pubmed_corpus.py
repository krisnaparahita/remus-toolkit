#!/usr/bin/env python3
"""Split the bilingual PubMed corpus CSV into the two per-language retrieval corpora the configs expect.

Input: *The PubMed Bilingual Medical Corpus (EN-ID), Volume 1* by IndoHealth-NLP (4,996 paired rows), or its
free 150-row sample (same columns; see docs/data.md). The source file is never modified. Each row gets a
stable `document_id` (`pubmed-enid-<row number>`) shared by its English and Indonesian copy; the benchmark's
`ground_truth_docs` values use the same ids, which is what makes retrieval scorable.

Output (the `corpus.paths` of configs/experiment.yaml):
    data/corpus/en/pubmed_enid.csv     columns: document_id, text   (English)
    data/corpus/id/pubmed_enid.csv     columns: document_id, text   (Indonesian)

    python scripts/prepare_pubmed_corpus.py --source path/to/PubMed_Bilingual_Medical_Corpus_EN_ID_Vol_1.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

FIELD_SIZE_LIMIT = 10_000_000  # some abstracts exceed Python's default 131072 limit
ROOT = Path(__file__).resolve().parents[1]

SOURCE_COLUMNS = {
    "en": "Inggris_Ringkasan",
    "id": "Indonesia_Terjemahan",
}


def iter_source_rows(source_path: Path) -> Iterable[dict[str, str]]:
    csv.field_size_limit(FIELD_SIZE_LIMIT)
    with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_language_corpus(path: Path, rows: list[dict[str, str]], column: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["document_id", "text"])
        writer.writeheader()
        for row in rows:
            text = (row.get(column) or "").strip()
            if not text:
                continue
            writer.writerow({"document_id": row["document_id"], "text": text})
            count += 1
    return count


def prepare(source_path: Path, output_root: Path) -> dict[str, int]:
    rows = list(iter_source_rows(source_path))
    missing = [column for column in SOURCE_COLUMNS.values() if rows and column not in rows[0]]
    if missing:
        raise ValueError(f"{source_path} lacks the expected columns {missing}; found {list(rows[0])}")
    for index, row in enumerate(rows, start=1):
        row["document_id"] = f"pubmed-enid-{index:05d}"

    counts = {}
    for language, column in SOURCE_COLUMNS.items():
        destination = output_root / language / "pubmed_enid.csv"
        counts[language] = write_language_corpus(destination, rows, column)
    counts["source_rows"] = len(rows)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="the corpus CSV (full Vol. 1 or the 150-row sample)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/corpus")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if not arguments.source.exists():
        raise FileNotFoundError(f"Missing corpus file: {arguments.source}")
    written = prepare(arguments.source, arguments.output_root)
    print(json.dumps({"written": written, "output_root": str(arguments.output_root)}, indent=2))
