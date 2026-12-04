#!/usr/bin/env python3
"""Re-read the judge scores of finished run reports from the raw judge replies saved in them, with the current
parser (`remus.evaluation._parse_judge_reply`). No model is loaded and nothing is re-judged.

Use it after a fix to how judge replies are read: every `<metric>_judge_raw` field is parsed again, the score
next to it is replaced when the result differs, `hallucination_rate` is recomputed from a changed
`faithfulness` (when the run lists it), and the per-item threshold fields are recomputed from the run's own
thresholds. The original reports are left untouched; corrected copies go to a separate folder.

    python scripts/reparse_judge_scores.py artifacts/runs/judge
    python scripts/reparse_judge_scores.py artifacts/runs/judge --out artifacts/runs/judge-reparsed

Each changed item gets `judge_reparse = {metric: {"old": ..., "new": ...}}`; each report gets a top-level
`judge_reparse` record (date, parser rule, number of changed scores per metric) and a note.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from remus.evaluation import _MAX_BARE_SCORE_REPLY_CHARS, _parse_judge_reply  # noqa: E402

RAW_SUFFIX = "_judge_raw"


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isnan(value)


def reparse_report(record: dict) -> Counter:
    config = record["config"]
    metrics_listed = set(config["evaluation"].get("metrics") or [])
    thresholds = config["evaluation"].get("thresholds") or {}
    changed: Counter = Counter()
    for item in record["metrics"]:
        changes = {}
        for key, raw in list(item.items()):
            if not key.endswith(RAW_SUFFIX) or not isinstance(raw, str):
                continue
            metric = key[: -len(RAW_SUFFIX)]
            with contextlib.redirect_stdout(io.StringIO()):  # the parser warns per unreadable reply
                new = _parse_judge_reply(raw, metric)
            old = item.get(metric)
            if not _same(old, new):
                item[metric] = new
                changes[metric] = {"old": old, "new": new}
                changed[metric] += 1
        if "faithfulness" in changes and "hallucination_rate" in metrics_listed:
            faithfulness = item["faithfulness"]
            item["hallucination_rate"] = 1.0 - float(faithfulness) if _is_number(faithfulness) else math.nan
            changed["hallucination_rate"] += 1
        if changes:
            passes = {
                metric: item[metric] >= threshold
                for metric, threshold in thresholds.items()
                if metric in item and _is_number(item[metric])
            }
            item["threshold_pass"] = passes
            item["passed_all_thresholds"] = all(passes.values()) if passes else None
            item["judge_reparse"] = changes
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a folder of run reports, for example artifacts/runs/judge")
    parser.add_argument("--out", type=Path, default=None, help="default: <folder>-reparsed next to the folder")
    args = parser.parse_args()
    folder = args.folder if args.folder.is_absolute() else ROOT / args.folder
    out = args.out or folder.with_name(folder.name + "-reparsed")
    out = out if out.is_absolute() else ROOT / out
    if out.resolve() == folder.resolve():
        sys.exit("--out must differ from the input folder; the original reports are never overwritten")
    out.mkdir(parents=True, exist_ok=True)

    today = datetime.datetime.now(datetime.timezone.utc).isoformat()
    total: Counter = Counter()
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict) or "metrics" not in record or "config" not in record:
            continue
        changed = reparse_report(record)
        total.update(changed)
        record["judge_reparse"] = {
            "reparsed_at_utc": today,
            "rule": f"'Score: <n>' anywhere; otherwise a bare 0-1 number only if the reply is at most "
                    f"{_MAX_BARE_SCORE_REPLY_CHARS} characters; otherwise NaN",
            "source_file": path.name,
            "changed_scores": dict(changed),
        }
        note = f"judge scores re-read from the saved raw replies on {today[:10]} ({sum(changed.values())} changed)"
        record["notes"] = f"{record.get('notes', '')} ({note})".strip()
        (out / path.name).write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
        print(f"{path.name}: {dict(changed) or 'no change'}")
    print(f"total: {dict(total)}  ->  {out}")


if __name__ == "__main__":
    main()
