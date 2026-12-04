#!/usr/bin/env python3
"""Write a manifest of one run folder: code version, hardware, packages, config and benchmark hashes, runs.

Standard library only, read-only with respect to the runs. It records the facts a write-up needs (which
commit, which GPU, which package versions, which benchmark file, when each run was written, how many tokens,
how often the Advanced-RAG subquery step parsed) from files rather than from memory.

    python scripts/write_run_manifest.py artifacts/runs
    python scripts/write_run_manifest.py artifacts/runs --out artifacts/runs/manifest.json

Run it on the host that made the runs (GPU and package facts are read from the machine it runs on), after
the runs are finished and before the repository state changes again.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    "torch", "transformers", "accelerate", "bitsandbytes", "sentence-transformers", "faiss-cpu",
    "rank-bm25", "pydantic", "numpy", "pandas", "ragas", "deepeval",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str]) -> str | None:
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state() -> dict:
    status = run(["git", "status", "--porcelain"]) or ""
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "uncommitted_files": len([line for line in status.splitlines() if line.strip()]),
        "note": "uncommitted_files > 0 means the working tree differed from the commit when this manifest was written",
    }


def gpu_state() -> dict:
    query = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    full = run(["nvidia-smi", "-L"])
    return {"nvidia_smi_query": query, "devices": full}


def package_versions() -> dict:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and value == value


def describe_runs(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(folder / "*.json"))):
        if Path(path).name == "manifest.json":
            continue
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "metrics" not in record or "config" not in record:
            continue
        config, items = record["config"], record["metrics"]
        parse = Counter(item.get("subquery_parse") for item in items if item.get("subquery_parse"))
        prompt_tokens = [item["tokens_prompt_total"] for item in items if _finite(item.get("tokens_prompt_total"))]
        completion_tokens = [item["tokens_completion_total"] for item in items if _finite(item.get("tokens_completion_total"))]
        latencies = [item["latency_seconds"] for item in items if _finite(item.get("latency_seconds"))]
        rows.append({
            "file": Path(path).name,
            "run_name": config["experiment"]["name"],
            "created_at": record.get("created_at"),
            "model": config["model"]["name"],
            "model_revision": config["model"].get("revision"),
            "quantization": config["model"].get("quantization"),
            "generation_batch_size": config["model"].get("generation_batch_size"),
            "judge": (config["evaluation"].get("judge_model") or {}).get("name"),
            "dataset_path": config["evaluation"]["dataset_path"],
            "items": len(items),
            "latency_seconds_sum_amortized": round(sum(latencies), 1) if latencies else None,
            "prompt_tokens_sum": int(sum(prompt_tokens)) if prompt_tokens else None,
            "completion_tokens_sum": int(sum(completion_tokens)) if completion_tokens else None,
            "subquery_parse": dict(parse) or None,
            "package_versions_at_run": record.get("package_versions"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a run folder, for example artifacts/runs")
    parser.add_argument("--out", type=Path, default=None, help="default: <folder>/manifest.json")
    args = parser.parse_args()
    folder = args.folder if args.folder.is_absolute() else ROOT / args.folder
    runs = describe_runs(folder)
    datasets = sorted({row["dataset_path"] for row in runs})
    manifest = {
        "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "folder": str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
        "git": git_state(),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0], "gpu": gpu_state()},
        "packages_on_this_host": package_versions(),
        "configs_sha256": {p.name: sha256(p) for p in sorted((ROOT / "configs").glob("*.yaml"))},
        "benchmarks_sha256": {d: (sha256(ROOT / d) if (ROOT / d).exists() else None) for d in datasets},
        "runs": runs,
    }
    out = args.out or folder / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}  ({len(runs)} runs, {manifest['git']['uncommitted_files']} uncommitted files)")


if __name__ == "__main__":
    main()
