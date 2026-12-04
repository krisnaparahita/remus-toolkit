"""Structured run logging, comparisons, and threshold reporting."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from .config import ExperimentConfig, load_config
from .types import RAGResult


TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "sentence-transformers",
    "langchain",
    "rank-bm25",
    "faiss-cpu",
    "ragas",
    "deepeval",
    "dvc",
]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_experiment_matrix(
    base_config_path: str | Path,
    matrix_path: str | Path,
) -> list[ExperimentConfig]:
    """Expand named YAML overrides into fully validated experiment configs."""
    base = load_config(base_config_path).snapshot()
    fixed_model = base["model"]
    matrix = yaml.safe_load(Path(matrix_path).read_text(encoding="utf-8"))
    configs = []
    for run in matrix.get("runs", []):
        run_name = run["name"]
        override = run.get("override", {})
        merged = _deep_merge(base, override)
        merged["experiment"]["name"] = run_name
        if merged["model"] != fixed_model:
            raise ValueError(
                "The primary experiment matrix must keep one identical model config. "
                "Use a separate robustness matrix for model changes."
            )
        configs.append(ExperimentConfig.model_validate(merged))
    return configs


def _unique_path(directory: Path, run_id: str) -> Path:
    """Pick a non-colliding path for run_id under directory.

    Timestamps in run_id have only second precision, so two writes within the
    same wall-clock second (e.g. calling runner.reevaluate_answers twice in a row
    while tuning thresholds) would otherwise silently overwrite each other,
    breaking the "never overwrite a prior run's record" guarantee every
    caller relies on."""
    path = directory / f"{run_id}.json"
    if not path.exists():
        return path
    suffix = 2
    while (candidate := directory / f"{run_id}-{suffix}.json").exists():
        suffix += 1
    return candidate


def package_versions() -> dict[str, str | None]:
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def hash_file(path: str | Path) -> str:
    """sha256 of a file's bytes, used to detect if a benchmark CSV changed
    between when an answers checkpoint was written and when it's later
    resumed/re-evaluated -- a stale checkpoint must never be silently
    re-paired against a different dataset."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExperimentLogger:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)

    def write_run(
        self,
        config: ExperimentConfig,
        metrics: list[dict[str, Any]],
        notes: str = "",
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{timestamp}-{config.experiment.name}"
        record = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": config.snapshot(),
            "package_versions": package_versions(),
            "metrics": metrics,
            "notes": notes,
        }
        path = _unique_path(self.output_dir, run_id)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
        return path

    def load_runs(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.output_dir.glob("*.json"))]

    def write_answers(
        self,
        config: ExperimentConfig,
        language: str,
        results_by_item_id: dict[str, RAGResult],
        dataset_sha256: str,
        notes: str = "",
    ) -> Path:
        """Persist raw generation output for one (run, language) group, before
        any evaluation/judge scoring happens -- the checkpoint that makes a
        run resumable if evaluation fails partway, and re-scoreable later
        without regenerating (see `latest_answers_checkpoint` /
        `runner.reevaluate_answers`). Written to a separate `answers/` subdirectory
        under the same output_dir; `load_runs()`'s non-recursive glob never
        sees it, so this can never collide with a final run record.

        Deliberately keyed "results", not "metrics" -- if this file were ever
        accidentally handed to comparison_frame() (which reads run["metrics"]),
        it fails loudly with a KeyError instead of silently producing garbage.
        """
        answers_dir = self.output_dir / "answers"
        answers_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{timestamp}-{config.experiment.name}-{language}"
        record = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "language": language,
            "config": config.snapshot(),
            "dataset_sha256": dataset_sha256,
            "package_versions": package_versions(),
            "results": [
                {"item_id": item_id, **result.to_dict()}
                for item_id, result in results_by_item_id.items()
            ],
            "notes": notes,
        }
        path = _unique_path(answers_dir, run_id)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
        return path

    def load_answers(self) -> list[dict[str, Any]]:
        answers_dir = self.output_dir / "answers"
        if not answers_dir.exists():
            return []
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(answers_dir.glob("*.json"))]


def run_has_completed(output_dir: str | Path, run_name: str) -> bool:
    """Return True if a completed run record for run_name already exists in output_dir."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return False
    return any(
        run["config"]["experiment"]["name"] == run_name
        for run in ExperimentLogger(output_dir).load_runs()
    )


def latest_answers_checkpoint(output_dir: str | Path, run_name: str, language: str) -> dict[str, Any] | None:
    """Most recent answers checkpoint for (run_name, language), or None if
    generation for that language hasn't been checkpointed yet. The real
    resume primitive: runner.run_one_experiment calls this per language before
    generating, so a run interrupted partway (e.g. mid-evaluation, or between
    language groups) only has to regenerate what's actually missing."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    matches = [
        record
        for record in ExperimentLogger(output_dir).load_answers()
        if record["config"]["experiment"]["name"] == run_name and record["language"] == language
    ]
    return matches[-1] if matches else None


def _dataset_label(dataset_path: str) -> str:
    """Short benchmark label from an evaluation dataset path, e.g.
    'data/processed/medqa_usmle/evaluation/benchmark_sample300.csv' -> 'medqa_usmle'.
    Disambiguates runs from different benchmarks (MedQA vs. PubMed) that otherwise
    reuse identical architecture/retriever/task_type labels."""
    parts = Path(dataset_path).parts
    return parts[2] if len(parts) > 2 else dataset_path


def comparison_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for run in runs:
        config = run["config"]
        for metric_row in run["metrics"]:
            rows.append(
                {
                    "run_id": run["run_id"],
                    "model": config["model"]["name"],
                    "model_revision": config["model"].get("revision"),
                    "architecture": config["rag"]["architecture"],
                    "retriever": config["retriever"]["type"],
                    "retrieval_setting": config["corpus"]["retrieval_setting"],
                    "dataset": _dataset_label(config["evaluation"]["dataset_path"]),
                    **metric_row,
                }
            )
    return pd.DataFrame(rows)


def aggregate_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    dimensions = ["dataset", "architecture", "retriever", "retrieval_setting", "language", "task_type"]
    numeric = frame.select_dtypes(include="number").columns.tolist()
    return frame.groupby(dimensions, dropna=False)[numeric].mean().reset_index()


def plot_rag_comparison(frame: pd.DataFrame):
    """Plot the core RAG triad and retrieval-quality comparisons.

    Grouped by (dataset, architecture) rather than architecture alone: different
    benchmarks (e.g. MedQA vs. PubMed) reuse the same architecture names, so a
    plain architecture-only grouping would silently average their scores
    together. Retrieval metrics (recall/precision/MRR) require question-to-passage
    relevance labels (`ground_truth_docs`) that some benchmarks (MedQA) don't
    have -- those groups are NaN by design, not a bug, so they're annotated
    rather than left as an unexplained blank panel.

    Each (dataset, architecture) group gets one fixed color, reused across all
    three panels -- matplotlib otherwise cycles colors independently per axes,
    so a group skipped on one panel (e.g. MedQA has no retrieval data) shifts
    every later group's color out of sync with the others. Only the leftmost
    "Generation quality" panel carries a legend; because colors are shared,
    that legend identifies the same groups on the retrieval and MRR panels too.
    """
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    groups = frame.groupby(["dataset", "architecture"], dropna=False)
    group_keys = sorted(groups.groups.keys())
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {key: color_cycle[i % len(color_cycle)] for i, key in enumerate(group_keys)}

    no_retrieval_datasets = set()
    for (dataset, architecture), group in groups:
        label = f"{dataset} · {architecture}"
        color = colors[(dataset, architecture)]
        axes[0].scatter(group.get("answer_relevancy"), group.get("faithfulness"), label=label, color=color, alpha=0.7)
        if group.get("recall_at_k") is not None and group["recall_at_k"].notna().any():
            axes[1].scatter(group.get("recall_at_k"), group.get("precision_at_k"), color=color, alpha=0.7)
        else:
            no_retrieval_datasets.add(dataset)

    mrr_by_group = groups["mrr"].mean() if "mrr" in frame else pd.Series(dtype=float)
    mrr_by_group = mrr_by_group[mrr_by_group.notna()].sort_values(ascending=False)
    bar_labels = [f"{dataset} · {architecture}" for dataset, architecture in mrr_by_group.index]
    bar_colors = [colors[key] for key in mrr_by_group.index]
    axes[2].bar(bar_labels, mrr_by_group.values, color=bar_colors)

    if no_retrieval_datasets:
        note = (
            "No retrieval ground truth (ground_truth_docs) for: "
            + ", ".join(sorted(no_retrieval_datasets))
        )
        for ax in (axes[1], axes[2]):
            ax.text(
                0.5, 0.5, note, transform=ax.transAxes,
                ha="center", va="center", wrap=True, fontsize=9, color="gray",
            )

    axes[0].set(xlabel="Answer relevancy", ylabel="Faithfulness", title="Generation quality")
    axes[1].set(xlabel="Recall@k", ylabel="Precision@k", title="Retrieval quality")
    axes[2].set(ylabel="Mean reciprocal rank", title="MRR by dataset · architecture")
    axes[2].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    return figure


def threshold_regressions(frame: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """Per (dataset, architecture) mean and pass rate for each thresholded metric.

    Reports `pass_rate` -- the fraction of individual items whose per-item
    `threshold_pass` flag was True (already computed by `Evaluator._finalize`)
    -- rather than comparing the aggregate mean against the same threshold used
    for per-item exactness. For a metric like `answer_choice_accuracy` with an
    exact-match threshold of 1.0, an aggregate mean can essentially never reach
    1.0 across many items even for a strong architecture, so comparing
    `mean >= threshold` produced a structurally-always-False boolean with no
    discriminating signal; `pass_rate` reports the real number instead.
    Grouped by (dataset, architecture), not architecture alone, for the same
    reason as `plot_rag_comparison`: different benchmarks reuse architecture
    names and must not be averaged together.
    """
    dimensions = ["dataset", "architecture"]
    rows = []
    for metric, threshold in thresholds.items():
        if metric not in frame:
            continue
        working = frame[dimensions].copy()
        working["_value"] = frame[metric]
        working["_pass_flag"] = (
            frame["threshold_pass"]
            .apply(lambda flags, m=metric: flags.get(m) if isinstance(flags, dict) else None)
            .map(lambda v: float(v) if v is not None else float("nan"))
        )
        grouped = working.groupby(dimensions, dropna=False).agg(
            mean=("_value", "mean"), pass_rate=("_pass_flag", "mean")
        ).reset_index()
        grouped["metric"] = metric
        grouped["threshold"] = threshold
        rows.append(grouped[dimensions + ["metric", "mean", "threshold", "pass_rate"]])
    if not rows:
        return pd.DataFrame(columns=dimensions + ["metric", "mean", "threshold", "pass_rate"])
    return pd.concat(rows, ignore_index=True)
