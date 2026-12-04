"""Run, resume, re-score and compare experiments from YAML configs.

This module is the orchestration layer over the library. Every
function takes an explicit ``project_root``: relative paths in a config (``corpus.paths``,
``evaluation.dataset_path``, ``experiment.output_dir``) are resolved against it, so a run behaves the
same from any working directory.

Lifecycle of one run (``run_one_experiment``):

1. load the benchmark CSV and hash it;
2. for every language in the benchmark, either reuse the latest saved answers checkpoint
   (``<output_dir>/answers/``) or build corpus -> model -> retriever -> pipeline and generate;
3. write an answers checkpoint per language immediately after generation, before any scoring;
4. score native metrics, then judge metrics if a judge is configured, and write one final report
   (``<output_dir>/<timestamp>-<run name>.json``).

Judging can be a separate pass: ``reevaluate_answers`` re-scores saved answers with a different base
config (for example one with a judge model) without generating anything.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from .config import ExperimentConfig, ModelConfig, load_config
from .corpus import Corpus
from .evaluation import (
    JUDGE_RUBRICS,
    ClinicalMetrics,
    Evaluator,
    build_llm_judge_metric,
    build_source_support_metric,
    load_evaluation_dataset,
    load_source_texts,
)
from .experiments import (
    ExperimentLogger,
    aggregate_comparison,
    comparison_frame,
    hash_file,
    latest_answers_checkpoint,
    load_experiment_matrix,
    plot_rag_comparison,
    run_has_completed,
    threshold_regressions,
)
from .frameworks import build_framework_metric, parse_framework_metric
from .models import BaseLLM, build_model
from .pipelines import LLMQueryTranslator, build_pipeline, identity_query
from .retrievers import CrossEncoderReranker, build_retriever
from .types import RAGResult

JUDGE_SYSTEM_PROMPT = "Return calibrated evaluation scores only."


class ModelCache:
    """Session-level cache of loaded models, keyed on the full model config.

    ``build_model`` deliberately builds a fresh instance on every call; reusing one loaded model across
    every run of a matrix is a property of a session, so it lives here. The same cache serves the
    judge model, whose config differs from the generator's and therefore gets its own entry.
    """

    def __init__(self) -> None:
        self._models: dict[str, BaseLLM] = {}

    def get_or_build(self, model_config: ModelConfig) -> BaseLLM:
        key = model_config.model_dump_json()
        if key in self._models:
            print(f"Using cached model '{model_config.name}' (already loaded this session).")
            return self._models[key]
        print(f"Loading model '{model_config.name}' ({model_config.type}, quantization={model_config.quantization})...")
        started_at = time.perf_counter()
        model = build_model(model_config)
        print(f"  Model loaded in {time.perf_counter() - started_at:.1f}s.")
        self._models[key] = model
        return model

    def clear(self) -> None:
        self._models.clear()
        print("Model cache cleared.")


_DEFAULT_CACHE = ModelCache()


def resolve_path(project_root: Path, path: str | Path) -> Path:
    """Absolute paths are kept; relative ones are taken from the project root."""
    path = Path(path)
    return path if path.is_absolute() else Path(project_root) / path


def resolve_config_paths(config: ExperimentConfig, project_root: Path) -> ExperimentConfig:
    """A copy of the config whose corpus paths are absolute, so ``Corpus`` finds them from any cwd.
    The snapshot written into run records is taken from the original config, not this copy."""
    paths = {
        language: [resolve_path(project_root, path) for path in entries]
        for language, entries in config.corpus.paths.items()
    }
    return config.model_copy(update={"corpus": config.corpus.model_copy(update={"paths": paths})})


def source_texts_dir(config: ExperimentConfig, project_root: Path) -> Path:
    """Folder that holds ``{en,id}/pubmed_enid.csv`` for the ``source_support`` metric: the parent of
    the first English corpus path (``data/corpus/en`` -> ``data/corpus``)."""
    english_paths = config.corpus.paths.get("en") or []
    if not english_paths:
        raise ValueError("source_support needs corpus.paths.en to locate the source texts")
    return resolve_path(project_root, english_paths[0]).parent


def prepare_corpus(run_config: ExperimentConfig, project_root: Path) -> tuple[Corpus, list]:
    print("Loading corpus...")
    started_at = time.perf_counter()
    corpus = Corpus(resolve_config_paths(run_config, project_root).corpus)
    documents = corpus.load_raw()
    chunks = corpus.chunk(documents)
    if not chunks and run_config.rag.architecture != "no_rag":
        raise FileNotFoundError(
            f"No corpus chunks found for retrieval_setting={run_config.corpus.retrieval_setting}. "
            f"Place approved sources under the configured corpus.paths (resolved from {project_root})."
        )
    print(f"Loaded {len(documents)} documents and created {len(chunks)} chunks in {time.perf_counter() - started_at:.1f}s.")
    return corpus, chunks


def prepare_model_and_retriever(run_config: ExperimentConfig, chunks: list, cache: ModelCache):
    model = cache.get_or_build(run_config.model)
    print(f"Building {run_config.retriever.type} retriever over {len(chunks)} chunks...")
    started_at = time.perf_counter()
    retriever = build_retriever(
        run_config.retriever.type,
        chunks,
        embedding_model=run_config.retriever.embedding_model,
        embedding_revision=run_config.retriever.embedding_revision,
        fusion_alpha=run_config.retriever.fusion_alpha,
    )
    print(f"  Retriever built in {time.perf_counter() - started_at:.1f}s.")
    return model, retriever


def assemble_pipeline(run_config: ExperimentConfig, model: BaseLLM, retriever, input_language: str):
    """Pipeline for one language group. Query translation is wired in only for Indonesian questions
    against an English-only corpus, and only when ``corpus.translate_queries`` is on (switching it
    off is the explicit no-translation ablation)."""
    query_transform = identity_query
    if (
        run_config.corpus.retrieval_setting == "english_only"
        and input_language == "id"
        and run_config.corpus.translate_queries
    ):
        query_transform = LLMQueryTranslator(model, target_language=run_config.corpus.translated_query_language)

    pipeline_kwargs: dict[str, Any] = {"query_transform": query_transform}
    if run_config.rag.architecture == "reranked_rag":
        reranker_config = run_config.retriever.reranker
        if not reranker_config.enabled:
            raise ValueError("reranked_rag requires retriever.reranker.enabled=true")
        pipeline_kwargs.update({
            "reranker": CrossEncoderReranker(reranker_config.model),
            "candidate_k": run_config.retriever.candidate_k,
        })
    return build_pipeline(model, retriever, run_config.rag, run_config.retriever.top_k, **pipeline_kwargs)


def judge_model_config(run_config: ExperimentConfig) -> Optional[ModelConfig]:
    """The ``ModelConfig`` that builds the judge from ``evaluation.judge_model``, or None when no judge is
    configured or an API judge's key variable is not set."""
    judge_settings = run_config.evaluation.judge_model
    if judge_settings is None:
        print("No judge model configured; judge metrics will remain unscored.")
        return None
    key_name = judge_settings.api_key_env
    if judge_settings.type not in ("hf_local", "hf_multimodal") and (not key_name or not os.getenv(key_name)):
        print(f"Judge key {key_name!r} is unavailable; native metrics will still run.")
        return None
    return ModelConfig(
        type=judge_settings.type,
        name=judge_settings.name,
        api_key_env=key_name,
        revision=judge_settings.revision,
        parameter_count_billions=judge_settings.parameter_count_billions,
        quantization=judge_settings.quantization,
        base_url=judge_settings.base_url,
        device=judge_settings.device,
        generation_batch_size=judge_settings.generation_batch_size,
        chat_template_kwargs=judge_settings.chat_template_kwargs,
        temperature=0.0,
        max_tokens=judge_settings.max_tokens,
        system_prompt=JUDGE_SYSTEM_PROMPT,
    )


def attach_available_judge_metrics(
    evaluator: Evaluator, run_config: ExperimentConfig, project_root: Path, cache: ModelCache
) -> Optional[BaseLLM]:
    """Register every configured judge-scored metric on the evaluator and return the judge model.

    Three kinds of judge metrics exist, all opt-in through ``evaluation.metrics``:
    the rubric metrics in ``JUDGE_RUBRICS``; ``source_support`` (judged against the question's source
    text, so it exists for No-RAG too); and ``ragas:<name>`` / ``deepeval:<name>`` framework metrics,
    which run only when their framework is also listed in ``evaluation.frameworks``.
    """
    judge_config = judge_model_config(run_config)
    if judge_config is None:
        return None
    judge = cache.get_or_build(judge_config)
    evaluation = run_config.evaluation

    registered_clinical = ClinicalMetrics.register_judge_metrics(evaluator, judge, evaluation.metrics)
    for metric_name in JUDGE_RUBRICS:
        if metric_name in evaluation.metrics and metric_name not in registered_clinical:
            evaluator.register_batch_metric(metric_name, build_llm_judge_metric(judge, metric_name))

    if "source_support" in evaluation.metrics:
        evaluator.register_batch_metric(
            "source_support",
            build_source_support_metric(judge, load_source_texts(source_texts_dir(run_config, project_root))),
        )

    for metric_name in evaluation.metrics:
        parsed = parse_framework_metric(metric_name)
        if parsed is None:
            continue
        if parsed[0] not in evaluation.frameworks:
            print(f"{metric_name!r} skipped: {parsed[0]!r} is not listed in evaluation.frameworks.")
            continue
        evaluator.register_batch_metric(metric_name, build_framework_metric(
            judge, metric_name,
            sample_pairs=evaluation.framework_sample_pairs,
            sample_seed=evaluation.framework_sample_seed,
            max_new_tokens=run_config.evaluation.judge_model.framework_max_tokens,
            embedding_model=run_config.retriever.embedding_model,
            embedding_revision=run_config.retriever.embedding_revision,
        ))
    return judge


def _results_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, RAGResult]:
    return {
        item["item_id"]: RAGResult.from_dict({key: value for key, value in item.items() if key != "item_id"})
        for item in checkpoint["results"]
    }


def _check_checkpoint_dataset(checkpoint: dict[str, Any], dataset_hash: str, run_name: str, language: str, dataset_path: Path) -> None:
    if checkpoint["dataset_sha256"] != dataset_hash:
        raise ValueError(
            f"Answers checkpoint for {run_name!r} ({language}) was generated against a different benchmark "
            f"CSV than the one at {dataset_path} now (checkpoint created {checkpoint['created_at']}). "
            "Refusing to re-pair item ids against a changed benchmark: regenerate with resume=False, or "
            "investigate the dataset change first."
        )


def _record_saved_generation_settings(run_config: ExperimentConfig, saved: dict[str, Any]) -> ExperimentConfig:
    """The report must describe how the answers were made. When they come from a checkpoint, the model
    and RAG blocks saved with them replace those of the base config (which may be a judge config that
    only names a placeholder model)."""
    changed = [
        key for key in ("system_prompt", "answer_prompt", "subquery_style")
        if (saved["model"].get(key) if key == "system_prompt" else saved["rag"].get(key))
        != (run_config.model.system_prompt if key == "system_prompt" else getattr(run_config.rag, key))
    ]
    if saved["model"]["name"] != run_config.model.name or changed:
        print(f"  Note: the report records the model/RAG settings saved with the answers ({saved['model']['name']}), not those of this base config.")
    return run_config.model_copy(update={
        "model": type(run_config.model).model_validate(saved["model"]),
        "rag": type(run_config.rag).model_validate(saved["rag"]),
    })


def run_one_experiment(
    run_config: ExperimentConfig,
    project_root: str | Path = ".",
    resume: bool = True,
    cache: Optional[ModelCache] = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Generate and evaluate one run, checkpointing raw answers per language before evaluation.

    Resumable: a language whose answers were already checkpointed (for example after a judge crash in
    an earlier attempt) is reused rather than regenerated, and no corpus, model or retriever is built
    at all when every language is checkpointed. ``resume=False`` forces full regeneration.
    """
    project_root = Path(project_root)
    cache = cache or _DEFAULT_CACHE
    output_dir = resolve_path(project_root, run_config.experiment.output_dir)
    logger = ExperimentLogger(output_dir)
    dataset_path = resolve_path(project_root, run_config.evaluation.dataset_path)
    dataset_hash = hash_file(dataset_path)
    examples = load_evaluation_dataset(dataset_path)

    # One answer_batch() call per language group: local models batch a whole group through the GPU.
    indices_by_language: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        indices_by_language.setdefault(example.language, []).append(index)
    results: list[Optional[RAGResult]] = [None] * len(examples)

    corpus = chunks = model = retriever = None
    reused_configs: list[dict[str, Any]] = []
    generated_any = False

    for language, indices in indices_by_language.items():
        checkpoint = latest_answers_checkpoint(output_dir, run_config.experiment.name, language) if resume else None
        if checkpoint is not None:
            _check_checkpoint_dataset(checkpoint, dataset_hash, run_config.experiment.name, language, dataset_path)
            print(f"Reusing {len(checkpoint['results'])} previously generated answers ({language}) from checkpoint {checkpoint['run_id']}.")
            reused_configs.append(checkpoint["config"])
            saved_by_item_id = _results_from_checkpoint(checkpoint)
            for index in indices:
                results[index] = saved_by_item_id[examples[index].item_id]
            continue

        generated_any = True
        if chunks is None:
            corpus, chunks = prepare_corpus(run_config, project_root)
        if model is None:
            model, retriever = prepare_model_and_retriever(run_config, chunks, cache)
        pipeline = assemble_pipeline(run_config, model, retriever, language)

        queries = [examples[index].query for index in indices]
        print(f"Generating answers ({language}): {len(queries)} questions...")
        batch_results = pipeline.answer_batch(queries)
        for index, result in zip(indices, batch_results):
            results[index] = result
        # Checkpoint before evaluation touches anything, so a later crash cannot lose this work.
        results_by_item_id = {examples[index].item_id: results[index] for index in indices}
        logger.write_answers(run_config, language, results_by_item_id, dataset_hash, notes=run_config.experiment.notes)

    if reused_configs:
        saved = reused_configs[0]
        if generated_any:
            keys = [("model", "name"), ("model", "revision"), ("model", "system_prompt"), ("rag", "architecture"),
                    ("rag", "answer_prompt"), ("rag", "include_citations"), ("rag", "subquery_style")]
            current = run_config.snapshot()
            differing = [f"{a}.{b}" for a, b in keys if saved.get(a, {}).get(b) != current[a].get(b)]
            if differing:
                raise ValueError(
                    f"{run_config.experiment.name!r}: reused answers were generated with different settings "
                    f"({', '.join(differing)}); pass resume=False to regenerate."
                )
        else:
            run_config = _record_saved_generation_settings(run_config, saved)

    evaluator = Evaluator(run_config.evaluation.metrics, run_config.evaluation.thresholds, top_k=run_config.retriever.top_k)
    # The judge is attached only now, after generation, so it does not hold GPU memory during generation.
    attach_available_judge_metrics(evaluator, run_config, project_root, cache)
    pairs = list(zip(examples, results))
    metrics = evaluator.evaluate(pairs)
    run_path = logger.write_run(run_config, metrics, notes=run_config.experiment.notes)
    if run_config.evaluation.fail_on_threshold:
        failures = [row["item_id"] for row in metrics if row["passed_all_thresholds"] is False]
        if failures:
            raise RuntimeError(f"Metric thresholds failed for: {failures}")
    return run_path, metrics


def matrix_configs(base_config_path: str | Path, matrix_path: str | Path) -> dict[str, ExperimentConfig]:
    return {config.experiment.name: config for config in load_experiment_matrix(base_config_path, matrix_path)}


def _select_run(configs_by_name: dict[str, ExperimentConfig], run_name: str) -> ExperimentConfig:
    if run_name not in configs_by_name:
        raise KeyError(f"Unknown run {run_name!r}; available runs: {sorted(configs_by_name)}")
    return configs_by_name[run_name]


def run_named_experiment(
    run_name: str,
    base_config_path: str | Path,
    matrix_path: str | Path,
    project_root: str | Path = ".",
    force: bool = False,
    resume: bool = True,
    cache: Optional[ModelCache] = None,
) -> tuple[Optional[Path], Optional[list[dict[str, Any]]]]:
    """Run one named matrix entry. ``force`` re-runs a run that already has a completed final report;
    ``resume`` lets generation reuse answers checkpoints. The two flags are independent."""
    project_root = Path(project_root)
    run_config = _select_run(matrix_configs(base_config_path, matrix_path), run_name)
    output_dir = resolve_path(project_root, run_config.experiment.output_dir)
    if not force and run_has_completed(output_dir, run_name):
        print(f"Skipping {run_name!r}: a completed run already exists in {output_dir}. Pass force=True to re-run.")
        return None, None
    print(f"\n=== {run_name} ===")
    return run_one_experiment(run_config, project_root, resume=resume, cache=cache)


def run_experiment_matrix(
    base_config_path: str | Path,
    matrix_path: str | Path,
    project_root: str | Path = ".",
    force: bool = False,
    resume: bool = True,
    cache: Optional[ModelCache] = None,
) -> list[Path]:
    """Run every matrix entry that has no completed report yet."""
    run_paths = []
    for run_config in load_experiment_matrix(base_config_path, matrix_path):
        run_path, _ = run_named_experiment(
            run_config.experiment.name, base_config_path, matrix_path, project_root, force=force, resume=resume, cache=cache
        )
        if run_path is not None:
            run_paths.append(run_path)
    return run_paths


def _latest_checkpoint_in(answers_dir: Path, run_name: str, language: str) -> Optional[dict[str, Any]]:
    """Newest answers checkpoint for (run, language) in ``answers_dir`` or its ``answers/`` sub-folder,
    matched on the run name recorded inside the file, not on the filename."""
    candidates: list[Path] = []
    for folder in (answers_dir, answers_dir / "answers"):
        if folder.is_dir():
            candidates += sorted(folder.glob("*.json"))
    matches = []
    for path in sorted(set(candidates), key=lambda p: p.name):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(record, dict)
            and "results" in record
            and record.get("language") == language
            and record.get("config", {}).get("experiment", {}).get("name") == run_name
        ):
            matches.append(record)
    return matches[-1] if matches else None


def reevaluate_answers(
    run_name: str,
    base_config_path: str | Path,
    matrix_path: str | Path,
    project_root: str | Path = ".",
    languages: Optional[Iterable[str]] = None,
    answers_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    force: bool = False,
    cache: Optional[ModelCache] = None,
) -> tuple[Optional[Path], Optional[list[dict[str, Any]]]]:
    """Re-score a run's saved answers against the current evaluation config, with no regeneration.

    This is the judging pass: point ``base_config_path`` at a config whose ``evaluation`` block names a
    judge and the metrics to score. ``answers_dir`` is where the saved answers live (default: the
    config's ``<output_dir>/answers``); ``output_dir`` is where the new report goes (default: the
    config's ``output_dir``). When ``output_dir`` is given explicitly, a run that already has a report
    there is skipped unless ``force`` is set, so a judging session over many runs can be resumed.

    The report records the model and RAG settings saved with the answers, so one judge config can
    score the answers of every generator without per-model edits. Raises if a needed language has no
    checkpoint or the benchmark CSV changed since the answers were written.
    """
    project_root = Path(project_root)
    cache = cache or _DEFAULT_CACHE
    run_config = _select_run(matrix_configs(base_config_path, matrix_path), run_name)
    default_output = resolve_path(project_root, run_config.experiment.output_dir)
    report_dir = resolve_path(project_root, output_dir) if output_dir is not None else default_output
    if output_dir is not None and not force and run_has_completed(report_dir, run_name):
        print(f"Skipping {run_name!r}: already re-scored in {report_dir} (pass force=True to redo).")
        return None, None
    answers_root = resolve_path(project_root, answers_dir) if answers_dir is not None else default_output
    logger = ExperimentLogger(report_dir)
    dataset_path = resolve_path(project_root, run_config.evaluation.dataset_path)
    dataset_hash = hash_file(dataset_path)
    examples = load_evaluation_dataset(dataset_path)
    languages_needed = set(languages) if languages else {example.language for example in examples}

    results_by_item_id: dict[str, RAGResult] = {}
    checkpoint = None
    for language in sorted(languages_needed):
        checkpoint = _latest_checkpoint_in(answers_root, run_name, language)
        if checkpoint is None:
            raise FileNotFoundError(
                f"No answers checkpoint for {run_name!r} ({language}) under {answers_root} (or its answers/ "
                "sub-folder). Generate the run first; re-scoring never generates."
            )
        _check_checkpoint_dataset(checkpoint, dataset_hash, run_name, language, dataset_path)
        results_by_item_id.update(_results_from_checkpoint(checkpoint))

    run_config = _record_saved_generation_settings(run_config, checkpoint["config"])
    pairs = [(example, results_by_item_id[example.item_id]) for example in examples if example.language in languages_needed]
    print(f"Re-evaluating {len(pairs)} saved answers for {run_name!r} ({sorted(languages_needed)}); no regeneration.")
    evaluator = Evaluator(run_config.evaluation.metrics, run_config.evaluation.thresholds, top_k=run_config.retriever.top_k)
    attach_available_judge_metrics(evaluator, run_config, project_root, cache)
    metrics = evaluator.evaluate(pairs)
    run_path = logger.write_run(
        run_config, metrics,
        notes=f"{run_config.experiment.notes} (re-evaluated from saved answers in {answers_root.name}; no regeneration)",
    )
    return run_path, metrics


def summarize_run_status(base_config_path: str | Path, matrix_path: str | Path, project_root: str | Path = ".") -> pd.DataFrame:
    """One row per matrix run: completed report present, and which languages have an answers checkpoint."""
    project_root = Path(project_root)
    rows = []
    for run_config in load_experiment_matrix(base_config_path, matrix_path):
        output_dir = resolve_path(project_root, run_config.experiment.output_dir)
        dataset_path = resolve_path(project_root, run_config.evaluation.dataset_path)
        languages = sorted({example.language for example in load_evaluation_dataset(dataset_path)})
        checkpointed = [
            language for language in languages
            if latest_answers_checkpoint(output_dir, run_config.experiment.name, language) is not None
        ]
        rows.append({
            "name": run_config.experiment.name,
            "architecture": run_config.rag.architecture,
            "retriever": run_config.retriever.type,
            "retrieval_setting": run_config.corpus.retrieval_setting,
            "translate_queries": run_config.corpus.translate_queries,
            "completed": run_has_completed(output_dir, run_config.experiment.name),
            "answers_checkpointed": ", ".join(checkpointed) if checkpointed else "-",
        })
    return pd.DataFrame(rows)


def compare_completed_runs(run_dirs: Iterable[str | Path], thresholds: Optional[dict[str, float]] = None, plot: bool = True):
    """Load every completed report in ``run_dirs`` and build the comparison frame, the aggregate table,
    the threshold pass-rate table and (optionally) the comparison figure."""
    runs = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        if not run_dir.exists():
            print(f"Skipping {run_dir}: directory not found.")
            continue
        loaded = ExperimentLogger(run_dir).load_runs()
        print(f"Loaded {len(loaded)} completed run(s) from {run_dir}.")
        runs.extend(loaded)
    frame = comparison_frame(runs)
    summary = aggregate_comparison(frame) if len(frame) else frame
    regressions = threshold_regressions(frame, thresholds or {}) if len(frame) else frame
    figure = plot_rag_comparison(frame) if plot and len(frame) else None
    return frame, summary, regressions, figure


def preflight(base_config_path: str | Path, matrix_path: Optional[str | Path], project_root: str | Path = ".") -> ExperimentConfig:
    """Print what a session is about to run: model, judge, RAG settings, dataset hash, metrics, runs."""
    project_root = Path(project_root)
    config = load_config(base_config_path)
    names = sorted(c.experiment.name for c in load_experiment_matrix(base_config_path, matrix_path)) if matrix_path else [config.experiment.name]
    judge = config.evaluation.judge_model
    dataset_path = resolve_path(project_root, config.evaluation.dataset_path)
    print("base config :", Path(base_config_path).name, "| matrix:", Path(matrix_path).name if matrix_path else "-")
    print("model       :", config.model.type, config.model.name, (config.model.revision or "")[:8] or None, config.model.quantization)
    print("judge       :", None if judge is None else (judge.type, judge.name, judge.quantization, judge.chat_template_kwargs))
    print("rag         : subquery_style", config.rag.subquery_style, "| include_original_query", config.rag.include_original_query)
    print("dataset     :", dataset_path, hash_file(dataset_path)[:16] if dataset_path.exists() else "MISSING")
    print("frameworks  :", config.evaluation.frameworks, "| metrics:", config.evaluation.metrics)
    print("output      :", resolve_path(project_root, config.experiment.output_dir), "| runs:", names)
    return config
