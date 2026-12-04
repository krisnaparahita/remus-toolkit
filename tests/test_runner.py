"""End-to-end tests of the orchestration layer with the fake model (see conftest.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from remus.experiments import ExperimentLogger, run_has_completed
from remus.runner import (
    ModelCache,
    compare_completed_runs,
    matrix_configs,
    reevaluate_answers,
    run_experiment_matrix,
    run_named_experiment,
    summarize_run_status,
)


def _by_item(metrics):
    return {row["item_id"]: row for row in metrics}


def test_no_rag_and_bm25_runs(project):
    root, base, matrix = project["root"], project["base"], project["matrix"]
    cache = ModelCache()

    path, metrics = run_named_experiment("no_rag_baseline", base, matrix, root, cache=cache)
    assert path.parent == root / "artifacts" / "runs"
    rows = _by_item(metrics)
    assert len(rows) == 4
    # the fake model gets pair 1 right and pair 2 wrong without evidence
    assert rows["pubmed-enid-00001-en"]["answer_choice_accuracy"] == 1.0
    assert rows["pubmed-enid-00002-en"]["answer_choice_accuracy"] == 0.0
    assert rows["pubmed-enid-00002-en"]["contexts"] == []
    # gold documents exist but nothing was retrieved: retrieval metrics are 0.0, not NaN
    assert rows["pubmed-enid-00002-en"]["recall_at_k"] == 0.0 and rows["pubmed-enid-00002-en"]["hit_at_k"] == 0.0
    assert rows["pubmed-enid-00002-en"]["mrr"] == 0.0 and math.isnan(rows["pubmed-enid-00002-en"]["citation_validity"])
    assert rows["pubmed-enid-00002-en"]["threshold_pass"] == {"answer_choice_accuracy": False}
    assert rows["pubmed-enid-00001-en"]["tokens"]["total"]["prompt_tokens"] > 0

    path, metrics = run_named_experiment("bm25_bilingual", base, matrix, root, cache=cache)
    rows = _by_item(metrics)
    for item_id, row in rows.items():
        assert row["answer_choice_accuracy"] == 1.0, item_id
        assert row["hit_at_k"] == 1.0 and row["recall_at_k"] == 1.0 and row["mrr"] == 1.0, item_id
        assert 0.0 <= row["ndcg_at_k"] <= 1.0
        assert row["citation_validity"] == 1.0                      # the fake cites the first retrieved chunk id
        assert row["architecture"] == "bm25_rag"
        assert row["retrieval_query"] == row["query"]               # bilingual: no translation
    # the bilingual index returns the chunk in the question's own language first
    assert rows["pubmed-enid-00001-id"]["contexts"][0]["language"] == "id"
    assert rows["pubmed-enid-00001-en"]["contexts"][0]["language"] == "en"

    # one generator, reused across both runs
    assert len(project["built"]) == 1
    # an answers checkpoint per language and a final report per run
    answers = sorted(p.name for p in (root / "artifacts/runs/answers").glob("*.json"))
    assert [name.split("-", 1)[1] for name in answers] == sorted([
        "no_rag_baseline-en.json", "no_rag_baseline-id.json", "bm25_bilingual-en.json", "bm25_bilingual-id.json"])
    assert run_has_completed(root / "artifacts/runs", "bm25_bilingual")
    assert not run_has_completed(root / "artifacts/runs", "advanced_bilingual")


def test_english_only_translates_indonesian_queries_unless_disabled(project):
    root, base, matrix = project["root"], project["base"], project["matrix"]
    cache = ModelCache()
    _, metrics = run_named_experiment("bm25_english_only", base, matrix, root, cache=cache)
    rows = _by_item(metrics)
    model = project["built"][0]
    translation_calls = [c for c in model.calls if c["prompt"].startswith("Translate the following clinical search query")]
    assert len(translation_calls) == 2                               # the two Indonesian questions, batched once
    assert "translation" in rows["pubmed-enid-00001-id"]["tokens"]
    assert "translation" not in rows["pubmed-enid-00001-en"]["tokens"]
    assert all(c["language"] == "en" for row in rows.values() for c in row["contexts"])

    _, metrics = run_named_experiment("bm25_english_only_no_query_translation", base, matrix, root, cache=cache)
    rows = _by_item(metrics)
    assert len([c for c in model.calls if c["prompt"].startswith("Translate")]) == 2   # no new translations
    assert rows["pubmed-enid-00001-id"]["retrieval_query"] == rows["pubmed-enid-00001-id"]["query"]


def test_advanced_and_reranked_pipelines(project):
    root, base, matrix = project["root"], project["base"], project["matrix"]
    cache = ModelCache()
    _, metrics = run_named_experiment("advanced_bilingual", base, matrix, root, cache=cache)
    rows = _by_item(metrics)
    row = rows["pubmed-enid-00002-en"]
    assert row["subquery_parse"] == "strict"
    assert row["subqueries"] == ["odontogenic infection hospital stay", "metformin starting dose"]
    assert row["retrieval_queries"][-1] == row["query"]             # include_original_query
    assert row["tokens"]["subquery"]["completion_tokens"] > 0
    assert row["answer_choice_accuracy"] == 1.0
    planning_calls = [c for c in project["built"][0].calls if "Write 2 independent search queries" in c["prompt"]]
    assert planning_calls and all(c["system_prompt"] == "You are a helpful assistant." for c in planning_calls)

    _, metrics = run_named_experiment("reranked_bilingual", base, matrix, root, cache=cache)
    rows = _by_item(metrics)
    report = json.loads(sorted((root / "artifacts/runs").glob("*reranked_bilingual*.json"))[-1].read_text(encoding="utf-8"))
    assert report["config"]["retriever"]["reranker"]["enabled"] is True
    for row in rows.values():
        assert len(row["retrieved_chunk_ids"]) == 2                   # top_k after reranking candidate_k=4
    assert all(row["answer_choice_accuracy"] == 1.0 for row in rows.values())


def test_resume_reuses_checkpoints_and_skips_completed_runs(project, capsys):
    root, base, matrix = project["root"], project["base"], project["matrix"]
    run_named_experiment("bm25_bilingual", base, matrix, root, cache=ModelCache())
    assert len(project["built"]) == 1

    # a completed run is skipped unless forced
    assert run_named_experiment("bm25_bilingual", base, matrix, root, cache=ModelCache()) == (None, None)
    assert len(project["built"]) == 1

    # delete the final report (as if evaluation had crashed): resume reuses the answers, builds no model
    for report in (root / "artifacts/runs").glob("*.json"):
        report.unlink()
    run_named_experiment("bm25_bilingual", base, matrix, root, cache=ModelCache())
    assert len(project["built"]) == 1
    assert "Reusing 2 previously generated answers (en)" in capsys.readouterr().out

    # resume=False regenerates
    run_named_experiment("bm25_bilingual", base, matrix, root, force=True, resume=False, cache=ModelCache())
    assert len(project["built"]) == 2

    # a changed benchmark is refused rather than silently re-paired
    dataset = root / "data/benchmarks/pubmed_enid/items.csv"
    dataset.write_text(dataset.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different benchmark"):
        run_named_experiment("bm25_bilingual", base, matrix, root, force=True, cache=ModelCache())


def test_rescore_with_judge_from_saved_answers(project):
    root, base, judge, matrix = project["root"], project["base"], project["judge"], project["matrix"]
    run_named_experiment("no_rag_baseline", base, matrix, root, cache=ModelCache())
    run_named_experiment("bm25_bilingual", base, matrix, root, cache=ModelCache())
    reports_before = sorted((root / "artifacts/runs").glob("*.json"))

    cache = ModelCache()
    path, metrics = reevaluate_answers("bm25_bilingual", judge, matrix, root, answers_dir="artifacts/runs", output_dir="artifacts/runs/judge", cache=cache)
    assert path.parent == root / "artifacts/runs/judge"
    rows = _by_item(metrics)
    for row in rows.values():
        assert row["faithfulness"] == pytest.approx(0.8)
        assert row["hallucination_rate"] == pytest.approx(0.2)
        assert row["source_support"] == pytest.approx(0.8)
        assert row["reason_relevancy"] == pytest.approx(0.8)
        assert row["citation_correctness"] == pytest.approx(0.8)
        assert row["faithfulness_judge_raw"] == "Score: 0.8"
        assert row["source_support_judge_tokens"] > 0
    # only the judge was built (no generator), and the saved answers were not regenerated
    assert [m.config.name for m in project["built"]] == ["fake-generator", "fake-generator", "fake-judge"]
    assert sorted((root / "artifacts/runs").glob("*.json")) == reports_before
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["config"]["model"]["name"] == "fake-generator"            # generation settings, not the judge config's
    assert report["config"]["evaluation"]["judge_model"]["name"] == "fake-judge"
    assert "no regeneration" in report["notes"]

    # No-RAG: evidence-grounded rubrics are deterministic without a judge call; source_support is still judged
    judge_model = project["built"][-1]
    calls_before = len(judge_model.calls)
    _, metrics = reevaluate_answers("no_rag_baseline", judge, matrix, root, answers_dir="artifacts/runs", output_dir="artifacts/runs/judge", cache=cache)
    rows = _by_item(metrics)
    for row in rows.values():
        assert row["faithfulness"] == 0.0 and row["hallucination_rate"] == 1.0
        assert math.isnan(row["citation_correctness"])
        assert row["source_support"] == pytest.approx(0.8)
        assert row["faithfulness_judge_raw"] is None
    # 4 items x (source_support + reason_relevancy) = 8 judge calls, none for faithfulness/citation_correctness
    assert len(judge_model.calls) - calls_before == 8

    # a second judging session skips what is already scored unless forced
    assert reevaluate_answers("no_rag_baseline", judge, matrix, root, answers_dir="artifacts/runs", output_dir="artifacts/runs/judge", cache=cache) == (None, None)
    with pytest.raises(FileNotFoundError, match="No answers checkpoint"):
        reevaluate_answers("advanced_bilingual", judge, matrix, root, answers_dir="artifacts/runs", output_dir="artifacts/runs/judge", cache=cache)


def test_matrix_status_and_comparison(project):
    root, base, matrix = project["root"], project["base"], project["matrix"]
    status = summarize_run_status(base, matrix, root)
    assert list(status["name"]) == [run for run in matrix_configs(base, matrix)]
    assert not status["completed"].any()

    paths = run_experiment_matrix(base, matrix, root, cache=ModelCache())
    assert len(paths) == 6
    assert run_experiment_matrix(base, matrix, root, cache=ModelCache()) == []          # everything completed
    status = summarize_run_status(base, matrix, root)
    assert status["completed"].all() and set(status["answers_checkpointed"]) == {"en, id"}

    frame, summary, regressions, figure = compare_completed_runs([root / "artifacts/runs"], thresholds={"answer_choice_accuracy": 1.0})
    assert len(frame) == 24 and set(frame["dataset"]) == {"pubmed_enid"}
    assert set(frame["architecture"]) == {"no_rag", "bm25_rag", "advanced_rag", "reranked_rag"}
    accuracy = frame.groupby("architecture")["answer_choice_accuracy"].mean()
    assert accuracy["no_rag"] == 0.5 and accuracy["bm25_rag"] == 1.0
    pass_rate = regressions.set_index("architecture")["pass_rate"]
    assert pass_rate["no_rag"] == 0.5 and pass_rate["advanced_rag"] == 1.0
    assert figure is not None
    assert len(ExperimentLogger(root / "artifacts/runs").load_runs()) == 6
