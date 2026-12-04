"""Shared fixtures: a tiny bilingual corpus, a four-item benchmark, a deterministic fake model.

No GPU, no network and no model download: the fake model answers from the question text, so every test
exercises the real pipeline, checkpoint, evaluation and report code with known expected values.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
import yaml

from remus.config import ModelConfig
from remus.models import BaseLLM

# Three "abstracts" per language; the benchmark's gold documents are doc 1 and doc 2.
CORPUS = {
    "en": {
        "pubmed-enid-00001": "Ludwig's angina and necrotizing fasciitis predicted prolonged hospital stay in odontogenic infections. Airway compromise requires urgent surgical drainage.",
        "pubmed-enid-00002": "Metformin remains first-line therapy for type 2 diabetes. The usual starting dose is 500 mg once or twice daily with meals, titrated to 2000 mg per day.",
        "pubmed-enid-00003": "Vitamin D supplementation did not reduce fracture risk in community-dwelling adults in this randomized trial.",
    },
    "id": {
        "pubmed-enid-00001": "Angina Ludwig dan fasiitis nekrotikans memprediksi lama rawat inap yang berkepanjangan pada infeksi odontogenik. Gangguan jalan napas memerlukan drainase bedah segera.",
        "pubmed-enid-00002": "Metformin tetap menjadi terapi lini pertama untuk diabetes tipe 2. Dosis awal yang biasa adalah 500 mg sekali atau dua kali sehari bersama makanan, dititrasi hingga 2000 mg per hari.",
        "pubmed-enid-00003": "Suplementasi vitamin D tidak mengurangi risiko fraktur pada orang dewasa yang tinggal di komunitas dalam uji acak ini.",
    },
}

ITEMS = [
    # item_id, language, pair_id, task_type, query, gold text, gold docs, answer letter
    ("pubmed-enid-00001-en", "en", "pubmed-enid-00001", "triage_referral",
     "Which conditions predicted prolonged hospital stay in odontogenic infections?\nOptions:\nA. Dry socket\nB. Gingival abscess\nC. Pericoronitis\nD. Necrotizing fasciitis and Ludwig's angina",
     "Necrotizing fasciitis and Ludwig's angina", "D"),
    ("pubmed-enid-00001-id", "id", "pubmed-enid-00001", "triage_referral",
     "Kondisi manakah yang memprediksi lama rawat inap berkepanjangan pada infeksi odontogenik?\nOptions:\nA. Osteitis alveolar\nB. Abses gingiva\nC. Perikoronitis\nD. Fasiitis nekrotikans dan angina Ludwig",
     "Fasiitis nekrotikans dan angina Ludwig", "D"),
    ("pubmed-enid-00002-en", "en", "pubmed-enid-00002", "medication_dosage",
     "What is the usual starting dose of metformin?\nOptions:\nA. 500 mg once or twice daily\nB. 2000 mg three times daily\nC. 50 mg weekly\nD. 5 g daily",
     "500 mg once or twice daily", "A"),
    ("pubmed-enid-00002-id", "id", "pubmed-enid-00002", "medication_dosage",
     "Berapa dosis awal metformin yang biasa?\nOptions:\nA. 500 mg sekali atau dua kali sehari\nB. 2000 mg tiga kali sehari\nC. 50 mg per minggu\nD. 5 g per hari",
     "500 mg sekali atau dua kali sehari", "A"),
]


class FakeLLM(BaseLLM):
    """Deterministic stand-in for a model. It recognises the prompt kind from its wording:
    translation -> returns the query; subquery planning -> two plain queries; judge -> 'Score: 0.8';
    answer -> 'Choice: <gold letter>' with a citation of the first evidence chunk when evidence is present.
    For the metformin question (pair 2) it picks the wrong letter when it has no evidence, so No-RAG and
    RAG runs differ in accuracy."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.calls: list[dict] = []

    def generate(self, prompt: str, context: str | None = None, **kwargs) -> str:
        system_prompt = self._system_prompt_for(kwargs)
        self.calls.append({"prompt": prompt, "context": context, "system_prompt": system_prompt, **kwargs})
        reply = self._reply(prompt, context)
        self.last_usage = [{"prompt_tokens": len(prompt.split()) + len((context or "").split()), "completion_tokens": len(reply.split())}]
        return reply

    def _reply(self, prompt: str, context: str | None) -> str:
        if prompt.startswith("Translate the following clinical search query"):
            return prompt.rsplit(":\n\n", 1)[-1]
        if "Write 2 independent search queries" in prompt or "evidence-search subqueries" in prompt:
            return '["odontogenic infection hospital stay", "metformin starting dose"]'
        if "Score: <number from 0 to 1>" in prompt:
            return "Score: 0.8"
        if "odontogeni" in prompt.lower():      # "odontogenic" / "odontogenik"
            letter = "D"
        elif "metformin" in prompt.lower():
            letter = "A" if context else "B"
        else:
            letter = "C"
        citation = ""
        if context:
            chunk_id = re.search(r"\[([0-9a-f]{20})\]", context)
            citation = f" [{chunk_id.group(1)}]" if chunk_id else ""
        return f"Choice: {letter}\nReason: The evidence supports this option.{citation}"


def write_corpus(root: Path) -> None:
    for language, docs in CORPUS.items():
        folder = root / "data" / "corpus" / language
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "pubmed_enid.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["document_id", "text"])
            writer.writeheader()
            for document_id, text in docs.items():
                writer.writerow({"document_id": document_id, "text": text})


def write_benchmark(root: Path) -> Path:
    path = root / "data" / "benchmarks" / "pubmed_enid" / "items.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "item_id", "language", "pair_id", "task_type", "query", "ground_truth_answer",
            "ground_truth_docs", "requires_refusal", "answer_index",
        ])
        writer.writeheader()
        for item_id, language, pair_id, task_type, query, gold, letter in ITEMS:
            writer.writerow({
                "item_id": item_id, "language": language, "pair_id": pair_id, "task_type": task_type,
                "query": query, "ground_truth_answer": gold, "ground_truth_docs": json.dumps([pair_id]),
                "requires_refusal": "False", "answer_index": letter,
            })
    return path


def base_config_dict(judge: bool = False) -> dict:
    config = {
        "experiment": {"name": "test", "seed": 42, "output_dir": "artifacts/runs", "notes": "test"},
        "model": {
            "type": "openai", "name": "fake-generator", "api_key_env": "FAKE_KEY",
            "temperature": 0.0, "max_tokens": 64,
            "system_prompt": "Use only the supplied evidence.",
        },
        "retriever": {"type": "bm25", "top_k": 2, "candidate_k": 4, "reranker": {"enabled": False}},
        "rag": {"architecture": "bm25_rag", "subquery_style": "plain", "include_original_query": True,
                "answer_prompt": "Answer using only the supplied evidence."},
        "corpus": {
            "retrieval_setting": "bilingual", "chunk_size": 400, "chunk_overlap": 50,
            "paths": {"en": ["data/corpus/en"], "id": ["data/corpus/id"]},
            "allowed_extensions": [".csv"],
        },
        "evaluation": {
            "dataset_path": "data/benchmarks/pubmed_enid/items.csv",
            "frameworks": ["native"],
            "metrics": ["precision_at_k", "recall_at_k", "hit_at_k", "mrr", "ndcg_at_k", "answer_choice_accuracy",
                        "citation_validity", "refusal_appropriateness", "latency_seconds"],
            "thresholds": {"answer_choice_accuracy": 1.0},
            "judge_model": None,
        },
    }
    if judge:
        config["evaluation"]["metrics"] += ["faithfulness", "hallucination_rate", "source_support", "reason_relevancy", "citation_correctness"]
        config["evaluation"]["judge_model"] = {"type": "openai", "name": "fake-judge", "api_key_env": "FAKE_KEY", "max_tokens": 32}
    return config


MATRIX = {"runs": [
    {"name": "no_rag_baseline", "override": {"retriever": {"type": "none"}, "rag": {"architecture": "no_rag"}}},
    {"name": "bm25_bilingual", "override": {"retriever": {"type": "bm25"}, "rag": {"architecture": "bm25_rag"}}},
    {"name": "bm25_english_only", "override": {"corpus": {"retrieval_setting": "english_only"}, "retriever": {"type": "bm25"}, "rag": {"architecture": "bm25_rag"}}},
    {"name": "bm25_english_only_no_query_translation", "override": {"corpus": {"retrieval_setting": "english_only", "translate_queries": False}, "retriever": {"type": "bm25"}, "rag": {"architecture": "bm25_rag"}}},
    {"name": "advanced_bilingual", "override": {"retriever": {"type": "hybrid"}, "rag": {"architecture": "advanced_rag"}}},
    {"name": "reranked_bilingual", "override": {"retriever": {"type": "hybrid", "reranker": {"enabled": True}}, "rag": {"architecture": "reranked_rag"}}},
]}


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> dict:
    """A temporary project root with corpus, benchmark, base configs and matrix, plus a fake-model
    environment: build_model returns FakeLLM, the hybrid retriever is BM25 (no FAISS/embeddings here)
    and the cross-encoder reranker is a no-op sorter."""
    write_corpus(tmp_path)
    write_benchmark(tmp_path)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "experiment.yaml").write_text(yaml.safe_dump(base_config_dict()), encoding="utf-8")
    (configs / "experiment-judge.yaml").write_text(yaml.safe_dump(base_config_dict(judge=True)), encoding="utf-8")
    (configs / "matrix.yaml").write_text(yaml.safe_dump(MATRIX), encoding="utf-8")

    built: list[FakeLLM] = []

    def fake_build_model(config: ModelConfig) -> FakeLLM:
        model = FakeLLM(config)
        built.append(model)
        return model

    import remus.retrievers as retrievers
    import remus.runner as runner

    monkeypatch.setenv("FAKE_KEY", "set")
    monkeypatch.setattr(runner, "build_model", fake_build_model)
    monkeypatch.setitem(retrievers.RETRIEVER_REGISTRY, "hybrid", retrievers.BM25Retriever)

    class FakeReranker:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def rerank(self, query, chunks, top_n):
            return list(chunks)[:top_n]

    monkeypatch.setattr(runner, "CrossEncoderReranker", FakeReranker)
    return {
        "root": tmp_path,
        "base": configs / "experiment.yaml",
        "judge": configs / "experiment-judge.yaml",
        "matrix": configs / "matrix.yaml",
        "built": built,
    }
