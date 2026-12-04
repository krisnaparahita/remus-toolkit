from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from remus.config import ExperimentConfig, load_config
from remus.experiments import load_experiment_matrix

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"


def _base() -> dict:
    return yaml.safe_load((CONFIGS / "experiment.yaml").read_text(encoding="utf-8"))


def test_shipped_configs_load_and_matrices_expand():
    for name in ("experiment.yaml", "experiment-no-rag-neutral.yaml", "experiment-judge.yaml", "experiment-judge-api.yaml"):
        config = load_config(CONFIGS / name)
        assert config.evaluation.dataset_path == Path("data/benchmarks/pubmed_enid/pubmed_enid_qa_500_items.csv")
    main = load_experiment_matrix(CONFIGS / "experiment.yaml", CONFIGS / "experiment-matrix.yaml")
    assert [c.experiment.name for c in main] == [
        "no_rag_baseline", "bm25_english_only", "bm25_english_only_no_query_translation", "bm25_bilingual",
        "dense_english_only", "dense_english_only_no_query_translation", "dense_bilingual",
        "advanced_english_only", "advanced_english_only_no_query_translation", "advanced_bilingual", "reranked_bilingual",
    ]
    assert {c.model.name for c in main} == {"meta-llama/Llama-3.1-8B-Instruct"}
    judge = load_experiment_matrix(CONFIGS / "experiment-judge.yaml", CONFIGS / "experiment-matrix.yaml")
    assert len(judge) == 11 and judge[0].evaluation.judge_model.name == "Qwen/Qwen3.8-27B"
    neutral = load_experiment_matrix(CONFIGS / "experiment-no-rag-neutral.yaml", CONFIGS / "experiment-matrix-no-rag-neutral.yaml")
    assert [c.experiment.name for c in neutral] == ["no_rag_neutral_prompt"]


def test_neutral_config_shares_the_generator_block():
    main, neutral = load_config(CONFIGS / "experiment.yaml").model, load_config(CONFIGS / "experiment-no-rag-neutral.yaml").model
    for field in ("type", "name", "revision", "quantization", "generation_batch_size", "max_tokens", "temperature"):
        assert getattr(main, field) == getattr(neutral, field), field
    assert main.system_prompt != neutral.system_prompt


def test_architecture_requires_matching_retriever():
    raw = _base()
    raw["rag"]["architecture"] = "dense_rag"      # retriever stays bm25
    with pytest.raises(ValidationError, match="dense_rag requires retriever.type=faiss"):
        ExperimentConfig.model_validate(raw)


def test_reranked_requires_reranker_enabled():
    raw = _base()
    raw["rag"]["architecture"] = "reranked_rag"
    raw["retriever"]["type"] = "hybrid"
    with pytest.raises(ValidationError, match="reranker.enabled=true"):
        ExperimentConfig.model_validate(raw)


def test_hf_models_need_a_full_commit_hash_and_parameter_count():
    raw = _base()
    raw["model"]["revision"] = "main"
    with pytest.raises(ValidationError, match="40-character"):
        ExperimentConfig.model_validate(raw)
    raw = _base()
    raw["model"]["parameter_count_billions"] = None
    with pytest.raises(ValidationError, match="parameter_count_billions"):
        ExperimentConfig.model_validate(raw)
    raw = _base()
    raw["evaluation"]["judge_model"] = {"type": "hf_local", "name": "x", "revision": "abc"}
    with pytest.raises(ValidationError, match="judge_model.revision"):
        ExperimentConfig.model_validate(raw)


def test_unknown_keys_are_rejected():
    raw = _base()
    raw["rag"]["temperature"] = 0.5
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ExperimentConfig.model_validate(raw)


def test_matrix_may_not_change_the_model(tmp_path):
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(yaml.safe_dump({"runs": [{"name": "other_model", "override": {"model": {"name": "someone/else"}}}]}))
    with pytest.raises(ValueError, match="one identical model config"):
        load_experiment_matrix(CONFIGS / "experiment.yaml", matrix)
