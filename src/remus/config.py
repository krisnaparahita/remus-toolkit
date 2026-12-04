"""Typed, external experiment configuration."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentMeta(StrictModel):
    name: str
    seed: int = 42
    output_dir: Path = Path("artifacts/runs")
    notes: str = ""


# Model backends. "hf_local": a Hugging Face text model (AutoModelForCausalLM + text-generation pipeline).
# "hf_multimodal": a Hugging Face checkpoint published with a vision encoder (e.g. Gemma 4, MedGemma,
# Qwen3.8), loaded with its multimodal class and processor but used with text-only prompts.
# "openai": the OpenAI API or any OpenAI-compatible server (vLLM, OpenRouter, ...) via base_url.
ModelType = Literal["openai", "anthropic", "hf_local", "hf_multimodal"]
HF_TYPES = ("hf_local", "hf_multimodal")


class ModelConfig(StrictModel):
    type: ModelType
    name: str
    # Optional[X] rather than X | None: Pydantic resolves these annotations
    # at class-definition time to build the validation schema, which needs
    # type.__or__ for bare `|` unions — added in Python 3.10, unavailable on
    # the JupyterHub target's Python 3.9.
    revision: Optional[str] = None
    parameter_count_billions: Optional[float] = Field(default=None, gt=0)
    quantization: Literal["none", "8bit", "4bit"] = "none"
    context_length: int = Field(default=8192, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)
    system_prompt: str = ""
    device: str = "auto"
    api_key_env: Optional[str] = None
    # Only meaningful for type="openai"/"anthropic": overrides the SDK's default
    # endpoint so any OpenAI/Anthropic-API-compatible platform (OpenRouter,
    # Together, Groq, etc.) can be used instead of the vendor's own API. Unused
    # for the main experiment model (hf_local by design) but required here since
    # attach_available_judge_metrics builds a ModelConfig from JudgeConfig fields
    # to hand to build_model, and that's the field OpenAIModel/AnthropicModel read.
    base_url: Optional[str] = None
    # Only read by HFLocalModel: how many prompts the transformers text-generation
    # pipeline batches through the GPU in one forward pass. Passing this to the
    # pipeline constructor (rather than calling it once per prompt) is what avoids
    # transformers' "using the pipelines sequentially on GPU" warning.
    generation_batch_size: int = Field(default=8, gt=0)
    # Extra arguments for the tokenizer's/processor's chat template, e.g. {"enable_thinking": false}
    # for Qwen3-family models whose template starts a thinking block by default. Empty = template default.
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_immutable_hf_revision(self) -> "ModelConfig":
        if self.type not in HF_TYPES:
            return self
        if not self.revision or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError(
                f"{self.type} model.revision must be a full 40-character Hugging Face commit hash"
            )
        if self.parameter_count_billions is None:
            raise ValueError(f"{self.type} model.parameter_count_billions is required for the VRAM check")
        return self


class RerankerConfig(StrictModel):
    enabled: bool = False
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = Field(default=5, gt=0)


class RetrieverConfig(StrictModel):
    type: Literal["none", "bm25", "faiss", "hybrid"]
    top_k: int = Field(default=5, gt=0)
    candidate_k: int = Field(default=20, gt=0)
    embedding_model: str = "BAAI/bge-m3"
    # Optional Hub commit for the embedding model. v3 pins BAAI/bge-m3 refs/pr/130 (the safetensors conversion,
    # otherwise identical to main), because transformers 5.x refuses torch.load of pytorch_model.bin on torch < 2.6.
    embedding_revision: Optional[str] = None
    index_path: Path = Path("vector_stores/default")
    fusion_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)


class RAGConfig(StrictModel):
    architecture: Literal[
        "no_rag",
        "bm25_rag",
        "dense_rag",
        "advanced_rag",
        "reranked_rag",
        "agentic_rag",
    ]
    context_separator: str = "\n\n---\n\n"
    max_context_chars: int = Field(default=24000, gt=0)
    multi_hop_steps: int = Field(default=2, ge=1, le=5)
    # "json" is the original Advanced-RAG planning call (strict JSON parse, whole question on
    # failure). "plain" asks for short plain-language queries under a neutral system prompt and
    # uses a tolerant parser; see MultiHopRAGPipeline. Opt-in so earlier runs stay reproducible.
    subquery_style: Literal["json", "plain"] = "json"
    # Advanced-RAG only: also retrieve with the full original question, next to the subqueries.
    # Opt-in so earlier runs stay reproducible.
    include_original_query: bool = False
    include_citations: bool = True
    answer_prompt: str = "Answer using only the supplied evidence."


class CorpusConfig(StrictModel):
    retrieval_setting: Literal["english_only", "bilingual"]
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    paths: dict[str, list[Path]]
    allowed_extensions: list[str]
    metadata_fields: list[str] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    translated_query_language: str = "en"
    translate_queries: bool = True


class JudgeConfig(StrictModel):
    type: ModelType
    name: str
    revision: Optional[str] = None
    parameter_count_billions: Optional[float] = Field(default=None, gt=0)
    quantization: Literal["none", "8bit", "4bit"] = "none"
    api_key_env: Optional[str] = None
    # OpenAI-API-compatible endpoint override (OpenRouter, Together, Groq, etc.)
    # for type="openai"; see ModelConfig.base_url.
    base_url: Optional[str] = None
    # See ModelConfig.device: defaults to "auto" for portability, but a
    # single-GPU/MIG host may need this pinned explicitly (e.g. "cuda:0") if
    # accelerate's auto device-map balancing offloads layers to CPU despite
    # ample free VRAM. Not read from ModelConfig by default because
    # attach_available_judge_metrics builds the judge's ModelConfig from
    # JudgeConfig fields, not the main model's config.
    device: str = "auto"
    # See ModelConfig.generation_batch_size. The judge typically has more
    # headroom to raise this than the main model does: its own output is short
    # (max_tokens=32, just "Score: <number>"), though its input prompt still
    # embeds the retrieved evidence context, so memory doesn't shrink as much
    # as the short output alone would suggest. Not inherited from ModelConfig
    # for the same reason as device above.
    generation_batch_size: int = Field(default=8, gt=0)
    # See ModelConfig.chat_template_kwargs (e.g. {"enable_thinking": false} for a Qwen3-family judge).
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Output budget of one rubric call ("Score: <number>"), and of one RAGAS/DeepEval call, which writes
    # statement lists and verdicts as JSON and needs far more.
    max_tokens: int = Field(default=32, gt=0)
    framework_max_tokens: int = Field(default=1024, gt=0)

    @model_validator(mode="after")
    def require_immutable_hf_revision(self) -> "JudgeConfig":
        if self.type not in HF_TYPES:
            return self
        if not self.revision or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError(
                f"{self.type} judge_model.revision must be a full 40-character Hugging Face commit hash"
            )
        if self.parameter_count_billions is None:
            raise ValueError(f"{self.type} judge_model.parameter_count_billions is required for the VRAM check")
        return self


class EvaluationConfig(StrictModel):
    dataset_path: Path
    # Which scoring layers may run. "native" metrics always run. RAGAS/DeepEval metrics run only when the
    # framework is listed here AND the metric is listed in `metrics` with its prefix, e.g. "ragas:faithfulness"
    # or "deepeval:hallucination" -- so either library is switched off by removing it from this list.
    frameworks: list[Literal["native", "ragas", "deepeval"]]
    metrics: list[str]
    thresholds: dict[str, float]
    fail_on_threshold: bool = False
    judge_model: Optional[JudgeConfig] = None
    # Framework metrics make several long judge calls per item; optionally score them on a fixed sample of
    # question pairs (both languages of a pair), the same pairs in every run. None = all items.
    framework_sample_pairs: Optional[int] = Field(default=None, gt=0)
    framework_sample_seed: int = 42


class ExperimentConfig(StrictModel):
    experiment: ExperimentMeta
    model: ModelConfig
    retriever: RetrieverConfig
    rag: RAGConfig
    corpus: CorpusConfig
    evaluation: EvaluationConfig

    @model_validator(mode="after")
    def validate_architecture_retriever_pairing(self) -> "ExperimentConfig":
        expected_retriever = {
            "no_rag": "none",
            "bm25_rag": "bm25",
            "dense_rag": "faiss",
            "advanced_rag": "hybrid",
            "reranked_rag": "hybrid",
        }.get(self.rag.architecture)
        if expected_retriever and self.retriever.type != expected_retriever:
            raise ValueError(
                f"{self.rag.architecture} requires retriever.type={expected_retriever}"
            )
        if self.rag.architecture == "reranked_rag" and not self.retriever.reranker.enabled:
            raise ValueError("reranked_rag requires retriever.reranker.enabled=true")
        return self

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-compatible snapshot suitable for run records."""
        return self.model_dump(mode="json")


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate one YAML configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    return ExperimentConfig.model_validate(raw)
