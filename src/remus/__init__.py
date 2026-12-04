"""Remus: configuration-driven multilingual medical RAG benchmarking."""

from .config import ExperimentConfig, load_config
from .types import Chunk, EvaluationExample, RAGResult

__all__ = ["Chunk", "EvaluationExample", "ExperimentConfig", "RAGResult", "load_config"]

# Must run before transformers builds any model; see torch_compat.py (Hub image PyTorch 2.6.0a0).
from .torch_compat import apply_torch_compat as _apply_torch_compat

_apply_torch_compat()
