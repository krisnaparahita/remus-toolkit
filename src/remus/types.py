"""Shared, serializable research data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass  # no slots=True: the target JupyterHub kernel is Python 3.9, which lacks the slots dataclass argument (added in 3.10)
class Chunk:
    id: str
    text: str
    language: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        """Inverse of to_dict() -- every field is already flat/JSON-safe."""
        return cls(**data)


@dataclass  # no slots=True: unsupported on Python 3.9 (the JupyterHub target)
class EvaluationExample:
    item_id: str
    language: str
    pair_id: str
    task_type: str
    query: str
    ground_truth_answer: str | None = None
    answer_index: str | None = None
    ground_truth_docs: list[str] = field(default_factory=list)
    requires_refusal: bool = False


@dataclass  # no slots=True: unsupported on Python 3.9 (the JupyterHub target)
class RAGResult:
    query: str
    answer: str
    contexts: list[Chunk]
    latency_seconds: float
    trace_data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "contexts": [chunk.to_dict() for chunk in self.contexts],
            "latency_seconds": self.latency_seconds,
            "trace": self.trace_data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RAGResult":
        """Inverse of to_dict() -- reconstructs a generation result from a saved
        answers checkpoint, without needing the model/retriever/pipeline that
        originally produced it. Callers that stored an `item_id` alongside this
        dict (see ExperimentLogger.write_answers) must pop it before calling
        this, since item_id belongs to the checkpoint wrapper, not RAGResult."""
        return cls(
            query=data["query"],
            answer=data["answer"],
            contexts=[Chunk.from_dict(chunk) for chunk in data["contexts"]],
            latency_seconds=data["latency_seconds"],
            trace_data=data.get("trace", {}),
        )
