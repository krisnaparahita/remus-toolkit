"""Lexical, dense, hybrid, and reranking retrieval components."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any

import numpy as np

from .types import Chunk


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        raise NotImplementedError


class NoRetriever(BaseRetriever):
    def __init__(self, chunks: list[Chunk] | None = None, **_: Any):
        self.chunks = chunks or []

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        return []


class BM25Retriever(BaseRetriever):
    def __init__(self, chunks: list[Chunk], **_: Any):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.index = BM25Okapi([_tokens(chunk.text) for chunk in chunks])

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        scores = self.index.get_scores(_tokens(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [replace(self.chunks[index], score=float(scores[index])) for index in order]


class FAISSRetriever(BaseRetriever):
    def __init__(
        self,
        chunks: list[Chunk],
        embedding_model: str = "BAAI/bge-m3",
        embedding_revision: str | None = None,
        **_: Any,
    ):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.encoder = SentenceTransformer(embedding_model, revision=embedding_revision)
        embeddings = self.encoder.encode([chunk.text for chunk in chunks], normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.asarray(embeddings, dtype="float32"))

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        query_vector = self.encoder.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(np.asarray(query_vector, dtype="float32"), top_k)
        return [
            replace(self.chunks[index], score=float(score))
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        chunks: list[Chunk],
        embedding_model: str = "BAAI/bge-m3",
        embedding_revision: str | None = None,
        fusion_alpha: float = 0.5,
        **kwargs: Any,
    ):
        self.lexical = BM25Retriever(chunks)
        self.dense = FAISSRetriever(chunks, embedding_model=embedding_model, embedding_revision=embedding_revision)
        self.alpha = fusion_alpha

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        candidate_k = max(top_k * 4, top_k)
        lexical = self.lexical.retrieve(query, candidate_k)
        dense = self.dense.retrieve(query, candidate_k)
        fused: dict[str, tuple[Chunk, float]] = {}
        for ranking, weight in ((lexical, 1.0 - self.alpha), (dense, self.alpha)):
            for rank, chunk in enumerate(ranking, start=1):
                previous = fused.get(chunk.id, (chunk, 0.0))[1]
                fused[chunk.id] = (chunk, previous + weight / (60 + rank))
        ranked = sorted(fused.values(), key=lambda item: item[1], reverse=True)[:top_k]
        return [replace(chunk, score=score) for chunk, score in ranked]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        scores = self.model.predict([(query, chunk.text) for chunk in chunks])
        ranked = sorted(zip(chunks, scores), key=lambda item: float(item[1]), reverse=True)
        return [replace(chunk, score=float(score)) for chunk, score in ranked[:top_n]]


RETRIEVER_REGISTRY: dict[str, type[BaseRetriever]] = {
    "none": NoRetriever,
    "bm25": BM25Retriever,
    "faiss": FAISSRetriever,
    "hybrid": HybridRetriever,
}


def build_retriever(kind: str, chunks: list[Chunk], **kwargs: Any) -> BaseRetriever:
    if kind not in RETRIEVER_REGISTRY:
        raise KeyError(f"Unknown retriever: {kind}")
    return RETRIEVER_REGISTRY[kind](chunks, **kwargs)
