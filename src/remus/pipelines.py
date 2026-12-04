"""Composable RAG architectures with evidence and parameter traces."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from .config import RAGConfig
from .models import BaseLLM
from .retrievers import BaseRetriever, CrossEncoderReranker
from .types import Chunk, RAGResult


QueryTransform = Callable[[str], str]

# Used only for the plain-style Advanced-RAG planning call. The configured system prompt tells the
# model to "use only the supplied evidence"; the planning call has no evidence, so it runs under this
# neutral prompt instead.
PLAIN_SUBQUERY_SYSTEM_PROMPT = "You are a helpful assistant."


def identity_query(query: str) -> str:
    return query


def _transform_queries(query_transform: QueryTransform, queries: list[str]) -> list[str]:
    """Route a group of queries through query_transform in one batch call when it
    supports one (e.g. LLMQueryTranslator.batch), instead of one call per query.
    identity_query and other plain callables have no `batch` attribute and fall
    back to per-query calls, which is free since they never touch the model."""
    batch_fn = getattr(query_transform, "batch", None)
    if batch_fn is not None:
        return list(batch_fn(queries))
    return [query_transform(query) for query in queries]


class LLMQueryTranslator:
    """Translate only the retrieval query while preserving the answer language."""

    def __init__(self, model: BaseLLM, target_language: str = "English"):
        self.model = model
        self.target_language = target_language

    def _prompt(self, query: str) -> str:
        return (
            f"Translate the following clinical search query into {self.target_language}. "
            "Return only the translation; preserve all clinical details:\n\n"
            f"{query}"
        )

    def __call__(self, query: str) -> str:
        return self.model.generate(self._prompt(query))

    def batch(self, queries: list[str]) -> list[str]:
        """Batched counterpart to __call__: one generate_batch call for the whole
        group instead of one generate() call per query — the same batching
        principle BaseLLM.generate_batch already applies to answer generation,
        applied here to retrieval-query translation, which was previously
        left as N sequential single-item calls even when answer generation
        was already batched."""
        return list(self.model.generate_batch([self._prompt(query) for query in queries]))


class BaseRAGPipeline(ABC):
    def __init__(
        self,
        model: BaseLLM,
        retriever: BaseRetriever,
        config: RAGConfig,
        top_k: int = 5,
        query_transform: QueryTransform = identity_query,
    ):
        self.model = model
        self.retriever = retriever
        self.config = config
        self.top_k = top_k
        self.query_transform = query_transform
        self._last_trace: dict[str, Any] = {}

    def _usage(self, expected: int) -> list[dict[str, int] | None]:
        """Token usage of the model's most recent call, one entry per prompt, or None entries when
        it was not recorded (for example when the query transform made no model call)."""
        usage = list(getattr(self.model, "last_usage", None) or [])
        return usage if len(usage) == expected else [None] * expected

    @staticmethod
    def _tokens(**parts: Any) -> dict[str, Any]:
        """Token counts for one item: one entry per model call that produced it, plus a total.
        A part may be one usage dict, a list of them (several calls of one kind), or None."""
        out: dict[str, Any] = {}
        prompt_total = completion_total = 0
        for name, part in parts.items():
            items = part if isinstance(part, list) else [part]
            items = [item for item in items if item]
            if not items:
                continue
            prompt = sum(item["prompt_tokens"] for item in items)
            completion = sum(item["completion_tokens"] for item in items)
            out[name] = {"prompt_tokens": prompt, "completion_tokens": completion}
            prompt_total += prompt
            completion_total += completion
        out["total"] = {
            "prompt_tokens": prompt_total,
            "completion_tokens": completion_total,
            "all": prompt_total + completion_total,
        }
        return out

    def _context(self, chunks: list[Chunk]) -> str:
        blocks = [f"[{chunk.id}]\n{chunk.text}" for chunk in chunks]
        return self.config.context_separator.join(blocks)[: self.config.max_context_chars]

    def _answer_prompt(self, query: str) -> str:
        citation_instruction = " Cite supporting chunk IDs in square brackets within Reason." if self.config.include_citations else ""
        format_instruction = (
            " Respond in exactly this two-line format:\nChoice: <A/B/C/D>\nReason: <your explanation>."
            f"{citation_instruction}"
        )
        return f"{self.config.answer_prompt}{format_instruction}\n\nClinical question:\n{query}"

    def _result(
        self,
        query: str,
        answer: str,
        contexts: list[Chunk],
        started_at: float,
        latency_seconds: float | None = None,
        **trace: Any,
    ) -> RAGResult:
        self._last_trace = {
            "architecture": self.config.architecture,
            "model_type": self.model.config.type,
            "model_name": self.model.config.name,
            "model_revision": self.model.config.revision,
            "temperature": self.model.config.temperature,
            "top_k": self.top_k,
            "retrieved_chunk_ids": [chunk.id for chunk in contexts],
            **trace,
        }
        # answer_batch() passes latency_seconds explicitly: a shared GPU batch call
        # has no true per-item wall-clock time, so batched pipelines divide the
        # total batch latency evenly across items rather than reusing this
        # single-item formula, which would attribute the whole batch's time to
        # every item in it.
        latency = latency_seconds if latency_seconds is not None else time.perf_counter() - started_at
        return RAGResult(query, answer, contexts, latency, self._last_trace.copy())

    def trace(self) -> dict[str, Any]:
        return self._last_trace.copy()

    @abstractmethod
    def answer(self, query: str) -> RAGResult:
        raise NotImplementedError

    def answer_batch(self, queries: list[str]) -> list[RAGResult]:
        """Default sequential fallback; pipelines with a GPU-batchable generation
        step override this to make one grouped call instead of one per query."""
        return [self.answer(query) for query in queries]


class NoRAGPipeline(BaseRAGPipeline):
    def answer(self, query: str) -> RAGResult:
        started_at = time.perf_counter()
        answer = self.model.generate(self._answer_prompt(query))
        return self._result(query, answer, [], started_at, retrieval_query=None)

    def answer_batch(self, queries: list[str]) -> list[RAGResult]:
        started_at = time.perf_counter()
        prompts = [self._answer_prompt(query) for query in queries]
        answers = self.model.generate_batch(prompts)
        answer_usage = self._usage(len(queries))
        per_item_latency = (time.perf_counter() - started_at) / len(queries)
        return [
            self._result(
                query, answer, [], started_at,
                latency_seconds=per_item_latency, retrieval_query=None,
                tokens=self._tokens(answer=usage),
                batched=True, batch_size=len(queries),
            )
            for query, answer, usage in zip(queries, answers, answer_usage)
        ]


class BasicRAGPipeline(BaseRAGPipeline):
    def answer(self, query: str) -> RAGResult:
        started_at = time.perf_counter()
        retrieval_query = self.query_transform(query)
        chunks = self.retriever.retrieve(retrieval_query, self.top_k)
        answer = self.model.generate(self._answer_prompt(query), context=self._context(chunks))
        return self._result(query, answer, chunks, started_at, retrieval_query=retrieval_query)

    def answer_batch(self, queries: list[str]) -> list[RAGResult]:
        started_at = time.perf_counter()
        self.model.last_usage = []
        retrieval_queries = _transform_queries(self.query_transform, queries)
        translation_usage = self._usage(len(queries))
        chunks_per_query = [self.retriever.retrieve(rq, self.top_k) for rq in retrieval_queries]
        prompts = [self._answer_prompt(query) for query in queries]
        contexts = [self._context(chunks) for chunks in chunks_per_query]
        answers = self.model.generate_batch(prompts, contexts)
        answer_usage = self._usage(len(queries))
        per_item_latency = (time.perf_counter() - started_at) / len(queries)
        return [
            self._result(
                query, answer, chunks, started_at,
                latency_seconds=per_item_latency, retrieval_query=retrieval_query,
                tokens=self._tokens(translation=translated, answer=used),
                batched=True, batch_size=len(queries),
            )
            for query, answer, chunks, retrieval_query, translated, used in zip(
                queries, answers, chunks_per_query, retrieval_queries, translation_usage, answer_usage
            )
        ]


class RerankedRAGPipeline(BaseRAGPipeline):
    def __init__(self, *args: Any, reranker: CrossEncoderReranker, candidate_k: int = 20, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.reranker = reranker
        self.candidate_k = candidate_k

    def answer(self, query: str) -> RAGResult:
        started_at = time.perf_counter()
        retrieval_query = self.query_transform(query)
        candidates = self.retriever.retrieve(retrieval_query, self.candidate_k)
        chunks = self.reranker.rerank(retrieval_query, candidates, self.top_k)
        answer = self.model.generate(self._answer_prompt(query), context=self._context(chunks))
        return self._result(
            query,
            answer,
            chunks,
            started_at,
            retrieval_query=retrieval_query,
            candidate_chunk_ids=[chunk.id for chunk in candidates],
        )

    def answer_batch(self, queries: list[str]) -> list[RAGResult]:
        started_at = time.perf_counter()
        self.model.last_usage = []
        retrieval_queries = _transform_queries(self.query_transform, queries)
        translation_usage = self._usage(len(queries))
        candidates_per_query = [self.retriever.retrieve(rq, self.candidate_k) for rq in retrieval_queries]
        chunks_per_query = [
            self.reranker.rerank(rq, candidates, self.top_k)
            for rq, candidates in zip(retrieval_queries, candidates_per_query)
        ]
        prompts = [self._answer_prompt(query) for query in queries]
        contexts = [self._context(chunks) for chunks in chunks_per_query]
        answers = self.model.generate_batch(prompts, contexts)
        answer_usage = self._usage(len(queries))
        per_item_latency = (time.perf_counter() - started_at) / len(queries)
        return [
            self._result(
                query, answer, chunks, started_at,
                latency_seconds=per_item_latency,
                retrieval_query=retrieval_query,
                candidate_chunk_ids=[chunk.id for chunk in candidates],
                tokens=self._tokens(translation=translated, answer=used),
                batched=True, batch_size=len(queries),
            )
            for query, answer, chunks, retrieval_query, candidates, translated, used in zip(
                queries, answers, chunks_per_query, retrieval_queries, candidates_per_query,
                translation_usage, answer_usage,
            )
        ]


class MultiHopRAGPipeline(BaseRAGPipeline):
    """Generate focused subqueries, retrieve per hop, and synthesize all evidence."""

    def _subqueries_prompt(self, query: str) -> str:
        steps = self.config.multi_hop_steps
        if self.config.subquery_style == "plain":
            # Question first, a plain-language rule (the first probe showed that Boolean search strings with
            # unescaped quotes were what broke the JSON), and one format line with an example.
            return (
                f"Clinical question (do not answer it):\n{query}\n\n"
                f"Write {steps} independent search queries that would retrieve the evidence needed to answer this "
                "question. Each query is a short plain-language phrase of at most 12 words. Do not use quotation "
                "marks, parentheses, brackets, or the words AND and OR inside a query. "
                f"Reply with a JSON array of exactly {steps} strings and nothing else, in this format:\n"
                '["first search query", "second search query"]'
            )
        return (
            f"Create {steps} independent clinical evidence-search subqueries "
            "for the question below. Return only a JSON array of strings.\n\n"
            f"{query}"
        )

    def _retrieval_inputs(self, query: str, subqueries: list[str]) -> list[str]:
        """The queries actually retrieved with: the subqueries, plus the whole question when
        rag.include_original_query is set (not added twice when parsing fell back to the question)."""
        if self.config.include_original_query and query not in subqueries:
            return [*subqueries, query]
        return list(subqueries)

    def _subquery_call_kwargs(self) -> dict[str, Any]:
        if self.config.subquery_style == "plain":
            return {"system_prompt": PLAIN_SUBQUERY_SYSTEM_PROMPT}
        return {}

    def _parse_plain(self, raw: str) -> list[str] | None:
        """Tolerant parse for the plain style. Accepts a JSON list of non-empty strings after
        removing a code fence and any text before the first '[', ignores text after the array, and
        repairs one known failure (the closing ']' missing). Anything else returns None."""
        text = re.sub(r"^\s*```(?:json)?", "", raw).strip()
        start = text.find("[")
        if start < 0:
            return None
        text = text[start:]
        decoder = json.JSONDecoder()
        for candidate in (text, text.rstrip().rstrip(",") + "]"):
            try:
                parsed, _ = decoder.raw_decode(candidate)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(parsed, list)
                and parsed
                and all(isinstance(item, str) and item.strip() for item in parsed)
            ):
                return [item.strip() for item in parsed][: self.config.multi_hop_steps]
        return None

    def _parse_subqueries_with_mode(self, query: str, raw: str) -> tuple[list[str], str]:
        """Return (subqueries, mode); mode is "strict" (the whole reply parsed as a list), "repaired"
        (plain style only: needed fence removal, trailing text or a missing bracket) or "fallback"
        (the whole question is used as the only query)."""
        if self.config.subquery_style == "plain":
            subqueries = self._parse_plain(raw)
            if subqueries is None:
                return [query], "fallback"
            try:
                strict = isinstance(json.loads(raw), list)
            except (json.JSONDecodeError, TypeError):
                strict = False
            return subqueries, "strict" if strict else "repaired"
        subqueries = self._parse_subqueries(query, raw)
        return subqueries, ("fallback" if subqueries == [query] else "strict")

    def _parse_subqueries(self, query: str, raw: str) -> list[str]:
        try:
            parsed = json.loads(raw)
            # _subqueries_prompt asks for a JSON array, but a model can still
            # return well-formed JSON of the wrong shape (e.g. an object like
            # {"subqueries": [...]}) -- observed in practice specifically on
            # Indonesian-language questions, where an English-centric model's
            # structured-output reliability degrades. Slicing a non-list
            # (parsed[:n]) doesn't raise TypeError/JSONDecodeError the way a
            # malformed-JSON string does: under Python 3.12+, slice objects
            # are hashable, so dict[:n] raises KeyError (a literal missing-key
            # lookup) instead -- uncaught by the except clause below, crashing
            # the whole batch over one item. Validate the shape explicitly
            # instead of relying on which exception a wrong shape happens to
            # raise, and fall back to the same single-query behavior as
            # malformed JSON.
            if not isinstance(parsed, list):
                return [query]
            return [str(item) for item in parsed[: self.config.multi_hop_steps]]
        except (json.JSONDecodeError, TypeError):
            return [query]

    def _subqueries(self, query: str) -> list[str]:
        raw = self.model.generate(self._subqueries_prompt(query), **self._subquery_call_kwargs())
        return self._parse_subqueries_with_mode(query, raw)[0]

    def _retrieve_and_merge(self, retrieval_queries: list[str]) -> list[Chunk]:
        by_id: dict[str, Chunk] = {}
        for retrieval_query in retrieval_queries:
            for chunk in self.retriever.retrieve(retrieval_query, self.top_k):
                existing = by_id.get(chunk.id)
                if existing is None or (chunk.score or 0.0) > (existing.score or 0.0):
                    by_id[chunk.id] = chunk
        return sorted(by_id.values(), key=lambda chunk: chunk.score or 0.0, reverse=True)[: self.top_k * 2]

    def _merge_chunks(self, subqueries: list[str]) -> tuple[list[Chunk], list[str]]:
        retrieval_queries = [self.query_transform(subquery) for subquery in subqueries]
        return self._retrieve_and_merge(retrieval_queries), retrieval_queries

    def _refinement_prompt(self, query: str) -> str:
        return (
            f"{self._answer_prompt(query)}\n\nSynthesize across multiple evidence paths, reconcile conflicts, "
            "and explicitly state when the evidence is insufficient."
        )

    def answer(self, query: str) -> RAGResult:
        started_at = time.perf_counter()
        raw_subquery_reply = self.model.generate(self._subqueries_prompt(query), **self._subquery_call_kwargs())
        subqueries, parse_mode = self._parse_subqueries_with_mode(query, raw_subquery_reply)
        chunks, retrieval_queries = self._merge_chunks(self._retrieval_inputs(query, subqueries))
        answer = self.model.generate(self._refinement_prompt(query), context=self._context(chunks))
        return self._result(
            query,
            answer,
            chunks,
            started_at,
            subqueries=subqueries,
            raw_subquery_reply=raw_subquery_reply,
            subquery_parse=parse_mode,
            retrieval_queries=retrieval_queries,
        )

    def answer_batch(self, queries: list[str]) -> list[RAGResult]:
        started_at = time.perf_counter()
        raw_subqueries = self.model.generate_batch(
            [self._subqueries_prompt(query) for query in queries], **self._subquery_call_kwargs()
        )
        subquery_usage = self._usage(len(queries))
        parsed = [self._parse_subqueries_with_mode(query, raw) for query, raw in zip(queries, raw_subqueries)]
        subqueries_per_query = [subqueries for subqueries, _ in parsed]
        parse_modes = [mode for _, mode in parsed]
        # What is retrieved with: the subqueries, plus the original question if configured.
        inputs_per_query = [self._retrieval_inputs(query, subqueries) for query, subqueries in zip(queries, subqueries_per_query)]
        # Flatten every subquery across the whole group so query_transform (which
        # may be LLMQueryTranslator, itself a real model.generate() call) batches
        # once for the entire group instead of once per subquery -- the same
        # batching principle already applied to answer generation, applied here
        # to retrieval-query translation.
        flat_subqueries = [item for inputs in inputs_per_query for item in inputs]
        self.model.last_usage = []
        flat_retrieval_queries = _transform_queries(self.query_transform, flat_subqueries)
        flat_translation_usage = self._usage(len(flat_subqueries))
        translated_iter = iter(flat_retrieval_queries)
        usage_iter = iter(flat_translation_usage)
        retrieval_queries_per_query = [
            [next(translated_iter) for _ in inputs] for inputs in inputs_per_query
        ]
        translation_usage_per_query = [
            [next(usage_iter) for _ in inputs] for inputs in inputs_per_query
        ]
        chunks_per_query = [
            self._retrieve_and_merge(retrieval_queries) for retrieval_queries in retrieval_queries_per_query
        ]
        prompts = [self._refinement_prompt(query) for query in queries]
        contexts = [self._context(chunks) for chunks in chunks_per_query]
        answers = self.model.generate_batch(prompts, contexts)
        answer_usage = self._usage(len(queries))
        per_item_latency = (time.perf_counter() - started_at) / len(queries)
        return [
            self._result(
                query, answer, chunks, started_at,
                latency_seconds=per_item_latency,
                subqueries=subqueries,
                raw_subquery_reply=raw_reply,
                subquery_parse=parse_mode,
                retrieval_queries=retrieval_queries,
                tokens=self._tokens(subquery=sub_used, translation=translated, answer=used),
                batched=True, batch_size=len(queries),
            )
            for query, answer, chunks, subqueries, retrieval_queries, raw_reply, parse_mode, sub_used, translated, used in zip(
                queries, answers, chunks_per_query, subqueries_per_query, retrieval_queries_per_query,
                raw_subqueries, parse_modes, subquery_usage, translation_usage_per_query, answer_usage,
            )
        ]


class AgenticRAGPipeline(BaseRAGPipeline):
    """Bounded retrieve-or-answer loop; no web or code-execution tool is enabled."""

    def answer(self, query: str) -> RAGResult:
        started_at = time.perf_counter()
        plan_prompt = (
            "Decide whether clinical evidence retrieval is needed. Return JSON with keys "
            f"use_retrieval (boolean) and search_query (string). Question: {query}"
        )
        raw_plan = self.model.generate(plan_prompt)
        try:
            plan = json.loads(raw_plan)
        except (json.JSONDecodeError, TypeError):
            plan = {"use_retrieval": True, "search_query": query}
        chunks: list[Chunk] = []
        retrieval_query = None
        if bool(plan.get("use_retrieval", True)):
            retrieval_query = self.query_transform(str(plan.get("search_query") or query))
            chunks = self.retriever.retrieve(retrieval_query, self.top_k)
        answer = self.model.generate(self._answer_prompt(query), context=self._context(chunks) or None)
        return self._result(
            query,
            answer,
            chunks,
            started_at,
            agent_plan=plan,
            retrieval_query=retrieval_query,
            task_completed=bool(answer.strip()),
        )


RAG_ARCHITECTURE_REGISTRY: dict[str, type[BaseRAGPipeline]] = {
    "no_rag": NoRAGPipeline,
    "bm25_rag": BasicRAGPipeline,
    "dense_rag": BasicRAGPipeline,
    "advanced_rag": MultiHopRAGPipeline,
    "reranked_rag": RerankedRAGPipeline,
    "agentic_rag": AgenticRAGPipeline,
}

# Backwards-compatible public name for extension code written against the
# original registry variable.
PIPELINE_REGISTRY = RAG_ARCHITECTURE_REGISTRY


def build_pipeline(
    model: BaseLLM,
    retriever: BaseRetriever,
    config: RAGConfig,
    top_k: int,
    **kwargs: Any,
) -> BaseRAGPipeline:
    if config.architecture not in PIPELINE_REGISTRY:
        raise KeyError(f"Unknown RAG architecture: {config.architecture}")
    return PIPELINE_REGISTRY[config.architecture](model, retriever, config, top_k=top_k, **kwargs)
