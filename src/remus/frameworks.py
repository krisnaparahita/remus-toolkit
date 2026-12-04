"""RAGAS and DeepEval metrics scored by any Remus model (local Hugging Face or API).

Both libraries normally call a cloud LLM themselves. Here they call our own `BaseLLM` instead, through
two thin adapters, so the judge is whatever the judge config names: a local `hf_local`/`hf_multimodal`
model or an OpenAI-compatible endpoint. The libraries make several judge calls per item (they extract
statements, then judge each one, usually as JSON), so the adapters collect the calls that the
concurrently scored items make at the same moment and send them to the judge as one
`generate_batch` call -- the same batching the rubric judge uses.

Kept separate from the native metrics and the rubric judge (`evaluation.py`): a framework metric is
registered as its own batch metric under a prefixed name, e.g. ``ragas:faithfulness`` or
``deepeval:hallucination``, and only when its framework is listed in ``evaluation.frameworks``.
A metric that needs retrieved evidence scores NaN (not applicable) for items without evidence, and an
item outside ``evaluation.framework_sample_pairs`` scores NaN (not scored), never 0.

The libraries' internals change between versions; this module only uses their public metric classes and
custom-model interfaces. Pin exact versions in the environment that runs it.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import threading
from collections.abc import Callable
from typing import Any

from .types import EvaluationExample, RAGResult

# Both libraries send usage telemetry by default. Switch it off before they are imported: the runs are
# offline research runs, and the Hub host should not call out.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

BatchMetric = Callable[[list[tuple[EvaluationExample, RAGResult]]], list[float]]

# name -> (class name in the library, needs retrieved evidence, needs the gold answer as reference)
RAGAS_METRICS: dict[str, tuple[str, bool, bool]] = {
    "faithfulness": ("Faithfulness", True, False),
    "response_relevancy": ("ResponseRelevancy", False, False),
    "context_precision": ("LLMContextPrecisionWithReference", True, True),
    "context_recall": ("LLMContextRecall", True, True),
}
DEEPEVAL_METRICS: dict[str, tuple[str, bool, bool]] = {
    "faithfulness": ("FaithfulnessMetric", True, False),
    "answer_relevancy": ("AnswerRelevancyMetric", False, False),
    "contextual_relevancy": ("ContextualRelevancyMetric", True, False),
    "contextual_precision": ("ContextualPrecisionMetric", True, True),
    "hallucination": ("HallucinationMetric", True, False),
}
FRAMEWORKS = {"ragas": RAGAS_METRICS, "deepeval": DEEPEVAL_METRICS}


def parse_framework_metric(name: str) -> tuple[str, str] | None:
    """'ragas:faithfulness' -> ('ragas', 'faithfulness'); None for a non-framework metric name."""
    if ":" not in name:
        return None
    framework, metric = name.split(":", 1)
    if framework not in FRAMEWORKS:
        return None
    if metric not in FRAMEWORKS[framework]:
        raise KeyError(f"Unknown {framework} metric {metric!r}; known: {sorted(FRAMEWORKS[framework])}")
    return framework, metric


def sample_pair_ids(examples: list[EvaluationExample], pairs: int | None, seed: int) -> set[str] | None:
    """A fixed sample of question pairs (both languages of a pair), the same for every run that uses the
    same benchmark, size and seed. None = no sampling."""
    if not pairs:
        return None
    ids = sorted({example.pair_id for example in examples})
    if pairs >= len(ids):
        return None
    return set(random.Random(seed).sample(ids, pairs))


class _GroupedJudge:
    """Collects judge calls made concurrently by many items and sends them as one generate_batch call."""

    def __init__(self, judge: Any, max_new_tokens: int, window_seconds: float = 0.05):
        self.judge = judge
        self.max_new_tokens = max_new_tokens
        self.window_seconds = window_seconds
        self._pending: list[tuple[str, asyncio.Future]] = []
        self._flush_task: asyncio.Task | None = None
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def ask(self, prompt: str) -> str:
        future = asyncio.get_running_loop().create_future()
        self._pending.append((prompt, future))
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._flush_soon())
        return await future

    async def _flush_soon(self) -> None:
        await asyncio.sleep(self.window_seconds)
        while self._pending:
            batch, self._pending = self._pending, []
            prompts = [prompt for prompt, _ in batch]
            try:
                replies = await asyncio.to_thread(self.judge.generate_batch, prompts, max_new_tokens=self.max_new_tokens)
            except Exception as error:  # hand the failure to every waiting item instead of hanging
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
                continue
            usage = list(getattr(self.judge, "last_usage", None) or [])
            self.calls += len(prompts)
            self.prompt_tokens += sum(item.get("prompt_tokens", 0) for item in usage)
            self.completion_tokens += sum(item.get("completion_tokens", 0) for item in usage)
            for (_, future), reply in zip(batch, replies):
                if not future.done():
                    future.set_result(reply)


def _ragas_llm(grouped: _GroupedJudge) -> Any:
    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms.base import BaseRagasLLM

    class RemusRagasLLM(BaseRagasLLM):
        """RAGAS LLM interface over a Remus BaseLLM."""

        def __init__(self) -> None:
            super().__init__()

        def generate_text(self, prompt: Any, n: int = 1, temperature: float = 1e-8, stop: Any = None, callbacks: Any = None) -> Any:
            text = grouped.judge.generate_batch([prompt.to_string()], max_new_tokens=grouped.max_new_tokens)[0]
            return LLMResult(generations=[[Generation(text=text) for _ in range(n)]])

        async def agenerate_text(self, prompt: Any, n: int = 1, temperature: float | None = None, stop: Any = None, callbacks: Any = None) -> Any:
            texts = [await grouped.ask(prompt.to_string()) for _ in range(n)]
            return LLMResult(generations=[[Generation(text=text) for text in texts]])

        def is_finished(self, response: Any) -> bool:
            return True

    return RemusRagasLLM()


def _ragas_embeddings(model_name: str, revision: str | None = None) -> Any:
    from ragas.embeddings.base import BaseRagasEmbeddings

    class RemusRagasEmbeddings(BaseRagasEmbeddings):
        """Sentence-transformers embeddings (the retriever's BGE-M3 by default) for RAGAS metrics that
        compare texts by embedding (response relevancy)."""

        def __init__(self) -> None:
            super().__init__()
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, revision=revision)

        def embed_query(self, text: str) -> list[float]:
            return self._model.encode([text], normalize_embeddings=True)[0].tolist()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [row.tolist() for row in self._model.encode(texts, normalize_embeddings=True)]

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    return RemusRagasEmbeddings()


def _deepeval_llm(grouped: _GroupedJudge) -> Any:
    from deepeval.models import DeepEvalBaseLLM

    class RemusDeepEvalLLM(DeepEvalBaseLLM):
        """DeepEval custom-model interface over a Remus BaseLLM. It returns plain text; DeepEval then
        parses the JSON itself (its documented path for models without native schema support)."""

        def __init__(self) -> None:
            self.model = grouped.judge

        def load_model(self) -> Any:
            return grouped.judge

        def generate(self, prompt: str) -> str:
            return grouped.judge.generate_batch([prompt], max_new_tokens=grouped.max_new_tokens)[0]

        async def a_generate(self, prompt: str) -> str:
            return await grouped.ask(prompt)

        def get_model_name(self) -> str:
            return f"remus:{grouped.judge.config.name}"

    return RemusDeepEvalLLM()


def _run(coroutine: Any) -> Any:
    """Run a coroutine to completion on its own event loop in a worker thread, so this works both in a
    plain script and inside Jupyter (whose own loop is already running)."""
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = asyncio.run(coroutine)
        except BaseException as error:  # re-raised in the caller's thread
            result["error"] = error

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result["value"]


def build_framework_metric(
    judge: Any,
    full_name: str,
    *,
    sample_pairs: int | None = None,
    sample_seed: int = 42,
    max_new_tokens: int = 1024,
    concurrency: int = 32,
    embedding_model: str = "BAAI/bge-m3",
    embedding_revision: str | None = None,
) -> BatchMetric:
    """A batch metric (pairs -> scores, NaN where not applicable or not sampled) for
    Evaluator.register_batch_metric(full_name, ...)."""
    parsed = parse_framework_metric(full_name)
    if parsed is None:
        raise KeyError(f"Not a framework metric name: {full_name!r} (expected e.g. 'ragas:faithfulness')")
    framework, metric_name = parsed
    class_name, needs_context, needs_reference = FRAMEWORKS[framework][metric_name]

    def score_batch(pairs: list[tuple[EvaluationExample, RAGResult]]) -> list[float]:
        grouped = _GroupedJudge(judge, max_new_tokens)
        sample = sample_pair_ids([example for example, _ in pairs], sample_pairs, sample_seed)
        scores: list[float] = [math.nan] * len(pairs)
        todo = [
            index for index, (example, result) in enumerate(pairs)
            if (sample is None or example.pair_id in sample)
            and (not needs_context or result.contexts)
            and (not needs_reference or example.ground_truth_answer)
        ]
        if framework == "ragas":
            import ragas.metrics as library
            from ragas import SingleTurnSample

            metric = getattr(library, class_name)(llm=_ragas_llm(grouped))
            if metric_name == "response_relevancy":
                metric.embeddings = _ragas_embeddings(embedding_model, embedding_revision)

            async def one(index: int) -> None:
                example, result = pairs[index]
                item = SingleTurnSample(
                    user_input=example.query,
                    response=result.answer,
                    retrieved_contexts=[chunk.text for chunk in result.contexts] or None,
                    reference=example.ground_truth_answer or None,
                )
                try:
                    scores[index] = float(await metric.single_turn_ascore(item))
                except Exception as error:  # one unparseable judge reply must not stop the run
                    print(f"  Warning: {full_name} failed on {example.item_id}: {type(error).__name__}: {str(error)[:160]}; NaN.")
        else:
            import deepeval.metrics as library
            from deepeval.test_case import LLMTestCase

            model = _deepeval_llm(grouped)

            async def one(index: int) -> None:
                example, result = pairs[index]
                contexts = [chunk.text for chunk in result.contexts]
                case = LLMTestCase(
                    input=example.query,
                    actual_output=result.answer,
                    retrieval_context=contexts or None,
                    context=contexts or None,
                    expected_output=example.ground_truth_answer or None,
                )
                metric = getattr(library, class_name)(model=model, include_reason=False, async_mode=True)
                try:
                    await metric.a_measure(case, _show_indicator=False)
                    value = float(metric.score)
                    # DeepEval's hallucination score counts contradicted contexts (higher = worse); keep its
                    # direction as published and document it, rather than silently inverting it.
                    scores[index] = value
                except Exception as error:
                    print(f"  Warning: {full_name} failed on {example.item_id}: {type(error).__name__}: {str(error)[:160]}; NaN.")

        async def run_all() -> None:
            gate = asyncio.Semaphore(concurrency)

            async def guarded(index: int) -> None:
                async with gate:
                    await one(index)

            await asyncio.gather(*(guarded(index) for index in todo))

        print(f"  {full_name}: scoring {len(todo)} of {len(pairs)} items (others NaN: no evidence, no reference, or outside the sample).")
        if todo:
            _run(run_all())
        score_batch.last_raw = None
        score_batch.last_usage = None
        score_batch.total_usage = {"calls": grouped.calls, "prompt_tokens": grouped.prompt_tokens, "completion_tokens": grouped.completion_tokens}
        print(f"  {full_name}: {grouped.calls} judge calls, {grouped.prompt_tokens:,} prompt and {grouped.completion_tokens:,} completion tokens.")
        return scores

    return score_batch
