# Extending Remus

Every component is a registry entry behind a small abstract base class. Add a subclass, register it, name
it in YAML.

## A model backend

```python
from remus.models import BaseLLM, MODEL_REGISTRY

class MyServer(BaseLLM):
    def generate(self, prompt, context=None, **kwargs):
        system_prompt = self._system_prompt_for(kwargs)        # honours per-call overrides
        text = my_client.complete(system_prompt, self._full_prompt(prompt, context),
                                  max_tokens=kwargs.pop("max_new_tokens", self.config.max_tokens))
        self.last_usage = [{"prompt_tokens": ..., "completion_tokens": ...}]   # logging only
        return text

MODEL_REGISTRY["my_server"] = MyServer
```

`generate_batch` defaults to a loop over `generate`; override it when the backend can batch. The config
`type` literal in `src/remus/config.py` (`ModelType`) must list the new name. Judges use the same classes.

## A retriever

```python
from remus.retrievers import BaseRetriever, RETRIEVER_REGISTRY
from dataclasses import replace

class MyRetriever(BaseRetriever):
    def __init__(self, chunks, **kwargs):
        self.chunks = chunks
    def retrieve(self, query, top_k):
        scored = ...                                            # [(chunk, score), ...]
        return [replace(chunk, score=float(score)) for chunk, score in scored[:top_k]]

RETRIEVER_REGISTRY["my_retriever"] = MyRetriever
```

Add the name to `RetrieverConfig.type` and, if an architecture should require it, to the mapping in
`ExperimentConfig.validate_architecture_retriever_pairing`.

## An architecture

```python
from remus.pipelines import BaseRAGPipeline, RAG_ARCHITECTURE_REGISTRY

class MyPipeline(BaseRAGPipeline):
    def answer(self, query):
        started_at = time.perf_counter()
        retrieval_query = self.query_transform(query)
        chunks = self.retriever.retrieve(retrieval_query, self.top_k)
        answer = self.model.generate(self._answer_prompt(query), context=self._context(chunks))
        return self._result(query, answer, chunks, started_at, retrieval_query=retrieval_query)

RAG_ARCHITECTURE_REGISTRY["my_rag"] = MyPipeline
```

Use `_answer_prompt` (adds the Choice/Reason format), `_context` (numbered evidence blocks) and `_result`
(trace). Override `answer_batch` for GPU batching; `BasicRAGPipeline.answer_batch` is the template. Add the
name to `RAGConfig.architecture`.

## A native metric

```python
evaluator.register_metric("answer_length", lambda example, result: float(len(result.answer)))
```

and list `answer_length` in `evaluation.metrics`. For a metric scored for all items at once (a judge, a
classifier), use `register_batch_metric(name, fn)` where `fn(pairs) -> list[float]`; set `fn.last_raw` and
`fn.last_usage` if you want raw outputs stored per item.

## A judge rubric

Add one line to `JUDGE_RUBRICS` in `src/remus/evaluation.py`:

```python
JUDGE_RUBRICS["dose_safety"] = "Rate whether every stated dose, route and frequency is safe for the described patient."
```

List `dose_safety` in `evaluation.metrics`; `attach_available_judge_metrics` registers every rubric that is
both in `JUDGE_RUBRICS` and in the metric list. Add the name to `_EVIDENCE_GROUNDED_METRICS` if it must be
judged from the evidence only and scored deterministically without evidence.

## A framework metric

`RAGAS_METRICS` and `DEEPEVAL_METRICS` in `src/remus/frameworks.py` map a short name to the library class
and whether it needs evidence and a reference. Add an entry and list it as `ragas:<name>` or
`deepeval:<name>`.

## Running from Python

```python
from remus.runner import ModelCache, run_named_experiment, reevaluate_answers, compare_completed_runs

cache = ModelCache()                                  # keeps the loaded model across runs
run_named_experiment("bm25_bilingual", "configs/experiment.yaml", "configs/experiment-matrix.yaml", ".", cache=cache)
reevaluate_answers("bm25_bilingual", "configs/experiment-judge.yaml", "configs/experiment-matrix.yaml", ".",
                   answers_dir="artifacts/runs", output_dir="artifacts/runs/judge", cache=cache)
frame, summary, regressions, figure = compare_completed_runs(["artifacts/runs", "artifacts/runs/judge"])
```

The same calls work in a Jupyter notebook; `frameworks.py` runs its event loop in a worker thread so RAGAS and
DeepEval work inside Jupyter too.
