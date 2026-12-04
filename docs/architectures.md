# The RAG architectures

All architectures share one `BaseRAGPipeline` (`src/remus/pipelines.py`), one generator, one corpus and
one answer prompt; only the retrieval design differs. Every pipeline records a trace per item (retrieval
queries, retrieved chunk ids, token counts, parse mode) that ends up in the report.

| Config `rag.architecture` | Class | Retriever | Steps |
|---|---|---|---|
| `no_rag` | `NoRAGPipeline` | `none` | question → generator |
| `bm25_rag` | `BasicRAGPipeline` | `bm25` | query → BM25 top-k → generator with evidence |
| `dense_rag` | `BasicRAGPipeline` | `faiss` | query → BGE-M3 embedding → FAISS inner-product top-k → generator |
| `reranked_rag` | `RerankedRAGPipeline` | `hybrid` + cross-encoder | query → hybrid `candidate_k` → cross-encoder re-sort → top-k → generator |
| `advanced_rag` | `MultiHopRAGPipeline` | `hybrid` | question → generator writes `multi_hop_steps` subqueries (+ the whole question) → hybrid top-k per query → merge by score, keep `2 × top_k` → generator with a synthesis instruction |
| `agentic_rag` | `AgenticRAGPipeline` | any | generator decides whether to retrieve, then answers (experimental; not batched, not in the matrix) |

## Shared behaviour

- **Answer prompt.** `rag.answer_prompt` + a fixed format line (`Choice: <A/B/C/D>` / `Reason: ...`), plus a
  citation request when `include_citations` is on. Evidence is passed as numbered blocks `[chunk id]\ntext`,
  joined by `context_separator` and cut at `max_context_chars`.
- **Batching.** `answer_batch(queries)` retrieves per query, then generates the whole language group in
  one `generate_batch` call (local models batch on the GPU). Query translation and Advanced-RAG subquery
  planning are batched the same way. Per-item `latency_seconds` is the group's time divided evenly and is
  flagged `batched: true` in the trace.
- **Query translation.** Only for `corpus.retrieval_setting: english_only`, an Indonesian question and
  `translate_queries: true`: `LLMQueryTranslator` asks the generator to translate the search query into
  `translated_query_language`; the answer is generated from the original question. There is no separate
  translation model.
- **Token logging.** `BaseLLM.last_usage` holds the prompt and completion tokens of the latest call;
  pipelines store `tokens = {answer, translation, subquery, total}` per item.

## Advanced-RAG details

- `subquery_style: plain` (recommended): the planning prompt asks for short plain-language phrases without
  quotes, brackets or AND/OR, as a JSON array, under the neutral system prompt `You are a helpful
  assistant.` The parser strips a code fence and leading text, ignores trailing text and repairs a missing
  `]`. Each item records `subquery_parse` = `strict` | `repaired` | `fallback` (fallback = the whole question
  is the only query).
- `subquery_style: json`: the original strict variant (`json.loads`, whole question on failure).
- `include_original_query: true` adds the whole question to the retrieval queries, so a bad decomposition
  cannot lose the evidence a single query would have found.
- Retrieval results from all queries are merged by chunk id (highest score wins) and the top `2 × top_k`
  chunks are kept.

## Reranked-RAG details

`HybridRetriever` returns `candidate_k` fused candidates; `CrossEncoderReranker` scores (query, chunk)
pairs with `retriever.reranker.model` and keeps `top_k`. The default `cross-encoder/ms-marco-MiniLM-L-6-v2`
is English-trained; for Indonesian questions a multilingual reranker (for example
`BAAI/bge-reranker-v2-m3`) is a config-only change.

## Retrieval components

| `retriever.type` | Class | Notes |
|---|---|---|
| `none` | `NoRetriever` | returns nothing |
| `bm25` | `BM25Retriever` | `rank_bm25.BM25Okapi` over lowercase `\w+` tokens; no cross-language matching |
| `faiss` | `FAISSRetriever` | `sentence-transformers` encoder (BGE-M3, multilingual), normalised embeddings, exact `IndexFlatIP` |
| `hybrid` | `HybridRetriever` | BM25 + FAISS, reciprocal-rank fusion with `fusion_alpha` |

Chunks carry `document_id` / `source_id` from tabular corpora; retrieval metrics match these against the
benchmark's `ground_truth_docs`.
