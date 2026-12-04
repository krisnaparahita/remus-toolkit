# Run artifacts

Every run writes immutable JSON under `experiment.output_dir`. Filenames carry a UTC timestamp, and a
collision within the same second gets a `-2`, `-3` suffix, so nothing is ever overwritten.

```text
artifacts/runs/
  20261204T101500Z-bm25_bilingual.json            final report (config, package versions, one row per item)
  answers/
    20261204T100912Z-bm25_bilingual-en.json       answers checkpoint, one per (run, language)
    20261204T101233Z-bm25_bilingual-id.json
  judge/
    20261205T090000Z-bm25_bilingual.json          re-scored report from `remus rescore`
```

`ExperimentLogger.load_runs()` reads the reports of one folder (non-recursively, so `answers/` is never
mistaken for a report); `remus compare` combines several folders.

## Answers checkpoint (`answers/*.json`)

| Field | Content |
|---|---|
| `run_id` | `<timestamp>-<run name>-<language>` |
| `created_at` | ISO 8601 UTC |
| `language` | `en` or `id` |
| `config` | the full validated config at generation time |
| `dataset_sha256` | sha256 of the benchmark CSV; checked on resume and re-score |
| `package_versions` | tracked package versions |
| `results` | one object per item: `item_id`, `query`, `answer`, `contexts` (full chunks with metadata and score), `latency_seconds`, `trace` |
| `notes` | free text |

The key is `results`, not `metrics`, so a checkpoint handed to a report reader fails loudly.

## Final report (`*.json`)

```json
{
  "run_id": "20261204T101500Z-bm25_bilingual",
  "created_at": "2026-12-04T10:15:00+00:00",
  "config": { "experiment": {...}, "model": {...}, "retriever": {...}, "rag": {...}, "corpus": {...}, "evaluation": {...} },
  "package_versions": { "torch": "...", "transformers": "...", ... },
  "metrics": [ { ...one object per item... } ],
  "notes": "..."
}
```

`config` is the complete snapshot; two reports can be diffed to see exactly what differed between runs.
For a re-scored report, `config.model` and `config.rag` are the blocks saved with the answers.

### Per-item fields

Always present:

| Field | Content |
|---|---|
| `item_id`, `pair_id`, `language`, `task_type` | from the benchmark row |
| `architecture` | from the pipeline trace |
| `query` | the question as sent (with its options) |
| `answer` | the full reply |
| `retrieved_chunk_ids`, `contexts` | ids and `{id, language, text}` of the evidence the generator saw (empty for No-RAG) |
| `latency_seconds` | amortised per-item generation time |
| `retrieval_query`, `retrieval_queries`, `subqueries`, `raw_subquery_reply`, `subquery_parse` | what was actually retrieved with; Advanced-RAG planning reply and parse mode (`strict`/`repaired`/`fallback`); `None` where not applicable |
| `tokens`, `tokens_prompt_total`, `tokens_completion_total` | per-call and total token counts |
| `threshold_pass`, `passed_all_thresholds` | per-metric pass flags for the configured thresholds (`None` if nothing was scorable) |

Present when listed in `evaluation.metrics`:

| Field | Layer |
|---|---|
| `hit_at_k`, `mrr`, `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `answer_choice_accuracy`, `citation_validity`, `refusal_appropriateness`, `latency_seconds` | native |
| `faithfulness`, `source_support`, `factual_accuracy`, `citation_correctness`, `clinical_appropriateness`, `language_inclusivity`, `contextual_relevancy`, `answer_relevancy`, `reason_relevancy` | judge (plus `<metric>_judge_raw`, `<metric>_judge_tokens`) |
| `hallucination_rate` | derived, `1 - faithfulness` |
| `ragas:*`, `deepeval:*` | framework |

`NaN` is written as JSON's non-standard `NaN` token; Python's `json.loads` reads it, strict parsers may not.

## Why a value is missing or NaN

- **Key absent from every item**: not listed in `evaluation.metrics`, or a judge metric with no judge
  configured (or the API key variable unset) when the report was written.
- **NaN on some items**: no `ground_truth_docs` (retrieval metrics), no `answer_index`
  (`answer_choice_accuracy`), no evidence (`citation_validity`, `citation_correctness`), an unreadable
  judge reply, or an item outside `framework_sample_pairs`.

## Comparison tables

`comparison_frame(runs)` flattens reports to one row per item with `run_id`, `model`, `model_revision`,
`architecture`, `retriever`, `retrieval_setting` and `dataset` (the benchmark folder name, so two benchmarks
are never averaged together). `aggregate_comparison` groups by dataset, architecture, retriever, retrieval
setting, language and task type; `threshold_regressions` gives mean and pass rate per (dataset,
architecture, metric). `remus compare ... --csv` writes the aggregate table, `--figure` the comparison plot.

`scripts/write_run_manifest.py <folder>` adds `manifest.json` with the git commit, GPU, package versions,
config and benchmark hashes, and per-run token and parse-mode counts.
