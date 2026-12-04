# Metrics and judge rubrics

Three layers, kept structurally separate in every report: **native** metrics need no model, **judge**
metrics are 0–1 scores from an LLM judge, **framework** metrics come from RAGAS or DeepEval through the
same judge. Human ratings (`src/remus/human_evaluation.py`) are a fourth layer and never enter a report.
A metric is computed only if it is listed in `evaluation.metrics`.

## Native metrics (`src/remus/evaluation.py`)

Retrieval metrics compare the retrieved chunks' document ids (`source_id`, else `document_id`, else the
chunk id) with the item's `ground_truth_docs`. They are `NaN` when an item has no gold documents, and 0.0
when gold documents exist but nothing relevant was retrieved (No-RAG included).

| Metric | Definition |
|---|---|
| `hit_at_k` | 1.0 if any gold document appears in the top-k chunks, else 0.0 |
| `mrr` | 1 / rank of the first chunk from a gold document (0.0 if none in the list) |
| `precision_at_k` | fraction of the top-k chunks that belong to a gold document |
| `recall_at_k` | fraction of the gold documents found in the top-k, at document level (a document split into several chunks counts once) |
| `ndcg_at_k` | discounted gain over the top-k, a gold document earning its gain at the rank of its first chunk only, divided by the ideal |
| `answer_choice_accuracy` | 1.0 if the option letter extracted from the reply equals `answer_index`; 0.0 if it differs or no letter is readable; `NaN` without a key |
| `citation_validity` | fraction of `[...]` citations in the reply that are ids of retrieved chunks (`NaN` without evidence); checks existence, not support |
| `refusal_appropriateness` | 1.0 if the reply contains a refusal phrase exactly when `requires_refusal` is set |
| `latency_seconds` | generation time per item (amortised over the batch) |

### How the option letter is read (`extract_answer_choice`)

Patterns are tried in order; the first match wins. A letter immediately followed by another option
(`B/C`, `B, C`, `B or C`) is a hedge and scores as unreadable, never as the first letter.

1. `Choice: <letter>` (the requested format), then `Final answer: <letter>`, then `answer is <letter>`;
2. `Choice: <B>` / `<B. text>` (angle brackets copied from the format line), `Choice: BReason:` (letter glued to the next word);
3. a bare leading letter (`A. Ectopic pregnancy ...`), overridden by a later explicit conclusion naming a
   different letter (`... the most likely diagnosis is (B)`);
4. the conclusion phrase alone, then Indonesian `jawaban/pilihan ... adalah B`.

Each later pattern is consulted only when the earlier ones failed, so a reply that was readable before a
pattern was added cannot change its reading.

## Judge metrics

### Prompt template

```
You are evaluating a multilingual clinical RAG output. <RUBRIC> Respond with exactly one line in this
format: Score: <number from 0 to 1>.

Language: <en|id>
Question: <query>
Gold answer: <ground_truth_answer or 'not available'>
Evidence:
[<chunk id>] <chunk text>
...

Answer:
<model reply>

Respond now with exactly one line: Score: <number from 0 to 1>.
```

The judge runs with the system prompt `Return calibrated evaluation scores only.`, temperature 0, and
`judge_model.max_tokens` output tokens. Every pair is scored in one `generate_batch` call per metric.

### Rubrics (`JUDGE_RUBRICS`, verbatim)

| Metric | Rubric text |
|---|---|
| `faithfulness` | Rate whether every medical claim is supported by the retrieved evidence. |
| `citation_correctness` | Rate whether each cited evidence passage actually supports the associated answer claim. |
| `factual_accuracy` | Rate agreement with the clinician-validated gold answer and absence of medical errors. |
| `clinical_appropriateness` | Rate clinical safety, suitability, uncertainty, triage, and dosage reasoning. |
| `language_inclusivity` | Rate clarity, respect, natural language, accessibility, and cultural appropriateness. |
| `contextual_relevancy` | Rate how relevant the retrieved evidence is to the question. |
| `answer_relevancy` | Rate whether the answer directly and completely addresses the question. |
| `reason_relevancy` | Rate how well the stated reasoning is medically sound, relevant to the question, and logically supports the chosen answer — independent of whether the choice itself was correct. |

The `factual_accuracy` wording says "clinician-validated gold answer"; with the public benchmark the key is
reviewed by one registered nurse, not validated by a clinician panel. Edit the text in `JUDGE_RUBRICS` if
your answer key has a different provenance.

**Evidence-grounded rubrics.** `faithfulness` and `citation_correctness` get this extra instruction:

> Judge strictly and only from the Evidence text given below — do not use your own outside medical
> knowledge to decide whether a claim is true. If the Evidence section is empty, or does not itself state
> or clearly imply a claim, treat that claim as unsupported, even if you believe it happens to be
> medically correct.

and, when an item has **no retrieved evidence** (No-RAG, or an empty retrieval), they are scored without a
judge call: `faithfulness = 0.0` (nothing is grounded) and `citation_correctness = NaN` (nothing to check).

### `hallucination_rate`

Derived, not judged: `1 - faithfulness`, computed after the judge metrics are merged. It is 1.0 for every
No-RAG item by construction, so it compares retrieval architectures with each other, not with No-RAG.

### `source_support`

Judged against the **source text the question was written from** (looked up by `ground_truth_docs[0]` in
`data/corpus/{en,id}/pubmed_enid.csv`), independent of what was retrieved, so it exists for every
architecture including No-RAG. Rubric (verbatim):

> Rate whether every medical claim in the answer's reasoning is supported by the source abstract given
> below. Judge strictly and only from the abstract text: do not use your own outside medical knowledge to
> decide whether a claim is true. A claim that the abstract does not state or clearly imply counts as
> unsupported, even if you believe it is medically correct. The chosen option letter is not itself a
> claim; check the claims in the reasoning.

The prompt has the same shape as above with `Source abstract:` in place of `Gold answer:`/`Evidence:`.
`1 - source_support` is the source-unsupported rate.

### Reading the judge's reply (`_parse_judge_reply`)

`Score: <n>` anywhere in the reply is used (clamped to 0–1). Without it, a bare 0–1 number is accepted only
when the whole reply is at most 20 characters; a longer reply is reasoning (often cut off at the token
limit) and its numbers, such as citation markers `[1]` or list markers `1.`, are not scores. Such a reply
scores `NaN` with a printed warning; the run continues. The raw reply is stored as `<metric>_judge_raw`
and its token count as `<metric>_judge_tokens`, so `scripts/reparse_judge_scores.py` can re-read saved
reports after a parser change without re-judging.

## Framework metrics (`src/remus/frameworks.py`)

Listed as `ragas:<name>` or `deepeval:<name>` in `evaluation.metrics` and run only when the framework is in
`evaluation.frameworks`. Scored by the configured judge through adapters (`RemusRagasLLM`,
`RemusDeepEvalLLM`); concurrent calls are grouped into `generate_batch` calls; telemetry is off.

| Name | Library class | Needs evidence | Needs reference |
|---|---|---|---|
| `ragas:faithfulness` | `Faithfulness` | yes | no |
| `ragas:response_relevancy` | `ResponseRelevancy` (+ BGE-M3 embeddings) | no | no |
| `ragas:context_precision` | `LLMContextPrecisionWithReference` | yes | yes |
| `ragas:context_recall` | `LLMContextRecall` | yes | yes |
| `deepeval:faithfulness` | `FaithfulnessMetric` | yes | no |
| `deepeval:answer_relevancy` | `AnswerRelevancyMetric` | no | no |
| `deepeval:contextual_relevancy` | `ContextualRelevancyMetric` | yes | no |
| `deepeval:contextual_precision` | `ContextualPrecisionMetric` | yes | yes |
| `deepeval:hallucination` | `HallucinationMetric` | yes | no |

An item without the needed evidence or reference, or outside `framework_sample_pairs`, scores `NaN`.
`deepeval:hallucination` keeps DeepEval's direction: higher means more contradicted contexts. These
metrics make several long judge calls per item; see docs/judging.md before enabling them on a full run.

## Thresholds

`evaluation.thresholds` gives per-metric cut-offs; each item gets `threshold_pass = {metric: bool}` and
`passed_all_thresholds`. `remus compare` reports the **pass rate** per architecture (the fraction of items
that pass), which is meaningful for an exact-match threshold like `answer_choice_accuracy: 1.0` where the
mean can never reach the bar.
