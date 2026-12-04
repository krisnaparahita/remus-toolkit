# Configuration reference

Every experimental choice lives in YAML. A **base config** is one complete `ExperimentConfig`
(`src/remus/config.py`); a **matrix** is a list of named runs, each a partial `override` deep-merged onto
the base (`load_experiment_matrix` in `src/remus/experiments.py`). Relative paths are resolved from
`--project-root` (default: the current directory).

```bash
remus validate --config configs/experiment.yaml --matrix configs/experiment-matrix.yaml
```

## Validation rules

Fields are Pydantic models with `extra="forbid"`: an unknown key fails at load time. Cross-field rules:

| Rule | Why |
|---|---|
| `rag.architecture` fixes `retriever.type`: `no_rag`→`none`, `bm25_rag`→`bm25`, `dense_rag`→`faiss`, `advanced_rag`→`hybrid`, `reranked_rag`→`hybrid` | each architecture is defined by its retrieval design |
| `reranked_rag` needs `retriever.reranker.enabled: true` | the reranker is what makes it a distinct architecture |
| `hf_local` / `hf_multimodal` models and judges need a full 40-character commit `revision` and `parameter_count_billions` | pins the exact weights; the VRAM estimate needs the size |
| a matrix `override` may not change `model` | the matrix compares retrieval designs on one fixed generator |

Do not relax these to make a config load; they are part of the study design.

## `experiment`

```yaml
experiment:
  name: multilingual_medical_rag   # replaced by the matrix entry's name
  seed: 42
  output_dir: artifacts/runs       # reports here, answers checkpoints in <output_dir>/answers
  notes: "free text copied into every report"
```

`run_has_completed` recognises a finished run by `experiment.name` inside the report, so give each
generator its own `output_dir` (or rename runs) when you run several models.

## `model`

```yaml
model:
  type: hf_local                   # hf_local | hf_multimodal | openai | anthropic
  name: meta-llama/Llama-3.1-8B-Instruct
  revision: 0e9e39f249a16976918f6564b8830bc894c89659   # HF commit hash (local types only)
  parameter_count_billions: 8.030261248                # for the VRAM estimate (local types only)
  quantization: none               # none | 8bit | 4bit (bitsandbytes)
  context_length: 8192
  temperature: 0.0                 # 0 = greedy decoding
  max_tokens: 512                  # reply limit per call
  system_prompt: "..."
  device: cuda:0                   # "auto" lets accelerate place layers, which may offload to CPU on a MIG slice
  api_key_env: null                # NAME of the env var holding the key (API types); never the key itself
  base_url: null                   # OpenAI-compatible endpoint for type: openai (vLLM, OpenRouter, ...)
  generation_batch_size: 8         # prompts per GPU forward pass (local types)
  chat_template_kwargs: {}         # e.g. {enable_thinking: false} for Qwen3-family templates
```

| Type | Loads | Use for |
|---|---|---|
| `hf_local` | `AutoModelForCausalLM` + text-generation pipeline, left-padded batches | text-only checkpoints (Llama, Mistral, Med42, BioMistral) |
| `hf_multimodal` | the first of `AutoModelForImageTextToText`, `AutoModelForMultimodalLM`, `AutoModelForCausalLM` that takes the checkpoint; `model.generate` in batches | checkpoints shipped with a vision encoder, used text-only (Gemma 4, MedGemma, Qwen3.8) |
| `openai` | `openai` SDK, `base_url` optional | OpenAI, vLLM, OpenRouter, Together, Groq, any OpenAI-compatible server |
| `anthropic` | `anthropic` SDK | Claude models |

To pin a Hugging Face revision: open the model's *Files and versions* tab (or `git ls-remote
https://huggingface.co/<repo>`) and copy the 40-character commit hash, not `main`.

## `retriever`

```yaml
retriever:
  type: bm25                       # none | bm25 | faiss | hybrid
  top_k: 5                         # chunks handed to the generator
  candidate_k: 20                  # reranked_rag: candidates the cross-encoder re-sorts
  embedding_model: BAAI/bge-m3     # faiss / hybrid
  embedding_revision: 9a0624b...   # optional HF commit of the embedding model
  index_path: vector_stores/default
  fusion_alpha: 0.5                # hybrid: weight of the dense ranking in reciprocal-rank fusion
  reranker:
    enabled: false
    model: cross-encoder/ms-marco-MiniLM-L-6-v2
    top_n: 5
```

`hybrid` fetches `4 × top_k` candidates from BM25 and from the dense index, fuses them by rank
(`weight / (60 + rank)`, lexical weight `1 - fusion_alpha`, dense weight `fusion_alpha`) and keeps `top_k`.

## `rag`

```yaml
rag:
  architecture: bm25_rag           # no_rag | bm25_rag | dense_rag | advanced_rag | reranked_rag | agentic_rag
  context_separator: "\n\n---\n\n"
  max_context_chars: 24000         # the evidence block is cut here
  multi_hop_steps: 2               # advanced_rag: subqueries per question (1-5)
  subquery_style: plain            # advanced_rag: plain (tolerant parser, neutral system prompt) | json (strict)
  include_original_query: true     # advanced_rag: also retrieve with the whole question
  include_citations: true          # ask for [chunk id] citations in the Reason line
  answer_prompt: "..."             # task instruction; the Choice/Reason format line is always appended
```

Every pipeline appends the same format instruction to `answer_prompt`:
`Respond in exactly this two-line format: Choice: <A/B/C/D> / Reason: <your explanation>.` so the letter is
extractable whatever the prompt wording.

## `corpus`

```yaml
corpus:
  retrieval_setting: bilingual     # bilingual | english_only
  chunk_size: 800                  # characters
  chunk_overlap: 120
  paths:
    en: [data/corpus/en]
    id: [data/corpus/id]
  allowed_extensions: [".txt", ".md", ".pdf", ".csv", ".tsv"]
  metadata_fields: ["source", "language", "section_id", "page_number"]
  filters: {}
  translated_query_language: en
  translate_queries: true          # english_only + Indonesian question: translate the query with the generator first
```

`english_only` indexes only the `en` paths. For an Indonesian question against an English-only index the
retrieval query is translated by the generator itself (`LLMQueryTranslator`); the answer is still generated
from the original question. `translate_queries: false` is the explicit untranslated ablation.

CSV/TSV corpora: every row is one document; `document_id` (or `source_id`) becomes the id that retrieval
metrics match against `ground_truth_docs`. Hidden files and folders (for example `.ipynb_checkpoints`) are
skipped.

## `evaluation`

```yaml
evaluation:
  dataset_path: data/benchmarks/pubmed_enid/pubmed_enid_qa_500_items.csv
  frameworks: [native]             # add ragas and/or deepeval to enable their metrics
  metrics: [...]                   # names from docs/metrics-and-rubrics.md; an unlisted metric is not computed
  thresholds:
    answer_choice_accuracy: 1.0    # per-item pass flags; pass rates are reported per architecture
  fail_on_threshold: false         # true: raise after a run if any item fails a threshold
  framework_sample_pairs: null     # score framework metrics on this many fixed pairs (null = all)
  framework_sample_seed: 42
  judge_model: null                # or a block like `model` (see configs/experiment-judge.yaml)
```

`judge_model` accepts every `model` type plus `max_tokens` (one rubric reply, default 32; 256 lets a judge
that reasons first still reach its `Score:` line) and `framework_max_tokens` (RAGAS/DeepEval replies,
default 1024). With `judge_model: null` only native metrics run; judge metrics listed in `metrics` are
left unscored. For an API judge the key variable named by `api_key_env` must be set, otherwise the judge
is skipped with a printed note.

## Matrix file

```yaml
runs:
  - name: bm25_english_only_no_query_translation
    override:
      corpus: {retrieval_setting: english_only, translate_queries: false}
      retriever: {type: bm25}
      rag: {architecture: bm25_rag}
```

Add a run by copying an entry and changing only what differs. Editing an existing run's override without
renaming it leaves an older completed report in place; pass `--force` to re-run it.

## Common errors

| Message | Cause | Fix |
|---|---|---|
| `Extra inputs are not permitted` | unknown key or wrong section | check spelling and nesting |
| `hf_local model.revision must be a full 40-character Hugging Face commit hash` | `revision` missing or a branch name | copy the commit hash |
| `<architecture> requires retriever.type=<type>` | architecture and retriever do not match | set both together |
| `reranked_rag requires retriever.reranker.enabled=true` | reranker off | enable it in the override |
| `The primary experiment matrix must keep one identical model config` | `model` in an override | use a second base config |
| `Answers checkpoint ... different benchmark CSV` | the benchmark file changed after answers were saved | regenerate with `--no-resume`, or restore the file |
