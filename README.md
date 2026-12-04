# Remus: a bilingual medical RAG benchmark toolkit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24835166.svg)](https://doi.org/10.5281/zenodo.24835166)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Remus runs and scores retrieval-augmented generation (RAG) experiments for clinical multiple-choice
questions in **English and Bahasa Indonesia**. One YAML file describes an experiment: the generator
model, the retriever, the RAG architecture, the knowledge base and the metrics. A matrix file lists the
named runs that differ from it. Remus then generates answers, checkpoints them, scores them with native
metrics and, in a separate pass, with an LLM judge, and writes one JSON report per run.

This repository holds the framework only: no model outputs, scores or results.

> **Research software, not a clinical tool.** Nothing here may be used for patient care. Judge scores are
> automated signals, not clinician validation.

## What is in the box

| Part | Where | What it does |
|---|---|---|
| Config schema | `src/remus/config.py` | Typed, validated experiment config (`extra="forbid"`); cross-field rules encode the study design |
| Corpus ingestion | `src/remus/corpus.py` | Loads TXT/MD/PDF/CSV/TSV per language, chunks with stable ids and provenance |
| Models | `src/remus/models.py` | `hf_local`, `hf_multimodal` (local Hugging Face, batched, quantizable), `openai` (any OpenAI-compatible endpoint), `anthropic` |
| Retrievers | `src/remus/retrievers.py` | BM25, dense (BGE-M3 + FAISS), hybrid (rank fusion), cross-encoder reranker |
| Architectures | `src/remus/pipelines.py` | No-RAG, BM25-RAG, Dense-RAG, Reranked-RAG, Advanced-RAG (and an experimental agentic loop) |
| Native metrics | `src/remus/evaluation.py` | Retrieval (hit@k, MRR, precision, recall, nDCG), answer-letter accuracy, citation validity, refusal check |
| LLM-judge rubrics | `src/remus/evaluation.py` | Faithfulness, source support and seven more 0–1 rubrics, each a transparent one-line prompt |
| Framework adapters | `src/remus/frameworks.py` | RAGAS and DeepEval metrics scored by the same judge, opt-in |
| Human study tools | `src/remus/human_evaluation.py` | Blinded rating-sheet export, inter-rater kappa, human–automated agreement |
| Run logging | `src/remus/experiments.py` | Immutable per-run JSON, answers checkpoints, matrix expansion, comparison tables |
| Orchestration | `src/remus/runner.py`, `src/remus/cli.py` | Run, resume, re-score and compare from the command line |

## Quick start

```bash
git clone <this repo> remus-toolkit && cd remus-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core package + tests (CPU only, no model downloads)
pytest                             # 44 tests with a fake model: pipelines, checkpoints, scoring, CLI

# For real runs: install the PyTorch build that matches your GPU/CUDA first, then
pip install -r requirements.txt    # transformers, sentence-transformers, faiss, ragas, deepeval, ...
```

### 1. Get the benchmark and the corpus

```bash
python scripts/fetch_benchmark.py                                   # 500 EN-ID pairs, sha256-checked
python scripts/prepare_pubmed_corpus.py --source <corpus CSV>       # -> data/corpus/{en,id}/pubmed_enid.csv
```

The **benchmark** is public: [krisnaparahita/pubmed-enid-medqa-benchmark](https://github.com/krisnaparahita/pubmed-enid-medqa-benchmark)
(CC BY-NC 4.0; 500 question pairs = 1,000 items, each tied to its source abstract and reviewed by a
registered nurse). The **corpus** the questions were written from is *The PubMed Bilingual Medical Corpus
(EN-ID), Volume 1* by IndoHealth-NLP, which is not redistributed here; a free 150-row sample is on
[Hugging Face](https://huggingface.co/datasets/IndoHealth-NLP/PubMed-Bilingual-Medical-Sample-EN-ID).
See [docs/data.md](docs/data.md) for formats and how to plug in your own corpus or questions.

### 2. Check the config and the machine

```bash
remus validate --config configs/experiment.yaml --matrix configs/experiment-matrix.yaml
remus env --config configs/experiment.yaml       # GPU, CUDA, packages, VRAM estimate for the model
```

### 3. Generate (one model, eleven runs, resumable)

```bash
remus run --config configs/experiment.yaml --matrix configs/experiment-matrix.yaml
remus run --config configs/experiment.yaml --matrix configs/experiment-matrix.yaml --run bm25_bilingual
remus status --config configs/experiment.yaml --matrix configs/experiment-matrix.yaml
```

Each run writes `artifacts/runs/answers/<time>-<run>-<lang>.json` right after generating a language, and
`artifacts/runs/<time>-<run>.json` after scoring. A crashed run resumes from its checkpoints; a completed
run is skipped unless `--force`.

### 4. Judge (a separate pass over the saved answers)

```bash
remus rescore --config configs/experiment-judge.yaml --matrix configs/experiment-matrix.yaml \
              --answers-dir artifacts/runs --output-dir artifacts/runs/judge
```

Nothing is regenerated. The judge config lists every rubric; delete a line to skip one. The report
records the model and RAG settings saved with the answers, so one judge config scores every generator.
An API judge works the same way (`configs/experiment-judge-api.yaml`). See [docs/judging.md](docs/judging.md).

### 5. Compare

```bash
remus compare artifacts/runs artifacts/runs/judge --thresholds-from configs/experiment.yaml \
              --csv summary.csv --figure comparison.png
```

## The experiment matrix

`configs/experiment-matrix.yaml` holds the eleven runs of the study design: a No-RAG baseline and four
architectures under three knowledge-base settings.

| Architecture | Retriever | `english_only` (translated queries) | `english_only`, untranslated | `bilingual` |
|---|---|---|---|---|
| No-RAG | none | – | – | `no_rag_baseline` |
| BM25-RAG | `bm25` | `bm25_english_only` | `bm25_english_only_no_query_translation` | `bm25_bilingual` |
| Dense-RAG | `faiss` (BGE-M3) | `dense_english_only` | `dense_english_only_no_query_translation` | `dense_bilingual` |
| Advanced-RAG | `hybrid` | `advanced_english_only` | `advanced_english_only_no_query_translation` | `advanced_bilingual` |
| Reranked-RAG | `hybrid` + cross-encoder | – | – | `reranked_bilingual` |

A second No-RAG baseline with a neutral prompt (`configs/experiment-no-rag-neutral.yaml`) separates the
effect of retrieval from the effect of an evidence-oriented prompt on a model that has no evidence.
To compare generators, copy `configs/experiment.yaml`, swap the `model` block (pinned alternatives are
listed in the file) and point `experiment.output_dir` at a new folder; a matrix entry may not change the
model. [docs/architectures.md](docs/architectures.md) describes how each pipeline works.

## Metrics and rubrics

Three layers that are never merged into one score:

- **Native** (no judge): `hit_at_k`, `mrr`, `precision_at_k`, `recall_at_k`, `ndcg_at_k` against the
  question's source document; `answer_choice_accuracy` (the extracted option letter vs the key);
  `citation_validity`; `refusal_appropriateness`; `latency_seconds`.
- **LLM judge** (0–1, one `Score:` line per item): `faithfulness` to the retrieved evidence
  (`hallucination_rate = 1 - faithfulness`), `source_support` against the question's source text, and the
  supplementary rubrics `factual_accuracy`, `citation_correctness`, `clinical_appropriateness`,
  `language_inclusivity`, `contextual_relevancy`, `answer_relevancy`, `reason_relevancy`. The judge's raw
  reply and token count are stored per item.
- **Framework** (opt-in): `ragas:*` and `deepeval:*` metrics scored by the same judge.

Every rubric text and prompt template is in [docs/metrics-and-rubrics.md](docs/metrics-and-rubrics.md);
the report format in [docs/run-artifacts.md](docs/run-artifacts.md).

## Configuration

Everything an experiment does is in YAML, validated at load time; a typo or an incompatible combination
(for example `dense_rag` with a `bm25` retriever, or a local model without a pinned 40-character commit)
fails before anything is downloaded. Field-by-field reference: [docs/configuration.md](docs/configuration.md).

## Repository layout

```text
configs/            base configs (generation, neutral No-RAG, judge, API judge) and the two matrices
src/remus/          the package (see table above)
scripts/            fetch_benchmark, prepare_pubmed_corpus, sample_benchmark, write_run_manifest, reparse_judge_scores
tests/              pytest suite with a fake model; runs in seconds on a CPU
docs/               configuration, architectures, metrics and rubrics, judging, run artifacts, data, extending, environment notes
data/               corpus/{en,id} and benchmarks/ are filled by the scripts and ignored by git
artifacts/          run reports and answers checkpoints (ignored by git)
```

## Environment

Local models need a CUDA-enabled PyTorch build installed before `requirements.txt`.
[docs/environment-notes.md](docs/environment-notes.md) lists version constraints and loading details worth
knowing before a GPU run (transformers 4.x vs 5.x, a safetensors revision of BGE-M3, quantization, batch
sizes, judge reply limits).

## Extending

Add a model by subclassing `BaseLLM` and registering it in `MODEL_REGISTRY`; a retriever via
`BaseRetriever` and `RETRIEVER_REGISTRY`; an architecture via `BaseRAGPipeline` and
`RAG_ARCHITECTURE_REGISTRY`; a native metric with `Evaluator.register_metric`; a judge rubric by adding one
line to `JUDGE_RUBRICS`. [docs/extending.md](docs/extending.md) has worked examples.

## License and citation

The code is released under the **Apache License 2.0** (see `LICENSE` and `NOTICE`). Data and models are
licensed separately and are not redistributed here: the benchmark is CC BY-NC 4.0 (see its repository),
the corpus has its own terms from IndoHealth-NLP, and model weights follow their Hugging Face licenses
(Llama, Gemma and MedGemma require accepting terms).

To cite the toolkit, use `CITATION.cff` (GitHub's "Cite this repository" button) or the Zenodo DOI:
`10.5281/zenodo.24835166` resolves to the latest archived release, `10.5281/zenodo.24835167` to v1.0.0.
Cite the benchmark separately from its own repository.
