# Data: benchmark and corpus

Neither the benchmark nor the corpus is stored in this repository. `data/` is filled by the scripts below
and ignored by git.

## Benchmark

**[krisnaparahita/pubmed-enid-medqa-benchmark](https://github.com/krisnaparahita/pubmed-enid-medqa-benchmark)**
(CC BY-NC 4.0): 500 English–Indonesian question pairs (1,000 items), four options each, one correct, three
task types (diagnostic reasoning, triage/referral, medication/dosage), answer letters balanced 125 each.
Every pair was written from one source abstract and checked against it by a registered nurse; the repository
holds the validation report. A 21-pair sample with a DOI is on Hugging Face
(`IndoHealth-NLP/pubmed-enid-medqa-benchmark`).

```bash
python scripts/fetch_benchmark.py        # data/benchmarks/pubmed_enid/pubmed_enid_qa_500_items.csv, sha256 f189b598...
```

### Item CSV format (what `remus` reads)

| Column | Required | Meaning |
|---|---|---|
| `item_id` | yes | unique per item, e.g. `pubmed-enid-00001-en` |
| `language` | yes | `en` or `id` (nothing else is accepted) |
| `pair_id` | yes | shared by the two languages of one question |
| `task_type` | yes | free label used for grouping |
| `query` | yes | full prompt text: question, `Options:`, then `A.`–`D.` lines |
| `ground_truth_answer` | no | text of the correct option (shown to the judge as *Gold answer*) |
| `answer_index` | no | correct letter `A`–`D`; without it `answer_choice_accuracy` is NaN |
| `ground_truth_docs` | no | JSON list (or `\|`-separated) of relevant document ids; without it retrieval metrics are NaN |
| `requires_refusal` | no | `True`/`False`; drives `refusal_appropriateness` |

Any CSV with these columns works as a benchmark; `scripts/sample_benchmark.py --pairs 25` draws a seeded
subset for smoke tests.

## Corpus

The questions were written from *The PubMed Bilingual Medical Corpus (EN-ID), Volume 1* by IndoHealth-NLP:
4,996 rows, each an English summary of a PubMed Central article (`Inggris_Ringkasan`) and its Indonesian
translation (`Indonesia_Terjemahan`), both machine-written according to the publisher. It is distributed by
IndoHealth-NLP under its own terms and is not included here. A free 150-row sample (rows 1–150 of Vol. 1,
same columns) is at [IndoHealth-NLP/PubMed-Bilingual-Medical-Sample-EN-ID](https://huggingface.co/datasets/IndoHealth-NLP/PubMed-Bilingual-Medical-Sample-EN-ID);
21 of the 500 benchmark pairs have their source in it (`in_hf_sample` in the pairs file).

```bash
python scripts/prepare_pubmed_corpus.py --source PubMed_Bilingual_Medical_Corpus_EN_ID_Vol_1.csv
# -> data/corpus/en/pubmed_enid.csv and data/corpus/id/pubmed_enid.csv  (columns: document_id, text)
```

`document_id` is `pubmed-enid-<row number>` for both languages, which is the id the benchmark's
`ground_truth_docs` uses, so retrieval can be scored, and the id `source_support` uses to find the source
text of a question.

### Corpus format in general

`corpus.paths` lists files or folders per language. Accepted types: `.txt`, `.md` (one document per file),
`.pdf` (one document per page), `.csv`/`.tsv` (one document per row; every non-empty column is written as
`column: value` into the text, and `document_id`/`source_id`/`section_id`/`page_number`/`title`/`tags`
become metadata). Documents are split into `chunk_size`-character chunks with `chunk_overlap`; chunk ids
are sha256-derived from source, page, offset and text, so a rebuilt index gives the same ids.

For `source_support` the judge needs `<parent of corpus.paths.en[0]>/{en,id}/pubmed_enid.csv` with
`document_id` and `text` columns; adapt `load_source_texts` in `src/remus/evaluation.py` for a differently
named corpus.

## Bringing your own questions or corpus

1. Write items in the CSV format above; put the relevant document ids in `ground_truth_docs`.
2. Put the documents under `data/corpus/<language>/`, with the same ids in a `document_id` column.
3. Point `evaluation.dataset_path` and `corpus.paths` at them in a copy of `configs/experiment.yaml`.
4. `remus validate ...`, then a smoke run on a sample before the full matrix.

Only `en` and `id` are accepted as language codes; adding a third language means extending the `language`
checks in `corpus.py` and `evaluation.py` and the refusal markers in `refusal_appropriateness`.
