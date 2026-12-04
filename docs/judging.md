# Judging: a separate pass over saved answers

Generation and judging are two sessions. The generation config has `judge_model: null` and writes native
metrics only; its answers are checkpointed per language under `<output_dir>/answers/`. A judge config
then re-scores those answers with every rubric you list. Reasons:

- the judge (for example a 27B model in 8-bit) and the generator rarely fit on one GPU together;
- answers are generated once and can be judged again after a rubric, parser or judge change;
- a judge crash cannot lose generated answers.

## Commands

```bash
# 1. generate (judge_model: null)
remus run --config configs/experiment.yaml --matrix configs/experiment-matrix.yaml

# 2. judge every run of the matrix from the saved answers
remus rescore --config configs/experiment-judge.yaml --matrix configs/experiment-matrix.yaml \
              --answers-dir artifacts/runs --output-dir artifacts/runs/judge

# a single run, a single language, or redo one that was already judged
remus rescore ... --run bm25_bilingual --languages id --force

# the neutral No-RAG baseline has its own matrix
remus rescore --config configs/experiment-judge.yaml --matrix configs/experiment-matrix-no-rag-neutral.yaml \
              --answers-dir artifacts/runs --output-dir artifacts/runs/judge
```

`--answers-dir` may be the generation `output_dir` itself or its `answers/` folder; checkpoints are matched
on the run name and language recorded inside each file. With `--output-dir` given, a run that already has
a report there is skipped unless `--force`, so a long judging session can be stopped and resumed.

## What the judged report records

The `model` and `rag` blocks of a judged report are the ones **saved with the answers**, not those of the
judge config (whose `model` block is only a placeholder that keeps the config valid). One judge config
therefore scores the answers of every generator. The judge itself is recorded under
`config.evaluation.judge_model`, and the note says `re-evaluated from saved answers ...; no regeneration`.

The benchmark CSV is hashed when answers are saved and checked again when they are re-scored; a changed
file is refused rather than silently re-paired by item id.

## Choosing a judge

| Option | Config | Notes |
|---|---|---|
| Local, open-weight | `configs/experiment-judge.yaml`: Qwen3.8-27B, `hf_multimodal`, 8-bit, `enable_thinking: false` | about 28 GB of weights; `max_tokens: 256` so a reply that reasons first still reaches `Score:` |
| API | `configs/experiment-judge-api.yaml`: `type: openai`, `api_key_env`, optional `base_url` | works with OpenAI, vLLM, OpenRouter, Together, Groq; set the key variable before running |

A local judge is batched `generation_batch_size` prompts at a time; the peak-memory line printed after
each batch tells you whether to raise or lower it. A judge whose template starts a thinking block by
default needs `chat_template_kwargs: {enable_thinking: false}`, otherwise the reply is the thinking text.

## Cost

A rubric reply is one short line (about 5 tokens), so judging time is dominated by prompt length (the
evidence is embedded) times the number of rubrics times the number of items. Framework metrics are far
more expensive: RAGAS and DeepEval extract statements and judge each one, writing hundreds of tokens of
JSON per call, several calls per item. Time one run before enabling them, consider
`framework_sample_pairs`, and keep them in their own `--output-dir` so a crash cannot touch rubric scores.

## After a parser change

Judge replies are stored raw (`<metric>_judge_raw`). If the way a reply is read changes, re-read existing
reports without re-judging:

```bash
python scripts/reparse_judge_scores.py artifacts/runs/judge      # -> artifacts/runs/judge-reparsed
```

Originals are untouched; each changed item records `judge_reparse = {metric: {old, new}}` and each report a
summary of what changed.

## Validity

Judge scores are automated and have not been validated against clinician ratings inside this toolkit.
`src/remus/human_evaluation.py` exports a blinded rating sheet (model identities in a separate private
key) and computes inter-rater kappa and human–automated Spearman correlation, so such a validation can be
run; until it is, present judge scores as what they are.
