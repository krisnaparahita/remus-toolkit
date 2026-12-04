# Environment notes

Version constraints and loading details that matter on a GPU host. Nothing here changes results; these are
compatibility notes.

## Python and packages

- Python 3.9+ (the code avoids `slots=True` dataclasses and bare `X | None` in Pydantic models for that
  reason); tested here on 3.12.
- Install the PyTorch build that matches your CUDA driver first; `requirements.txt` deliberately does not
  pin torch. PyTorch 2.9 dropped Python 3.9.
- `transformers` 4.50+ and 5.x both work: `_load_pretrained` passes `dtype` or `torch_dtype` depending on
  the version. Gemma 4 and Qwen3.8 need a release that has their architectures (5.17.0 was used).
- `transformers >= 5.18` needs `huggingface-hub >= 1.31`, which needs `click >= 8.4.2`, while `deepeval`
  (3.9.9 and 4.x) requires `click < 8.4`. If you need DeepEval and a new transformers in one environment,
  pin transformers 5.17.0 / huggingface-hub 1.16.1 / click 8.3.3.
- `ragas 0.4.x` imports a module that `langchain-community` removed; stay on `ragas < 0.4` with
  `langchain-community < 0.4`. Tested: ragas 0.3.9, deepeval 3.9.9.
- A PyTorch built against NumPy 1.x breaks under NumPy 2; pin `numpy==1.26.4` on such hosts.

## Models and loading

- `device: cuda:0` rather than `auto`: on a single GPU or a MIG slice, `accelerate`'s balancing can offload
  layers to CPU although the model fits, which slows every forward pass many times. `_load_pretrained` prints
  GPU memory before and after loading and whether any module landed on `cpu`/`disk`.
- `quantization: 8bit` loads in float16 because bitsandbytes' 8-bit matmul only supports float16 and would
  otherwise cast on every call. `4bit` uses the checkpoint's own dtype.
- Left padding is set on every tokenizer; right padding corrupts batched causal generation.
- Chat templates without a system role (Mistral family, some Gemma versions) raise on a system message;
  the system prompt is then folded into the user turn, in reaction to the template's own error, not by
  model name.
- The SDPA attention kernel has an alignment bug on some sliding-window architectures (`attn_bias_ptr is
  not correctly aligned`); the model switches to eager attention and retries the call.
- `generation_batch_size`: raise it until the printed peak-memory line approaches the GPU's memory; lower
  it on a CUDA out-of-memory error. The judge has its own value.
- BGE-M3: `main` ships only `pytorch_model.bin`, which transformers 5.x refuses to `torch.load` on torch
  < 2.6. `retriever.embedding_revision: 9a0624b896d81da7492a910ffa53731274b6cf3d` (`refs/pr/130`) adds
  `model.safetensors` and is otherwise identical to `main`.
- `src/remus/torch_compat.py` adds `TransformGetItemToIndex` to a PyTorch 2.6.0a0 pre-release (NVIDIA NGC
  24.12 image) that transformers 5.x expects; it is a no-op on a complete PyTorch and without torch.
- Gated models (Llama, Gemma, MedGemma) need the terms accepted on Hugging Face and a token in the
  environment (`huggingface-cli login`); never write a token into a config or a script.

## Judge replies

- Qwen3.8's template starts a thinking block by default; `chat_template_kwargs: {enable_thinking: false}`
  turns it off so the reply is the `Score:` line.
- About 1% of replies reason before the score; `judge_model.max_tokens: 256` lets them finish. A reply
  without `Score:` is read as a bare number only if it is at most 20 characters; otherwise it is NaN and the
  raw reply is kept for `scripts/reparse_judge_scores.py`.

## Determinism

Greedy decoding (`temperature: 0.0`) on one host is reproducible run to run for the same batch
composition; batch size, GPU type and library versions can change individual outputs. Record them with
`scripts/write_run_manifest.py` after a run folder is complete.

## Jupyter

Every `remus.runner` function works in a Jupyter kernel. If two copies
of the package exist on a shared host, make sure `import remus` resolves to the checkout you mean
(`python -c "import remus; print(remus.__file__)"`).
