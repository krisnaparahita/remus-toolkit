"""Pluggable cloud and local language-model backends."""

from __future__ import annotations

import os
import time
import warnings
from abc import ABC, abstractmethod
from typing import Any

from .config import ModelConfig

# transformers' Pipeline.__call__ warns once its call_count exceeds 10,
# based purely on call frequency -- it has no concept of batch size, so it
# can't distinguish "10 sequential single-item calls" from "10 calls each
# batching 300 items." HFLocalModel.generate_batch always passes a list to
# self.generator, never a scalar, so every call is already correctly
# batched. Because this repo also caches and reuses one HFLocalModel (and
# therefore one Pipeline object, with its call_count) across every run in a
# matrix session (see runner.ModelCache), that counter
# accumulates across runs and eventually crosses the threshold even though
# no call has ever been sequential -- a false positive from the counter's
# own limitation, not a regression.
warnings.filterwarnings(
    "ignore", message=".*using the pipelines sequentially on GPU.*", category=UserWarning
)


class BaseLLM(ABC):
    def __init__(self, config: ModelConfig):
        self.config = config
        # Token counts of the MOST RECENT generate()/generate_batch() call, one
        # {"prompt_tokens", "completion_tokens"} dict per prompt (empty before the first
        # call). Logging only: it never influences generation. Pipelines read it right
        # after each call and store it in the result trace.
        self.last_usage: list[dict[str, int]] = []

    def _system_prompt_for(self, kwargs: dict[str, Any]) -> str:
        """Pop an optional per-call `system_prompt` override (used by the plain Advanced-RAG
        subquery call); otherwise the configured system prompt applies."""
        override = kwargs.pop("system_prompt", None)
        return override if override is not None else self.config.system_prompt

    @abstractmethod
    def generate(self, prompt: str, context: str | None = None, **kwargs: Any) -> str:
        raise NotImplementedError

    def tokenize(self, text: str) -> list[int] | list[str]:
        return text.split()

    def _full_prompt(self, prompt: str, context: str | None) -> str:
        return f"Evidence:\n{context}\n\nQuestion:\n{prompt}" if context else prompt

    def generate_batch(
        self, prompts: list[str], contexts: list[str | None] | None = None, **kwargs: Any
    ) -> list[str]:
        """Default: sequential fallback for IO-bound remote APIs.

        HFLocalModel overrides this with a real batched GPU call; cloud backends
        have no GPU-parallelism benefit from batching, only per-request latency,
        so looping over `generate` keeps their behavior unchanged.

        This path is genuinely sequential (no local GPU pipeline involved), so
        it prints real incremental progress, throttled to about ten updates
        regardless of how many prompts there are.
        """
        resolved_contexts = contexts or [None] * len(prompts)
        total = len(prompts)
        print_every = max(1, total // 10)
        results = []
        usage: list[dict[str, int]] = []
        for index, (prompt, context) in enumerate(zip(prompts, resolved_contexts), start=1):
            results.append(self.generate(prompt, context=context, **kwargs))
            usage.extend(self.last_usage[:1])
            if index % print_every == 0 or index == total:
                print(f"  ...{index}/{total} generated")
        self.last_usage = usage
        return results


class OpenAIModel(BaseLLM):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        from openai import OpenAI

        api_key = os.environ.get(config.api_key_env or "OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(f"Missing API key environment variable: {config.api_key_env or 'OPENAI_API_KEY'}")
        self.client = OpenAI(api_key=api_key, base_url=config.base_url or None)

    def generate(self, prompt: str, context: str | None = None, **kwargs: Any) -> str:
        system_prompt = self._system_prompt_for(kwargs)
        max_tokens = kwargs.pop("max_new_tokens", self.config.max_tokens)
        extra_body = {"chat_template_kwargs": self.config.chat_template_kwargs} if self.config.chat_template_kwargs else None
        response = self.client.chat.completions.create(
            model=self.config.name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": self._full_prompt(prompt, context)},
            ],
            temperature=self.config.temperature,
            max_tokens=max_tokens,
            **({"extra_body": extra_body} if extra_body else {}),
            **kwargs,
        )
        usage = getattr(response, "usage", None)
        self.last_usage = [{
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }]
        return response.choices[0].message.content or ""


class AnthropicModel(BaseLLM):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        from anthropic import Anthropic

        api_key = os.environ.get(config.api_key_env or "ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(f"Missing API key environment variable: {config.api_key_env or 'ANTHROPIC_API_KEY'}")
        self.client = Anthropic(api_key=api_key, base_url=config.base_url or None)

    def generate(self, prompt: str, context: str | None = None, **kwargs: Any) -> str:
        system_prompt = self._system_prompt_for(kwargs)
        max_tokens = kwargs.pop("max_new_tokens", self.config.max_tokens)
        response = self.client.messages.create(
            model=self.config.name,
            system=system_prompt,
            messages=[{"role": "user", "content": self._full_prompt(prompt, context)}],
            temperature=self.config.temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        usage = getattr(response, "usage", None)
        self.last_usage = [{
            "prompt_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        }]
        return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")


def _load_pretrained(model_class: Any, config: ModelConfig) -> Any:
    """Load a Hugging Face checkpoint with the configured quantization, device and revision, and print
    GPU memory before/after plus whether any module was offloaded off the GPU. Shared by the text
    backend (AutoModelForCausalLM) and the multimodal backend (its multimodal model class)."""
    import torch
    from transformers import BitsAndBytesConfig

    quantization_config = None
    # bitsandbytes' 8-bit MatMul8bitLt only supports float16 internally (not
    # bfloat16) and silently casts on every forward pass if given bf16 weights,
    # printing "inputs will be cast from torch.bfloat16 to float16" each time.
    # Loading directly in float16 for 8bit avoids that redundant implicit cast;
    # "auto" (bf16 for most modern checkpoints) is fine for none/4bit, since
    # 4-bit's NF4 path has its own compute-dtype handling and doesn't hit this.
    torch_dtype: Any = "auto"
    if config.quantization == "8bit":
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        torch_dtype = torch.float16
    elif config.quantization == "4bit":
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)

    gpu_available = torch.cuda.is_available()
    if gpu_available:
        free_before, total = torch.cuda.mem_get_info(0)
        print(
            f"  GPU memory before loading '{config.name}': "
            f"{(total - free_before) / 1024**3:.1f}/{total / 1024**3:.1f} GB used "
            f"({free_before / 1024**3:.1f} GB free)."
        )
    # transformers renamed `torch_dtype` to `dtype` (4.56); v5 still accepts the old name with a warning.
    import transformers

    major, minor = (int(part) for part in transformers.__version__.split(".")[:2])
    dtype_keyword = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    model = model_class.from_pretrained(
        config.name,
        revision=config.revision,
        device_map=config.device,
        **{dtype_keyword: torch_dtype},
        quantization_config=quantization_config,
        # sdpa is a drop-in, no-accuracy-impact speedup over transformers'
        # default "eager" attention path on modern PyTorch.
        attn_implementation="sdpa",
    )
    if gpu_available:
        free_after, total = torch.cuda.mem_get_info(0)
        print(
            f"  GPU memory after loading '{config.name}': "
            f"{(total - free_after) / 1024**3:.1f}/{total / 1024**3:.1f} GB used "
            f"({free_after / 1024**3:.1f} GB free)."
        )
        # hf_device_map is the definitive offload signal -- it records where
        # accelerate actually put every module, independent of whatever
        # warning text transformers may or may not print.
        device_map = getattr(model, "hf_device_map", None)
        if device_map:
            offloaded = [name for name, device in device_map.items() if str(device) in ("cpu", "disk")]
            if offloaded:
                sample = offloaded[:5]
                suffix = "..." if len(offloaded) > 5 else ""
                print(
                    f"  WARNING: {len(offloaded)}/{len(device_map)} modules offloaded "
                    f"off-GPU (cpu/disk): {sample}{suffix}"
                )
            else:
                print(f"  All {len(device_map)} modules placed on GPU (no cpu/disk offload).")
    # Some checkpoints (Llama 3/3.1: 4096) ship a max_length in generation_config.json. Every call here
    # passes max_new_tokens, which takes precedence, but transformers warns on every generate() call that
    # both are set. Clearing the unused max_length removes that inconsistency; output is unchanged.
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.max_length = None
    return model


class HFLocalModel(BaseLLM):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        self.tokenizer = AutoTokenizer.from_pretrained(config.name, revision=config.revision)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left padding is required for correct batched generation with decoder-only
        # models: right-padding would insert pad tokens before the content the model
        # is supposed to continue from, corrupting every padded sequence in the batch.
        self.tokenizer.padding_side = "left"
        model = _load_pretrained(AutoModelForCausalLM, config)
        # Passing batch_size here (and later calling self.generator with a list
        # input) makes transformers batch prompts through one forward pass via its
        # internal DataLoader, instead of one GPU call per prompt — this is what
        # avoids the "using the pipelines sequentially on GPU" warning.
        self.generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            batch_size=config.generation_batch_size,
        )
        # The transformers 5.x pipeline keeps its own generation_config and fills in the global default
        # max_length (20), so every call would warn that max_length and max_new_tokens are both set.
        # max_new_tokens is always passed and takes precedence; clearing max_length changes no output.
        pipeline_generation_config = getattr(self.generator, "generation_config", None)
        if pipeline_generation_config is not None:
            pipeline_generation_config.max_length = None

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def _count_usage(self, rendered: list[str], generated: list[str]) -> list[dict[str, int]]:
        """Prompt tokens of the rendered chat text (special tokens already in the template are
        counted as they are) and completion tokens of the generated text, both by this model's
        own tokenizer. The completion count re-tokenizes the returned text, so it excludes the
        end-of-sequence token and can differ from the generated ids by a token or two."""
        return [
            {
                "prompt_tokens": len(self.tokenizer(text, add_special_tokens=False).input_ids),
                "completion_tokens": len(self.tokenizer(out, add_special_tokens=False).input_ids),
            }
            for text, out in zip(rendered, generated)
        ]

    def _render(self, prompt: str, context: str | None, system_prompt: str | None = None) -> str:
        user_content = self._full_prompt(prompt, context)
        system_prompt = system_prompt if system_prompt is not None else self.config.system_prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        from jinja2.exceptions import TemplateError

        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **self.config.chat_template_kwargs
            )
        except TemplateError:
            # Some chat templates (Mistral-family, e.g. BioMistral-7B; some Gemma versions)
            # enforce strict user/assistant alternation with no separate system
            # role at all, and raise here rather than accept a leading system
            # message. Fold the system prompt into the user turn instead of
            # failing the run -- this reacts to the actual template rejection
            # rather than special-casing specific model names, so it covers any
            # future model with the same constraint.
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_content}"}]
            return self.tokenizer.apply_chat_template(
                merged, tokenize=False, add_generation_prompt=True, **self.config.chat_template_kwargs
            )

    def _generation_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        do_sample = self.config.temperature > 0
        result: dict[str, Any] = {
            "max_new_tokens": self.config.max_tokens,
            "do_sample": do_sample,
            "return_full_text": False,
        }
        if do_sample:
            result["temperature"] = self.config.temperature
        else:
            # Every checkpoint ships its own default generation_config.json with
            # baked-in sampling params (top_p/top_k). Those are inert once
            # do_sample=False (greedy decoding ignores them entirely), but
            # transformers still warns on every call that they're set alongside
            # do_sample=False. Explicitly clearing them here — rather than just
            # suppressing the warning text — removes the actual inconsistency
            # instead of muting a message about it.
            result["temperature"] = None
            result["top_p"] = None
            result["top_k"] = None
        result.update(kwargs)
        return result

    # PyTorch's fused/memory-efficient SDPA kernel has a known alignment bug
    # triggered by non-standard attention-mask shapes -- confirmed for Gemma3's
    # interleaved local/global sliding-window layers, and previously reported
    # for Mistral's sliding window too (e.g. BioMistral-7B). It isn't specific
    # to one model family; it's any architecture whose attention mask shape
    # trips this particular kernel path. _call_generator reacts to the actual
    # error signature rather than special-casing model names, so any future
    # architecture with the same kernel incompatibility is covered too.
    _SDPA_ALIGNMENT_ERROR_SIGNATURE = "attn_bias_ptr is not correctly aligned"

    def _call_generator(self, rendered: Any, **generation_kwargs: Any) -> Any:
        try:
            return self.generator(rendered, **generation_kwargs)
        except RuntimeError as error:
            already_eager = self.generator.model.config._attn_implementation == "eager"
            if already_eager or self._SDPA_ALIGNMENT_ERROR_SIGNATURE not in str(error):
                raise
            # Eager attention is always numerically correct, just slower --
            # switching it on the already-loaded model in place (no reload of
            # weights needed) and retrying this one call.
            print(
                f"  WARNING: SDPA attention hit a known alignment bug for '{self.config.name}'; "
                "retrying with eager attention."
            )
            self.generator.model.config._attn_implementation = "eager"
            return self.generator(rendered, **generation_kwargs)

    def _render_for(self, prompt: str, context: str | None, system_prompt: str | None) -> str:
        # Called without the third argument when no override is given, so code that replaces
        # `_render` with a two-argument function (the probe scripts do) keeps working.
        return self._render(prompt, context) if system_prompt is None else self._render(prompt, context, system_prompt)

    def generate(self, prompt: str, context: str | None = None, **kwargs: Any) -> str:
        system_prompt = kwargs.pop("system_prompt", None)
        rendered = self._render_for(prompt, context, system_prompt)
        outputs = self._call_generator(rendered, **self._generation_kwargs(**kwargs))
        text = outputs[0]["generated_text"]
        self.last_usage = self._count_usage([rendered], [text])
        return text

    def generate_batch(
        self, prompts: list[str], contexts: list[str | None] | None = None, **kwargs: Any
    ) -> list[str]:
        resolved_contexts = contexts or [None] * len(prompts)
        system_prompt = kwargs.pop("system_prompt", None)
        rendered = [self._render_for(prompt, context, system_prompt) for prompt, context in zip(prompts, resolved_contexts)]
        # A single call with a list input, rather than one call per prompt, is the
        # "use a dataset" fix transformers recommends: the pipeline internally
        # chunks `rendered` into batches of `generation_batch_size` on the GPU.
        # Deliberately not chunked manually here even for progress-printing
        # purposes: transformers' sequential-pipeline warning triggers off the
        # number of Pipeline.__call__ invocations regardless of list vs scalar
        # input, so splitting this into several smaller calls would reintroduce
        # the exact warning this single-call pattern avoids.
        print(f"  Generating {len(rendered)} answers on GPU (batch_size={self.config.generation_batch_size})...")
        import torch

        gpu_available = torch.cuda.is_available()
        if gpu_available:
            torch.cuda.reset_peak_memory_stats()
        started_at = time.perf_counter()
        outputs = self._call_generator(rendered, **self._generation_kwargs(**kwargs))
        elapsed = time.perf_counter() - started_at
        print(f"  Done: {len(rendered)} answers generated in {elapsed:.1f}s.")
        if gpu_available:
            _, total = torch.cuda.mem_get_info(0)
            print(f"  Peak GPU memory reserved during generation: {torch.cuda.max_memory_reserved() / 1024**3:.1f}/{total / 1024**3:.1f} GB.")
        generated = [item[0]["generated_text"] for item in outputs]
        self.last_usage = self._count_usage(rendered, generated)
        return generated


class HFMultimodalModel(HFLocalModel):
    """A Hugging Face checkpoint published with a vision encoder (Gemma 4, MedGemma, Qwen3.8, ...), used with
    text-only prompts. It loads the checkpoint's multimodal model class and processor (the model cards
    document these, not AutoModelForCausalLM), renders the chat template through the processor, and
    generates in left-padded batches of `generation_batch_size` with model.generate -- the text-generation
    pipeline is not used, since it does not take these model classes. Everything else (system-prompt
    folding, per-call system_prompt, chat_template_kwargs, token usage, the SDPA fallback) matches
    HFLocalModel."""

    # Tried in order; the first class the installed transformers provides and that loads the checkpoint wins.
    _MODEL_CLASS_NAMES = ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForCausalLM")

    def __init__(self, config: ModelConfig):  # noqa: D401 -- deliberately not calling HFLocalModel.__init__
        BaseLLM.__init__(self, config)
        import transformers
        from transformers import AutoProcessor, AutoTokenizer

        # Text-only use needs the tokenizer and its chat template (checked on Gemma 4 E2B and Qwen3.8-27B: both
        # render system + user turns, and Qwen3.8 honours enable_thinking=False). The processor is loaded only
        # as a fallback for a checkpoint whose tokenizer has no chat template.
        self.tokenizer = AutoTokenizer.from_pretrained(config.name, revision=config.revision)
        self.processor = None
        if not getattr(self.tokenizer, "chat_template", None):
            try:
                self.processor = AutoProcessor.from_pretrained(config.name, revision=config.revision)
            except Exception as error:  # noqa: BLE001 -- report and continue with the tokenizer
                print(f"  Processor for {config.name} not loaded ({type(error).__name__}); using the tokenizer only.")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # required for batched decoder-only generation, as in HFLocalModel

        errors = []
        self.model = None
        for class_name in self._MODEL_CLASS_NAMES:
            model_class = getattr(transformers, class_name, None)
            if model_class is None:
                continue
            try:
                self.model = _load_pretrained(model_class, config)
                self.model_class_name = class_name
                break
            except (ValueError, KeyError, TypeError) as error:  # this class does not take the checkpoint
                errors.append(f"{class_name}: {error}")
        if self.model is None:
            raise ValueError(f"Could not load {config.name} with any of {self._MODEL_CLASS_NAMES}: {errors}")
        print(f"  Loaded with {self.model_class_name}.")
        self.model.eval()

    def _apply_template(self, messages: list[dict[str, str]]) -> str:
        kwargs = dict(tokenize=False, add_generation_prompt=True, **self.config.chat_template_kwargs)
        if getattr(self.tokenizer, "chat_template", None) or self.processor is None:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        # Multimodal processors expect content as a list of typed parts.
        structured = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        return self.processor.apply_chat_template(structured, **kwargs)

    def _render(self, prompt: str, context: str | None, system_prompt: str | None = None) -> str:
        user_content = self._full_prompt(prompt, context)
        system_prompt = system_prompt if system_prompt is not None else self.config.system_prompt
        from jinja2.exceptions import TemplateError

        try:
            return self._apply_template([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ])
        except TemplateError:
            # Same fold as HFLocalModel for templates without a system role.
            return self._apply_template([{"role": "user", "content": f"{system_prompt}\n\n{user_content}"}])

    def _generate_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        result = self._generation_kwargs(**kwargs)
        result.pop("return_full_text", None)  # pipeline-only argument
        result["pad_token_id"] = self.tokenizer.pad_token_id
        return {key: value for key, value in result.items() if value is not None or key in ("temperature", "top_p", "top_k")}

    def _generate_chunk(self, rendered: list[str], generation_kwargs: dict[str, Any]) -> list[str]:
        import torch

        inputs = self.tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
        device = getattr(self.model, "device", None) or next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            try:
                output = self.model.generate(**inputs, **generation_kwargs)
            except RuntimeError as error:
                config = self.model.config
                if getattr(config, "_attn_implementation", None) == "eager" or self._SDPA_ALIGNMENT_ERROR_SIGNATURE not in str(error):
                    raise
                print(f"  WARNING: SDPA attention hit a known alignment bug for '{self.config.name}'; retrying with eager attention.")
                config._attn_implementation = "eager"
                output = self.model.generate(**inputs, **generation_kwargs)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

    def generate(self, prompt: str, context: str | None = None, **kwargs: Any) -> str:
        return self.generate_batch([prompt], [context], **kwargs)[0]

    def generate_batch(
        self, prompts: list[str], contexts: list[str | None] | None = None, **kwargs: Any
    ) -> list[str]:
        import torch

        resolved_contexts = contexts or [None] * len(prompts)
        system_prompt = kwargs.pop("system_prompt", None)
        rendered = [self._render_for(prompt, context, system_prompt) for prompt, context in zip(prompts, resolved_contexts)]
        generation_kwargs = self._generate_kwargs(**kwargs)
        size = self.config.generation_batch_size
        print(f"  Generating {len(rendered)} answers on GPU (batch_size={size}, {self.model_class_name})...")
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            torch.cuda.reset_peak_memory_stats()
        started_at = time.perf_counter()
        generated: list[str] = []
        for start in range(0, len(rendered), size):
            generated += self._generate_chunk(rendered[start:start + size], generation_kwargs)
        print(f"  Done: {len(rendered)} answers generated in {time.perf_counter() - started_at:.1f}s.")
        if gpu_available:
            _, total = torch.cuda.mem_get_info(0)
            print(f"  Peak GPU memory reserved during generation: {torch.cuda.max_memory_reserved() / 1024**3:.1f}/{total / 1024**3:.1f} GB.")
        self.last_usage = self._count_usage(rendered, generated)
        return generated


MODEL_REGISTRY: dict[str, type[BaseLLM]] = {
    "openai": OpenAIModel,
    "anthropic": AnthropicModel,
    "hf_local": HFLocalModel,
    "hf_multimodal": HFMultimodalModel,
}


def build_model(config: ModelConfig) -> BaseLLM:
    return MODEL_REGISTRY[config.type](config)
