"""
Local LLM Layer — unified interface for multiple backends.

Backends
--------
* OllamaLLM        — HTTP calls to a running Ollama server
* HuggingFaceLLM   — transformers pipeline (TinyLlama, LLaMA, etc.)
* LlamaCppLLM      — llama-cpp-python (GGUF models)

All backends share the same interface:
    generate(prompt: str) -> LLMResponse
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from memory_system.config.models import BuiltContext, LLMResponse
from memory_system.config.observability import estimate_tokens, get_logger
from memory_system.config.settings import LLMBackend, LLMConfig, get_settings

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseLLM(ABC):
    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg

    @abstractmethod
    def generate(self, prompt: str) -> LLMResponse:
        ...

    def generate_from_context(
        self, context: BuiltContext, user_query: str
    ) -> LLMResponse:
        """Build prompt from context object and call generate()."""
        prompt = self._build_prompt(context, user_query)
        return self.generate(prompt)

    def generate_stream_from_context(
        self, context: BuiltContext, user_query: str
    ):
        """Build prompt and call generate_stream()."""
        prompt = self._build_prompt(context, user_query)
        return self.generate_stream(prompt)

    def generate_stream(self, prompt: str):
        """Stream generation (yields tokens)."""
        raise NotImplementedError("Streaming not supported by this backend.")

    def _build_prompt(self, context: BuiltContext, user_query: str) -> str:
        """
        Assemble prompt using chat-template format.
        Subclasses can override for model-specific templates.
        """
        parts: List[str] = []

        parts.append(f"<|system|>\n{context.system_prompt or self._cfg.system_prompt}")

        if context.context_text:
            parts.append(
                f"\n<|context|>\nThe following is relevant context from memory:\n"
                f"{context.context_text}"
            )

        for msg in context.messages:
            tag = "<|user|>" if msg.role.value == "user" else "<|assistant|>"
            parts.append(f"\n{tag}\n{msg.content}")

        parts.append(f"\n<|user|>\n{user_query}")
        parts.append("\n<|assistant|>")

        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------

class OllamaLLM(BaseLLM):
    """Generate via Ollama REST API."""

    def __init__(self, cfg: LLMConfig) -> None:
        super().__init__(cfg)
        try:
            import httpx
            self._client = httpx.Client(base_url=cfg.ollama_base_url, timeout=120.0)
        except ImportError:
            raise ImportError("Install 'httpx' for Ollama backend: pip install httpx")

        self._model = cfg.ollama_model
        logger.info(f"[OllamaLLM] Using model='{self._model}' at '{cfg.ollama_base_url}'")

    def generate(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self._cfg.temperature,
                "top_p": self._cfg.top_p,
                "num_predict": self._cfg.max_new_tokens,
            },
        }

        try:
            resp = self._client.post("/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("response", "").strip()
            prompt_tokens = data.get("prompt_eval_count", estimate_tokens(prompt))
            completion_tokens = data.get("eval_count", estimate_tokens(answer))
        except Exception as exc:
            logger.error(f"[OllamaLLM] Generation failed: {exc}")
            answer = f"[Error: {exc}]"
            prompt_tokens = estimate_tokens(prompt)
            completion_tokens = 0

        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            answer=answer,
            model_used=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
        )

    def generate_stream(self, prompt: str):
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": self._cfg.temperature,
                "top_p": self._cfg.top_p,
                "num_predict": self._cfg.max_new_tokens,
            },
        }

        try:
            import json
            with self._client.stream("POST", "/api/generate", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        data = json.loads(line)
                        yield data.get("response", "")
        except Exception as exc:
            logger.error(f"[OllamaLLM] Stream generation failed: {exc}")
            yield f"[Error: {exc}]"


# ---------------------------------------------------------------------------
# HuggingFace backend
# ---------------------------------------------------------------------------

class HuggingFaceLLM(BaseLLM):
    """Generate via HuggingFace transformers with direct model.generate (greedy-safe)."""

    def __init__(self, cfg: LLMConfig) -> None:
        super().__init__(cfg)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_kwargs: Dict[str, Any] = {"device_map": cfg.hf_device_map}
            if cfg.hf_load_in_4bit:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            elif torch.cuda.is_available():
                model_kwargs["dtype"] = torch.bfloat16

            logger.info(f"[HuggingFaceLLM] Loading '{cfg.hf_model_name}'...")
            t0 = time.perf_counter()

            self._tokenizer = AutoTokenizer.from_pretrained(cfg.hf_model_name)
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
            self._model = AutoModelForCausalLM.from_pretrained(
                cfg.hf_model_name, **model_kwargs
            )
            self._model.eval()
            self._model_name = cfg.hf_model_name

            elapsed = (time.perf_counter() - t0) * 1000
            logger.info(f"[HuggingFaceLLM] Loaded in {elapsed:.0f}ms")

        except ImportError as e:
            raise ImportError(f"Install 'transformers torch': {e}")

    def generate(
        self,
        prompt: str,
        r_token: Optional[Any] = None,
        query_token_start: int = 0,
        alpha: float = 0.0,
        layer_scope: str = "mid_late",
    ) -> LLMResponse:
        import torch
        from memory_system.llm.relevance_attention import relevance_attention_context

        start = time.perf_counter()
        prompt_tokens = estimate_tokens(prompt)
        completion_tokens = 0
        bias_ms = 0.0
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt")
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_tokens = int(inputs["input_ids"].shape[-1])

            do_sample = self._cfg.temperature > 0.0
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": self._cfg.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self._tokenizer.pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = self._cfg.temperature
                gen_kwargs["top_p"] = self._cfg.top_p

            with torch.no_grad():
                with relevance_attention_context(
                    self._model,
                    r_token=r_token,
                    query_token_start=query_token_start,
                    alpha=alpha,
                    layer_scope=layer_scope,
                ) as inj:
                    out = self._model.generate(**inputs, **gen_kwargs)
                    if inj is not None:
                        bias_ms = inj.bias_build_ms

            new_tokens = out[0][prompt_tokens:]
            completion_tokens = int(new_tokens.shape[0])
            answer = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception as exc:
            logger.error(f"[HuggingFaceLLM] Generation failed: {exc}")
            answer = f"[Error: {exc}]"

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            answer=answer,
            model_used=self._model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
            metadata={"attention_bias_ms": round(bias_ms, 2), "alpha": alpha},
        )

    def _build_prompt(self, context: BuiltContext, user_query: str) -> str:
        """Use the model's native chat template when available, else fallback."""
        if not getattr(self._tokenizer, "chat_template", None):
            return super()._build_prompt(context, user_query)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": context.system_prompt or self._cfg.system_prompt}
        ]
        for msg in context.messages:
            messages.append({"role": msg.role.value, "content": msg.content})

        if context.context_text:
            user_content = (
                f"Context:\n{context.context_text}\n\nQuestion: {user_query}"
            )
        else:
            user_content = user_query
        messages.append({"role": "user", "content": user_content})

        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


# ---------------------------------------------------------------------------
# llama-cpp-python backend
# ---------------------------------------------------------------------------

class LlamaCppLLM(BaseLLM):
    """Generate via llama-cpp-python (GGUF models)."""

    def __init__(self, cfg: LLMConfig, model_path: str) -> None:
        super().__init__(cfg)
        try:
            from llama_cpp import Llama

            logger.info(f"[LlamaCppLLM] Loading GGUF model from '{model_path}'")
            t0 = time.perf_counter()
            self._llm = Llama(model_path=model_path, n_ctx=4096, verbose=False)
            self._model_name = model_path
            elapsed = (time.perf_counter() - t0) * 1000
            logger.info(f"[LlamaCppLLM] Loaded in {elapsed:.0f}ms")

        except ImportError:
            raise ImportError("Install 'llama-cpp-python': pip install llama-cpp-python")

    def generate(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        try:
            output = self._llm(
                prompt,
                max_tokens=self._cfg.max_new_tokens,
                temperature=self._cfg.temperature,
                top_p=self._cfg.top_p,
                echo=False,
            )
            answer = output["choices"][0]["text"].strip()
        except Exception as exc:
            logger.error(f"[LlamaCppLLM] Generation failed: {exc}")
            answer = f"[Error: {exc}]"

        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            answer=answer,
            model_used=self._model_name,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(answer),
            latency_ms=round(latency_ms, 2),
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class LLMFactory:
    """Create the configured LLM backend."""

    @staticmethod
    def create(
        override_backend: Optional[LLMBackend] = None,
        model_path: Optional[str] = None,
    ) -> BaseLLM:
        cfg = get_settings().llm
        backend = override_backend or cfg.backend

        if backend == LLMBackend.OLLAMA:
            return OllamaLLM(cfg)
        elif backend == LLMBackend.HUGGINGFACE:
            return HuggingFaceLLM(cfg)
        elif backend == LLMBackend.LLAMA_CPP:
            if not model_path:
                raise ValueError("model_path required for llama_cpp backend")
            return LlamaCppLLM(cfg, model_path=model_path)
        else:
            raise ValueError(f"Unknown LLM backend: {backend}")


# Singleton (optional – not always desirable for large models)
_llm: Optional[BaseLLM] = None


def get_llm() -> BaseLLM:
    global _llm
    if _llm is None:
        _llm = LLMFactory.create()
    return _llm
