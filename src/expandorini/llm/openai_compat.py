"""OpenAI-compatible backend: OpenAI, Azure, vLLM, Ollama — any chat-completions endpoint."""

from __future__ import annotations

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from expandorini.config import DEFAULT_RETRIES, DEFAULT_TIMEOUT_SECONDS
from expandorini.llm.base import ChatResult, LLMError, Usage

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAIClient:
    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        retries: int = DEFAULT_RETRIES,
        max_workers: int = 1,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised via extras
            raise LLMError('the "openai" backbone needs the openai extra: uv pip install "expandorini[openai]"') from exc
        base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        api_key = api_key or os.getenv("OPENAI_API_KEY") or ("EMPTY" if base_url else None)
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_seconds)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.retries = max(0, int(retries))
        self.max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self.usage_totals: dict[str, float] = {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        bust_cache: bool = False,
    ) -> ChatResult:
        del bust_cache
        response, elapsed = self._create_with_retries(
            messages, n=1, temperature=temperature, max_tokens=max_tokens, seed=seed
        )
        return self._to_results(response, elapsed, expected=1)[0]

    def complete_n(
        self,
        messages: list[dict[str, str]],
        n: int,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> list[ChatResult]:
        n = max(1, int(n))
        seed = self.seed if seed is None else seed
        if n == 1:
            return [self.complete(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)]
        try:
            response, elapsed = self._create_with_retries(
                messages, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed
            )
            return self._to_results(response, elapsed, expected=n)
        except LLMError as exc:
            if not self._looks_like_n_rejection(exc):
                raise

        def one(_i: int) -> ChatResult:
            draw_seed = None if seed is None else seed + _i
            return self.complete(
                messages, temperature=temperature, max_tokens=max_tokens, seed=draw_seed
            )

        if self.max_workers > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, n)) as pool:
                return list(pool.map(one, range(n)))
        return [one(i) for i in range(n)]

    def _create_with_retries(self, messages, *, n, temperature, max_tokens, seed) -> tuple[Any, float]:
        temp = self.temperature if temperature is None else temperature
        seed = self.seed if seed is None else seed
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if n > 1:
            kwargs["n"] = n
        if temp is not None:
            kwargs["temperature"] = temp
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if seed is not None:
            kwargs["seed"] = seed
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response, time.perf_counter() - started
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)
                retryable = status in _RETRYABLE_STATUS or type(exc).__name__ in (
                    "APIConnectionError",
                    "APITimeoutError",
                    "RateLimitError",
                    "InternalServerError",
                )
                if not retryable or attempt == self.retries:
                    raise LLMError(f"openai-compatible call failed: {exc}") from exc
                time.sleep(min(30.0, (2.0**attempt) + random.random()))
        raise LLMError(f"openai-compatible call failed: {last_error}") from last_error

    def _to_results(self, response: Any, elapsed: float, *, expected: int) -> list[ChatResult]:
        raw_usage = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(raw_usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(raw_usage, "total_tokens", 0) or 0),
        )

        self._record(usage)
        choices = list(getattr(response, "choices", []) or [])
        if len(choices) != expected:
            raise LLMError(
                f"openai-compatible endpoint returned {len(choices)} choices; expected {expected}"
            )
        results: list[ChatResult] = []
        for i, choice in enumerate(choices):
            message = getattr(choice, "message", None)
            finish_reason = getattr(choice, "finish_reason", None)
            if getattr(message, "refusal", None):
                raise LLMError(f"openai-compatible endpoint returned a refusal for choice {i}")
            if finish_reason not in (None, "stop", "length"):
                raise LLMError(
                    f"openai-compatible endpoint returned unusable choice {i} "
                    f"(finish_reason={finish_reason!r})"
                )
            if getattr(message, "tool_calls", None) or getattr(message, "function_call", None):
                raise LLMError(f"openai-compatible endpoint returned tool calls for choice {i}")
            text = getattr(message, "content", None)
            if not isinstance(text, str) or not text.strip():
                raise LLMError(f"openai-compatible endpoint returned empty or non-text content for choice {i}")
            results.append(
                ChatResult(text=text, usage=usage if i == 0 else Usage(), latency_seconds=elapsed if i == 0 else 0.0)
            )
        return results

    @staticmethod
    def _looks_like_n_rejection(exc: Exception) -> bool:
        text = str(exc).lower()
        return "'n'" in text or '"n"' in text or "parameter n" in text or "n is not supported" in text

    def _record(self, usage: Usage) -> None:
        with self._lock:
            self.usage_totals["calls"] += 1
            self.usage_totals["input_tokens"] += usage.input_tokens
            self.usage_totals["output_tokens"] += usage.output_tokens
            self.usage_totals["total_tokens"] += usage.total_tokens
            self.usage_totals["cost_usd"] += usage.cost_usd
