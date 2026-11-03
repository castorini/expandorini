"""LLM backend driving the local ``pi`` CLI agent."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from expandorini.config import (
    DEFAULT_MODEL,
    DEFAULT_RETRIES,
    DEFAULT_THINKING,
    DEFAULT_TIMEOUT_SECONDS,
    is_gpt5_model,
)
from expandorini.llm.base import ChatResult, LLMError, Usage, fold_messages
from expandorini.llm.cache import cache_key, read_cache, write_cache

AGENT_STATE_FILENAMES = ("auth.json", "oauth.json", "models.json")
AGENT_STATE_DIR_ENV = "PI_CODING_AGENT_DIR"
STDERR_TAIL_CHARS = 4000

_RATE_LIMIT_HINTS = ("rate limit", "429", "too many requests", "quota")
RETRY_BASE_DELAY_SECONDS = 2.0
RETRY_MAX_DELAY_SECONDS = 90.0
RATE_LIMIT_BACKOFF_MULTIPLIER = 4.0


def default_agent_state_dir() -> Path:
    return Path.home() / ".pi" / "agent"


def build_agent_args(
    *,
    model: str,
    thinking: str,
    system_prompt: str = "",
    temperature: float | None = None,
) -> list[str]:
    args = [
        "--print",
        "--no-tools",
        "--no-session",
        "--no-skills",
        "--no-extensions",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--system-prompt",
        system_prompt,
        "--mode",
        "json",
        "--model",
        model,
        "--thinking",
        thinking,
    ]
    if temperature is not None and not is_gpt5_model(model):
        args += ["--temperature", str(temperature)]
    return args


def parse_events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
        return "".join(parts)
    return ""


def extract_assistant_text(events: Iterable[dict[str, Any]]) -> str:
    final = ""
    for event in events:
        if event.get("type") != "message_end":
            continue
        message = event.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        text = _message_text(message.get("content"))
        if text:
            final = text
    return final


def extract_error(events: Iterable[dict[str, Any]]) -> str | None:
    for event in events:
        message = event.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if message.get("stopReason") == "error":
            return str(message.get("errorMessage") or "provider error")
    return None


def _first_int(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return int(value)
    return 0


def extract_usage(events: Iterable[dict[str, Any]]) -> Usage:
    """Count each completed assistant message once.

    Pi's streaming updates report cumulative usage, and ``turn_end`` repeats
    the completed message. Only ``message_end`` is an accounting boundary.
    Native Pi prompt usage separates uncached input from cache reads/writes.
    Its cost total may be a catalog estimate, not a provider billing record.
    """
    input_tokens = output_tokens = total_tokens = 0
    cost = 0.0
    for event in events:
        if event.get("type") != "message_end":
            continue
        message = event.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        usage = message.get("usage")
        if not isinstance(usage, dict):
            continue
        message_input = _first_int(usage, "input_tokens", "prompt_tokens", "input")
        if usage.get("input_tokens") is None and usage.get("prompt_tokens") is None:
            message_input += _first_int(usage, "cacheRead") + _first_int(usage, "cacheWrite")
        message_output = _first_int(usage, "output_tokens", "output", "completion_tokens")
        message_total = _first_int(usage, "totalTokens", "total_tokens", "total")
        input_tokens += message_input
        output_tokens += message_output
        total_tokens += message_total or (message_input + message_output)
        raw_cost = usage.get("cost_usd", usage.get("cost", 0.0))
        if isinstance(raw_cost, dict):
            raw_cost = raw_cost.get("total", 0.0)
        cost += float(raw_cost or 0.0)
    return Usage(input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens, cost_usd=cost)


def copy_agent_state(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for filename in AGENT_STATE_FILENAMES:
        path = source / filename
        if path.is_file():
            shutil.copy2(path, dest / filename)


class PiClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        thinking: str = DEFAULT_THINKING,
        temperature: float | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        agent_binary: str = "pi",
        agent_state_dir: Path | None = None,
        cache_dir: Path | None = None,
        retries: int = DEFAULT_RETRIES,
        max_workers: int = 1,
    ):
        self.model = model
        self.thinking = thinking
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.agent_binary = agent_binary
        self.agent_state_dir = Path(agent_state_dir) if agent_state_dir else default_agent_state_dir()
        self.cache_dir = Path(cache_dir) if cache_dir else None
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
        cache_salt: str = "",
    ) -> ChatResult:
        del max_tokens, seed
        system_prompt, instruction = fold_messages(messages)
        temp = self.temperature if temperature is None else temperature
        key = cache_key(self.model, self.thinking, system_prompt, temp, instruction, cache_salt)
        if self.cache_dir is not None and not bust_cache:
            cached = read_cache(self.cache_dir, key)
            if cached is not None:
                usage = Usage.from_dict(cached.get("usage"))
                return ChatResult(text=cached["text"], usage=usage, latency_seconds=0.0, cached=True)
        result = self._invoke_with_retries(system_prompt, instruction, temp)
        if self.cache_dir is not None:
            write_cache(self.cache_dir, key, {"text": result.text, "usage": result.usage.to_dict()})
        return result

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

        def one(i: int) -> ChatResult:
            return self.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                bust_cache=True,
                cache_salt=f"sample:{i}",
            )

        if self.max_workers > 1 and n > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, n)) as pool:
                return list(pool.map(one, range(n)))
        return [one(i) for i in range(n)]


    def _invoke_with_retries(self, system_prompt: str, instruction: str, temperature: float | None) -> ChatResult:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._invoke_once(system_prompt, instruction, temperature)
            except LLMError as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                time.sleep(self._backoff_delay(attempt, str(exc)))
        raise LLMError(f"pi call failed after {self.retries + 1} attempt(s): {last_error}") from last_error

    @staticmethod
    def _backoff_delay(attempt: int, message: str) -> float:
        msg = message.lower()
        base = RETRY_BASE_DELAY_SECONDS * (2.0**attempt)
        if any(hint in msg for hint in _RATE_LIMIT_HINTS):
            base *= RATE_LIMIT_BACKOFF_MULTIPLIER
        target = min(base, RETRY_MAX_DELAY_SECONDS)
        return target * (0.5 + 0.5 * random.random())

    def _invoke_once(self, system_prompt: str, instruction: str, temperature: float | None) -> ChatResult:
        args = build_agent_args(
            model=self.model, thinking=self.thinking, system_prompt=system_prompt, temperature=temperature
        )
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="expandorini-pi-") as tmp:
            tmp_path = Path(tmp)
            prompt_file = tmp_path / "prompt.txt"
            prompt_file.write_text(instruction, encoding="utf-8")
            state_dir = tmp_path / "agent"
            copy_agent_state(self.agent_state_dir, state_dir)
            env = {**os.environ, AGENT_STATE_DIR_ENV: str(state_dir)}
            try:
                proc = subprocess.run(
                    [self.agent_binary, *args, f"@{prompt_file}"],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    env=env,
                )
            except FileNotFoundError as exc:
                raise LLMError(
                    f"agent binary {self.agent_binary!r} not found on PATH; install/authenticate `pi` first"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"pi call timed out after {self.timeout_seconds:.0f}s") from exc
        elapsed = time.perf_counter() - started
        if proc.returncode != 0:
            tail = (proc.stderr or "")[-STDERR_TAIL_CHARS:]
            raise LLMError(f"pi exited with code {proc.returncode}: {tail}")
        events = parse_events(proc.stdout)
        if not events:
            raise LLMError("pi produced no parseable JSON events (is --mode json supported?)")
        error = extract_error(events)
        if error:
            raise LLMError(f"provider error: {error}")
        text = extract_assistant_text(events)
        if not text:
            raise LLMError("pi returned no assistant text")
        usage = extract_usage(events)
        self._record(usage)
        return ChatResult(text=text, usage=usage, latency_seconds=elapsed)

    def _record(self, usage: Usage) -> None:
        with self._lock:
            self.usage_totals["calls"] += 1
            self.usage_totals["input_tokens"] += usage.input_tokens
            self.usage_totals["output_tokens"] += usage.output_tokens
            self.usage_totals["total_tokens"] += usage.total_tokens
            self.usage_totals["cost_usd"] += usage.cost_usd
