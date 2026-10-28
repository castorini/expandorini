"""LLM backbones; supports ``pi`` CLI (default) and OpenAI-compatible APIs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from expandorini.config import LLMConfig, deep_merge
from expandorini.llm.base import ChatResult, LLMClient, LLMError, Usage, fold_messages

__all__ = ["ChatResult", "LLMClient", "LLMError", "Usage", "build_aux_llm", "build_llm", "fold_messages"]

_OPENAI_ALIASES = {"openai", "openai-compatible", "vllm", "ollama"}


def build_llm(cfg: LLMConfig) -> LLMClient:
    backbone = cfg.backbone.lower().strip()
    if backbone == "pi":
        from expandorini.llm.pi import PiClient

        return PiClient(
            cfg.model,
            thinking=cfg.thinking,
            temperature=cfg.temperature,
            timeout_seconds=cfg.timeout_seconds,
            agent_binary=cfg.agent_binary,
            agent_state_dir=cfg.agent_state_dir,
            cache_dir=cfg.cache_dir,
            retries=cfg.retries,
            max_workers=cfg.max_workers,
        )
    if backbone in _OPENAI_ALIASES:
        from expandorini.llm.openai_compat import OpenAIClient

        return OpenAIClient(
            cfg.model,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            temperature=cfg.temperature,
            seed=cfg.seed,
            timeout_seconds=cfg.timeout_seconds,
            retries=cfg.retries,
            max_workers=cfg.max_workers,
        )
    raise ValueError(f"unknown llm backbone {cfg.backbone!r}; expected 'pi' or 'openai'")


def build_aux_llm(
    base: LLMConfig, override: Mapping[str, Any] | None, fallback: LLMClient | None
) -> LLMClient | None:
    if not override:
        return fallback
    return build_llm(LLMConfig.from_mapping(deep_merge(base.to_dict(), override)))
