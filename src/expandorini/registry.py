"""Method registry: one uniform way to look up, configure, and instantiate methods."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from expandorini.config import MethodConfig, resolve_method_config
from expandorini.prompts import PromptBank

if TYPE_CHECKING:
    from expandorini.methods.base import BaseMethodRunner


@dataclass(frozen=True)
class MethodInfo:
    name: str
    category: str
    cls: type
    requires_context: bool
    package: str


METHODS: dict[str, MethodInfo] = {}

_LLM_KEYS = (
    "backbone", "model", "thinking", "temperature", "seed", "max_tokens", "base_url", "api_key", "cache_dir"
)
_RETRIEVAL_KEYS = ("index",)
_TOP_KEYS = ("seed", "concurrency")


def register(name: str, category: str, *, requires_context: bool = False):
    def decorator(cls):
        package = cls.__module__.rsplit(".", 1)[0]
        cls.name = name
        cls.category = category
        cls.requires_context = requires_context
        if name in METHODS:
            raise ValueError(f"duplicate method name {name!r}")
        METHODS[name] = MethodInfo(name, category, cls, requires_context, package)
        return cls

    return decorator


def list_methods(category: str | None = None) -> list[MethodInfo]:
    infos = sorted(METHODS.values(), key=lambda info: (info.category, info.name))
    if category is not None:
        infos = [info for info in infos if info.category == category]
    return infos


def default_prompt_bank() -> PromptBank:
    extras = ["expandorini.translate", "expandorini.judge"]
    return PromptBank(packages=[info.package for info in list_methods()] + extras)


def build_method_config(
    name: str,
    *,
    config_file: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> MethodConfig:
    info = METHODS.get(name)
    if info is None:
        known = ", ".join(sorted(METHODS)) or "(none registered — import expandorini first)"
        raise KeyError(f"unknown method {name!r}; known: {known}")
    merged: dict[str, Any] = {"llm": {}, "retrieval": {}, "params": {}, "translation": {}}
    for key, value in kwargs.items():
        if value is None:
            continue
        if key in _LLM_KEYS:
            merged["llm"][key] = value
        elif key in _RETRIEVAL_KEYS:
            merged["retrieval"][key] = value
        elif key in _TOP_KEYS:
            merged[key] = value
        elif key == "params":
            merged["params"].update(dict(value))
        elif key in ("llm_config", "retrieval_config", "translation"):
            merged[key.removesuffix("_config")].update(dict(value))
        else:
            raise TypeError(f"unknown create_method/build_method_config option {key!r}")
    if overrides:
        from expandorini.config import deep_merge

        merged = deep_merge(dict(overrides), merged)
    return resolve_method_config(name, info.package, config_file=config_file, overrides=merged)


def create_method(
    name: str,
    *,
    config_file: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
    llm: Any | None = None,
    searcher: Any | None = None,
    translator: Any | None = None,
    prompt_bank: PromptBank | None = None,
    **kwargs: Any,
) -> BaseMethodRunner:
    cfg = build_method_config(name, config_file=config_file, overrides=overrides, **kwargs)
    info = METHODS[name]
    bank = prompt_bank or default_prompt_bank()

    if llm is None and getattr(info.cls, "needs_llm", True):
        from expandorini.llm import build_llm

        llm = build_llm(cfg.llm)

    if searcher is None and (info.requires_context or getattr(info.cls, "needs_searcher", False)) and cfg.retrieval.index:
        from expandorini.retrieval import create_searcher

        searcher = create_searcher(cfg.retrieval)

    if translator is None and cfg.translation.target_lang:
        from expandorini.translate import build_translator

        translator = build_translator(cfg.translation, llm_cfg=cfg.llm, llm=llm, prompt_bank=bank)

    return info.cls(cfg, llm, bank, searcher=searcher, translator=translator)
