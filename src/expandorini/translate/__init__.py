"""Optional CLIR query-translation layer."""

from __future__ import annotations

from expandorini.config import LLMConfig, TranslationConfig
from expandorini.llm.base import LLMClient
from expandorini.prompts import PromptBank
from expandorini.translate.base import LANGUAGE_NAMES, TranslationResult, Translator, clean_translation, language_name

__all__ = [
    "LANGUAGE_NAMES",
    "TranslationResult",
    "Translator",
    "build_translator",
    "clean_translation",
    "language_name",
]


def build_translator(
    cfg: TranslationConfig,
    *,
    llm_cfg: LLMConfig | None = None,
    llm: LLMClient | None = None,
    prompt_bank: PromptBank | None = None,
) -> Translator:
    if not cfg.target_lang:
        raise ValueError("translation layer needs translation.target_lang (e.g. fa)")
    provider = (cfg.provider or "llm").strip().lower()
    if provider == "google":
        from expandorini.translate.google import GoogleTranslator

        return GoogleTranslator(target_lang=cfg.target_lang, source_lang=cfg.source_lang)

    from expandorini.llm import build_llm
    from expandorini.translate.llm import LLMTranslator

    overrides = dict(cfg.llm or {})
    if provider != "llm":
        overrides.setdefault("backbone", provider)
    base = llm_cfg.to_dict() if llm_cfg is not None else {}
    translator_llm_cfg = LLMConfig.from_layers(base, overrides)
    client = llm if llm is not None and translator_llm_cfg == llm_cfg else build_llm(translator_llm_cfg)
    temperature = llm_cfg.temperature if llm_cfg is not None and llm_cfg.temperature is not None else cfg.temperature
    return LLMTranslator(
        client,
        prompt_bank or PromptBank(packages=["expandorini.translate"]),
        target_lang=cfg.target_lang,
        source_lang=cfg.source_lang,
        prompt_id=cfg.prompt_id,
        temperature=temperature,
        max_tokens=cfg.max_tokens,
    )
