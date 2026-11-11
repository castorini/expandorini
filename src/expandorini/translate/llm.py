"""LLM query translation over the existing backbones (pi / OpenAI-compatible)."""

from __future__ import annotations

from typing import Any

from expandorini.llm.base import LLMClient, LLMError
from expandorini.prompts import PromptBank
from expandorini.translate.base import TranslationResult, Translator, clean_translation, language_name


class LLMTranslator(Translator):
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptBank,
        *,
        target_lang: str,
        source_lang: str = "en",
        prompt_id: str = "translate.query.v1",
        temperature: float | None = 0.0,
        max_tokens: int | None = 256,
    ):
        self.llm = llm
        self.prompts = prompts
        self.target_lang = target_lang
        self.source_lang = source_lang
        self.prompt_id = prompt_id
        self.temperature = temperature
        self.max_tokens = max_tokens

    def translate(self, text: str) -> TranslationResult:
        messages = self.prompts.render(
            self.prompt_id,
            query=text,
            source_lang=language_name(self.source_lang),
            target_lang=language_name(self.target_lang),
        )
        result = self.llm.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        translated = clean_translation(result.text)
        if not translated:
            raise LLMError(f"Translation from {self.source_lang} to {self.target_lang} returned empty text")
        return TranslationResult(translated, [result])

    def info(self) -> dict[str, Any]:
        return {
            "provider": "llm",
            "model": self.llm.model,
            "prompt_id": self.prompt_id,
            "target_lang": self.target_lang,
            "source_lang": self.source_lang,
        }
