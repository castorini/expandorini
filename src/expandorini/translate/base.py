"""Query-translation contract for the CLIR layer."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from expandorini.llm.base import ChatResult

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "ha": "Hausa",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "so": "Somali",
    "sw": "Swahili",
    "th": "Thai",
    "vi": "Vietnamese",
    "yo": "Yoruba",
    "zh": "Chinese",
}


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.strip().lower(), code.strip())


@dataclass(frozen=True)
class TranslationResult:
    text: str
    chat_results: list[ChatResult] = field(default_factory=list)


class Translator(ABC):
    target_lang: str
    source_lang: str

    @abstractmethod
    def translate(self, text: str) -> TranslationResult: ...

    def info(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "target_lang": self.target_lang, "source_lang": self.source_lang}


_LABEL = re.compile(r"^\s*translation\s*[::]\s*", re.IGNORECASE)
_QUOTE_PAIRS = {'"': '"', "'": "'", "«": "»", "“": "”", "「": "」"}


def clean_translation(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = " ".join(_LABEL.sub("", text.strip()).split())
    if len(text) >= 2 and _QUOTE_PAIRS.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text
