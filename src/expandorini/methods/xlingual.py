"""Shared plumbing for the natively cross-lingual (x-) methods (ours)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, Query
from expandorini.translate.base import language_name

UNSEGMENTED_SCRIPTS = {"zh", "ja", "th"}


class XLingualMixin(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({"language", "translate_first"})

    def _language(self) -> tuple[str, str]:
        code = (
            str(self.param("language") or self.cfg.translation.target_lang or self.cfg.retrieval.language or "")
            .strip()
            .lower()
        )
        return code, (language_name(code) if code else "")

    def _xlingual_query(self, query: Query) -> Query:
        code, _ = self._language()
        if not code:
            raise ValueError(
                f"{self.name} is a CLIR method: set --translate-to <lang>, use a language-bearing "
                "--dataset (retrieval.language), or pass --param language=<lang>"
            )
        if not bool(self.param("translate_first", True)):
            return query
        if self.translator is None:
            raise ValueError(
                f"{self.name} runs translate-first by default and needs the translation layer: "
                "pass --translate-to <lang> (or --param translate_first=false for direct "
                "cross-lingual generation)"
            )
        translation = self.translator.translate(query.text)
        self._track(translation.chat_results)
        self._record_round("translate", query=translation.text, source=query.text, translator=self.translator.info())
        return Query(query.qid, translation.text)
