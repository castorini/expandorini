"""xADORE — natively cross-lingual ADORE (ours)."""

from __future__ import annotations

from typing import Any, ClassVar

from expandorini.llm.base import ChatResult
from expandorini.methods.base import ExpansionResult, Query
from expandorini.methods.sequential.adore.runner import ADORE
from expandorini.methods.xlingual import XLingualMixin
from expandorini.registry import register


@register("xadore", "sequential")
class XAdore(XLingualMixin, ADORE):
    handles_translation: ClassVar[bool] = True

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        query = self._xlingual_query(query)
        result = super()._expand(query, contexts)
        code, _ = self._language()
        result.metadata.update(language=code, translate_first=bool(self.param("translate_first", True)))
        return result

    def _chat(
        self,
        prompt_id: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        n: int = 1,
        **vars: Any,
    ) -> list[ChatResult]:
        if "language" not in vars:
            _, name = self._language()
            if name:
                vars["language"] = name
        return super()._chat(prompt_id, temperature=temperature, max_tokens=max_tokens, n=n, **vars)
