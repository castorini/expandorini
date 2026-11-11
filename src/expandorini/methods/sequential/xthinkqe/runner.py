"""xThinkQE — natively cross-lingual ThinkQE (ours)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import ExpansionResult, Query
from expandorini.methods.compose import cap_whitespace_tokens
from expandorini.methods.parsing import cap_passages, numbered_block, strip_think
from expandorini.methods.sequential.thinkqe.runner import ThinkQE
from expandorini.methods.xlingual import UNSEGMENTED_SCRIPTS, XLingualMixin
from expandorini.registry import register


@register("xthinkqe", "sequential")
class XThinkQE(XLingualMixin, ThinkQE):
    handles_translation: ClassVar[bool] = True
    needs_searcher: ClassVar[bool] = True

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        query = self._xlingual_query(query)
        if contexts is None:
            if self.searcher is None:
                raise ValueError("xthinkqe requires a searcher (--index/--dataset) or pre-retrieved contexts")
            contexts = self.retrieve_contexts(query)
        result = super()._expand(query, contexts)
        code, _ = self._language()
        result.metadata.update(language=code, translate_first=bool(self.param("translate_first", True)))
        return result

    def _generate(self, query_text: str, passages: list[str]) -> list[str]:
        _, name = self._language()
        passages = cap_passages(passages, int(self.param("passage_chars", 1200)))
        results = self._chat(
            self.param("prompt_id", "xthinkqe.v1"),
            temperature=self.param("temperature", 0.7),
            max_tokens=self.param("max_tokens", 2048),
            n=int(self.param("gen_num", 2)),
            query=query_text,
            contexts=numbered_block(passages),
            language=name,
        )
        return [strip_think(r.text) for r in results if strip_think(r.text)]

    def _build_query(self, query_text: str, expansions: list[str]) -> str:
        code, _ = self._language()
        if code not in UNSEGMENTED_SCRIPTS:
            return super()._build_query(query_text, expansions)
        repeat_weight = float(self.param("repeat_weight", 3))
        query_chars = max(1, len(query_text))
        expansion_chars = sum(len(e) for e in expansions)
        q_repeat = max(1, int(expansion_chars / (query_chars * repeat_weight)))
        expanded = "\n".join([query_text] * q_repeat + expansions)
        expanded = expanded.lower() if bool(self.param("lowercase", True)) else expanded
        return cap_whitespace_tokens(expanded, self.param("cap_tokens"))
