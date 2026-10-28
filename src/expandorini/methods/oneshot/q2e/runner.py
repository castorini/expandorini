"""Q2E — keyword expansion by prompting (Jagerman et al., arXiv:2305.03653)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import parse_keywords
from expandorini.registry import register


@register("q2e", "oneshot")
class Q2E(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({"max_keywords", "max_tokens", "prompt_id", "repeats", "temperature"})

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        prompt_id = self.param("prompt_id", "q2e.zeroshot.v1")
        result = self._chat(
            prompt_id,
            temperature=self.param("temperature", 0.3),
            max_tokens=self.param("max_tokens", 256),
            query=query.text,
        )[0]
        keywords = parse_keywords(result.text, max_keywords=self.param("max_keywords", 20))
        expanded = self._compose(
            query.text,
            [" ".join(keywords)],
            strategy="query_repeat_plus_generated",
            repeats=self.param("repeats", 5),
        )
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=keywords,
            metadata={"prompt_id": prompt_id},
        )
