"""Query2Doc — pseudo-document expansion (Wang et al., arXiv:2303.07678)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import clean_text
from expandorini.registry import register


@register("query2doc", "oneshot")
class Query2Doc(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({"max_tokens", "prompt_id", "repeats", "temperature"})

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        prompt_id = self.param("prompt_id", "query2doc.zeroshot.v1")
        result = self._chat(
            prompt_id,
            temperature=self.param("temperature", 0.7),
            max_tokens=self.param("max_tokens", 256),
            query=query.text,
        )[0]
        pseudo_doc = clean_text(result.text)
        expanded = self._compose(
            query.text,
            [pseudo_doc],
            strategy="query_repeat_plus_generated",
            repeats=self.param("repeats", 5),
        )
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=[pseudo_doc],
            metadata={"prompt_id": prompt_id},
        )
