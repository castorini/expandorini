"""MuGI — multi-text generation integration (Zhang et al., arXiv:2401.06311)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import clean_text
from expandorini.registry import register


@register("mugi", "parallel")
class MuGI(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "adaptive_times", "max_tokens", "num_docs", "prompt_id", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        prompt_id = self.param("prompt_id", "mugi.zeroshot.v1")
        num_docs = int(self.param("num_docs", 5))
        results = self._chat(
            prompt_id,
            temperature=self.param("temperature", 1.0),
            max_tokens=self.param("max_tokens", 1024),
            n=num_docs,
            query=query.text,
        )
        pseudo_docs = [clean_text(r.text) for r in results if r.text.strip()]
        expanded = self._compose(
            query.text,
            pseudo_docs,
            strategy="adaptive_query_repeat",
            adaptive_times=int(self.param("adaptive_times", 6)),
        )
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=pseudo_docs,
            metadata={"prompt_id": prompt_id},
        )
