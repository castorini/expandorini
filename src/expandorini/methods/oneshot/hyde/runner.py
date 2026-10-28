"""HyDE — hypothetical document expansion (Gao et al., arXiv:2212.10496)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import clean_text
from expandorini.registry import register


@register("hyde", "oneshot")
class HyDE(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({"max_tokens", "n_documents", "prompt_id", "repeats", "temperature"})

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        prompt_id = self.param("prompt_id", "hyde.web.v1")
        n = int(self.param("n_documents", 1))
        results = self._chat(
            prompt_id,
            temperature=self.param("temperature", 0.7),
            max_tokens=self.param("max_tokens", 512),
            n=n,
            query=query.text,
        )
        documents = [clean_text(r.text) for r in results if r.text.strip()]
        expanded = self._compose(
            query.text,
            documents,
            strategy=self.param("composition", "query_repeat_plus_generated"),
            repeats=self.param("repeats", 5),
        )
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=documents,
            metadata={"prompt_id": prompt_id},
        )
