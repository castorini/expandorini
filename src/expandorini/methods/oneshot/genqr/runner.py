"""GenQR / FlanQR — instruction-prompted expansion terms (Wang et al., arXiv:2308.00415)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import parse_keywords
from expandorini.registry import register


@register("genqr", "oneshot")
class GenQR(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "max_keywords", "max_tokens", "n_generations", "prompt_id", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        prompt_id = self.param("prompt_id", "genqr.flanqr.v1")
        results = self._chat(
            prompt_id,
            temperature=self.param("temperature", 0.8),
            max_tokens=self.param("max_tokens", 256),
            n=int(self.param("n_generations", 1)),
            query=query.text,
        )
        keywords: list[str] = []
        seen: set[str] = set()
        for result in results:
            for keyword in parse_keywords(result.text, max_keywords=self.param("max_keywords", 20)):
                if keyword.lower() not in seen:
                    seen.add(keyword.lower())
                    keywords.append(keyword)
        expanded = self._compose(query.text, [" ".join(keywords)], strategy="query_plus_generated")
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=keywords,
            metadata={"prompt_id": prompt_id},
        )
