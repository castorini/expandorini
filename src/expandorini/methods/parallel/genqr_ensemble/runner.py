"""GenQREnsemble — zero-shot instruction-ensemble reformulation (Dhole & Agichtein, arXiv:2404.03746)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import parse_keywords
from expandorini.registry import register


@register("genqr_ensemble", "parallel")
class GenQREnsemble(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({"max_keywords", "max_tokens", "n_instructions", "temperature"})

    VARIANT_IDS: ClassVar[tuple[str, ...]] = tuple(f"genqr_ensemble.inst{i}.v1" for i in range(1, 11))

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        n_instructions = int(self.param("n_instructions", 10))
        variant_ids = list(self.VARIANT_IDS[: max(1, min(n_instructions, len(self.VARIANT_IDS)))])
        keywords: list[str] = []
        seen: set[str] = set()
        for prompt_id in variant_ids:
            result = self._chat(
                prompt_id,
                temperature=self.param("temperature", 0.8),
                max_tokens=self.param("max_tokens", 256),
                query=query.text,
            )[0]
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
            metadata={"prompt_ids": variant_ids},
        )
