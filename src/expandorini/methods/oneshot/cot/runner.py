"""CoT expansion — chain-of-thought-then-expand (Jagerman et al., arXiv:2305.03653)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import clean_text, strip_think
from expandorini.registry import register


@register("cot", "oneshot")
class CoTExpand(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({"max_tokens", "prompt_id", "repeats", "temperature"})

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        prompt_id = self.param("prompt_id", "cot.zeroshot.v1")
        result = self._chat(
            prompt_id,
            temperature=self.param("temperature", 0.7),
            max_tokens=self.param("max_tokens", 512),
            query=query.text,
        )[0]
        rationale = clean_text(strip_think(result.text))
        expanded = self._compose(
            query.text,
            [rationale],
            strategy="query_repeat_plus_generated",
            repeats=self.param("repeats", 5),
        )
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=[rationale],
            metadata={"prompt_id": prompt_id},
        )
