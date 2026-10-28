"""direct — the no-expansion baseline: the query passes through unchanged."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.registry import register


@register("direct", "baseline")
class Direct(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset()

    needs_llm: ClassVar[bool] = False

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=query.text,
            generated=[],
        )
