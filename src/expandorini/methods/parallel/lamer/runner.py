"""LameR — language models as retrievers over noisy candidates (arXiv:2304.14233)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import cap_passages, clean_text, numbered_block
from expandorini.registry import register


@register("lamer", "parallel", requires_context=True)
class LameR(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "context_passages", "gen_passages", "max_tokens", "passage_chars", "prompt_id", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        if not contexts:
            raise ValueError("lamer requires retrieved contexts")
        prompt_id = self.param("prompt_id", "lamer.v1")
        top_k = int(self.param("context_passages", 10))
        shown = cap_passages(contexts[:top_k], int(self.param("passage_chars", 1200)))
        results = self._chat(
            prompt_id,
            temperature=self.param("temperature", 1.0),
            max_tokens=self.param("max_tokens", 128),
            n=int(self.param("gen_passages", 5)),
            query=query.text,
            contexts=numbered_block(shown),
        )
        passages = [clean_text(r.text) for r in results if r.text.strip()]
        expanded = self._compose(query.text, passages, strategy="interleaved")
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=passages,
            metadata={"prompt_id": prompt_id, "n_contexts": len(contexts[:top_k])},
        )
