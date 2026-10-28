"""CSQE — corpus-steered query expansion (Lei et al., arXiv:2402.18031)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import clean_text, extract_quoted_sentences, numbered_block
from expandorini.registry import register


def _truncate_words(text: str, limit: int) -> str:
    words = text.split()
    return text if len(words) <= limit else " ".join(words[:limit])


@register("csqe", "parallel", requires_context=True)
class CSQE(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "context_passages", "context_word_limit", "csqe_prompt_id", "keqe_prompt_id", "max_tokens",
        "n_expansions", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        if not contexts:
            raise ValueError("csqe requires retrieved contexts")
        n = int(self.param("n_expansions", 2))
        temperature = self.param("temperature", 1.0)
        max_tokens = self.param("max_tokens", 512)
        top_k = int(self.param("context_passages", 10))
        word_limit = int(self.param("context_word_limit", 128))
        documents = [_truncate_words(passage, word_limit) for passage in contexts[:top_k]]

        keqe_results = self._chat(
            self.param("keqe_prompt_id", "csqe.keqe.v1"),
            temperature=temperature,
            max_tokens=max_tokens,
            n=n,
            query=query.text,
        )
        keqe_passages = [clean_text(r.text) for r in keqe_results if r.text.strip()]

        csqe_results = self._chat(
            self.param("csqe_prompt_id", "csqe.extract.v1"),
            temperature=temperature,
            max_tokens=max_tokens,
            n=n,
            query=query.text,
            documents=numbered_block(documents),
        )
        sentence_blocks = [" ".join(extract_quoted_sentences(r.text)) for r in csqe_results]
        sentence_blocks = [block for block in sentence_blocks if block.strip()]

        parts = [query.text] * len(keqe_passages) + keqe_passages + sentence_blocks
        expanded = "\n".join(parts).lower().strip() if parts else query.text
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=keqe_passages + sentence_blocks,
            metadata={"n_expansions": n, "n_contexts": len(documents)},
        )
