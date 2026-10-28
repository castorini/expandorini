"""ThinkQE — corpus-interactive expansion via an evolving thinking process (Lei et al., arXiv:2506.09260)."""

from __future__ import annotations

from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.compose import cap_whitespace_tokens
from expandorini.methods.parsing import cap_passages, numbered_block, strip_think
from expandorini.registry import register


@register("thinkqe", "sequential", requires_context=True)
class ThinkQE(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "gen_num", "keep_passage_num", "lowercase", "max_tokens", "num_interaction", "passage_chars",
        "prompt_id", "repeat_weight", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        num_interaction = int(self.param("num_interaction", 3))
        keep = int(self.param("keep_passage_num", 5))
        rounds = num_interaction if (self.searcher is not None and num_interaction > 0) else 1

        expansions: list[str] = []
        seen: set[str] = set()
        pool: list[str] = list(contexts or [])
        docid_by_content: dict[str, str] = {}
        rounds_run = 0
        for _round in range(rounds):
            passages = self._fresh_passages(pool, seen, keep)
            if not passages:
                break
            seen.update(passages)
            new_expansions = self._generate(query.text, passages)
            expansions.extend(new_expansions)
            rounds_run += 1
            expanded = self._build_query(query.text, expansions)
            self._record_round(
                label="interaction",
                query=expanded,
                contexts=passages,
                docids=[docid_by_content.get(p) for p in passages],
                generations=new_expansions,
            )
            if self.searcher is not None and _round < rounds - 1:
                hits = self.searcher.search(expanded, k=self.cfg.retrieval.context_k)
                pool = [hit.content for hit in hits if hit.content]
                docid_by_content = {hit.content: hit.docid for hit in hits if hit.content}

        expanded = self._build_query(query.text, expansions) if expansions else query.text
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=expansions,
            metadata={"prompt_id": self.param("prompt_id", "thinkqe.v1"), "rounds": rounds_run},
        )

    def _fresh_passages(self, pool: list[str], seen: set[str], keep: int) -> list[str]:
        fresh = [p for p in pool if p and p not in seen]
        return fresh[:keep]

    def _generate(self, query_text: str, passages: list[str]) -> list[str]:
        passages = cap_passages(passages, int(self.param("passage_chars", 1200)))
        results = self._chat(
            self.param("prompt_id", "thinkqe.v1"),
            temperature=self.param("temperature", 0.7),
            max_tokens=self.param("max_tokens", 2048),
            n=int(self.param("gen_num", 2)),
            query=query_text,
            contexts=numbered_block(passages),
        )
        return [strip_think(r.text) for r in results if strip_think(r.text)]

    def _build_query(self, query_text: str, expansions: list[str]) -> str:
        repeat_weight = float(self.param("repeat_weight", 3))
        query_words = max(1, len(query_text.split()))
        expansion_words = sum(len(e.split()) for e in expansions)
        q_repeat = max(1, int(expansion_words / (query_words * repeat_weight)))
        expanded = "\n".join([query_text] * q_repeat + expansions)
        expanded = expanded.lower() if bool(self.param("lowercase", True)) else expanded
        return cap_whitespace_tokens(expanded, self.param("cap_tokens"))
