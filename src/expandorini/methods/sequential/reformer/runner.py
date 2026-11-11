"""ReFormeR — explicit query reformulation patterns (Bigdeli et al., arXiv:2604.01417)."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any, ClassVar

import yaml

from expandorini.llm.base import LLMError
from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import cap_passages, clean_text, numbered_block, parse_json_object
from expandorini.registry import register


@lru_cache(maxsize=1)
def load_patterns() -> tuple[dict[str, Any], ...]:
    text = files("expandorini.methods.sequential.reformer").joinpath("patterns.yaml").read_text(encoding="utf-8")
    return tuple(yaml.safe_load(text))


@register("reformer", "sequential", requires_context=True)
class ReFormeR(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "apply_prompt_id", "context_passages", "max_tokens", "passage_chars", "select_prompt_id", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        if not contexts:
            raise ValueError("reformer requires retrieved contexts")
        temperature = self.param("temperature", 0.3)
        max_tokens = self.param("max_tokens", 1024)
        patterns = list(load_patterns())
        top_k = int(self.param("context_passages", 10))
        documents = cap_passages(contexts[:top_k], int(self.param("passage_chars", 1200)))

        selection_raw = self._chat(
            self.param("select_prompt_id", "reformer.select.v1"),
            temperature=temperature,
            max_tokens=max_tokens,
            query=query.text,
            documents=numbered_block(documents),
            patterns=json.dumps(patterns, ensure_ascii=False, indent=2),
        )[0].text
        selected = parse_json_object(selection_raw)
        name = selected.get("pattern_name") if selected else None
        pattern = next((p for p in patterns if isinstance(name, str)
                        and p["pattern_name"].lower() == name.strip().lower()), None)
        if pattern is None:
            raise LLMError(f"reformer query {query.qid!r}, selection stage: expected a known pattern_name")
        self._record_round(
            label="select",
            pattern=str(pattern.get("pattern_name", "")),
            transformation_rule=str(pattern.get("transformation_rule", "")),
        )

        reformulation_raw = self._chat(
            self.param("apply_prompt_id", "reformer.apply.v1"),
            temperature=temperature,
            max_tokens=max_tokens,
            query=query.text,
            transformation_rule=str(pattern.get("transformation_rule", "")),
            examples=json.dumps(pattern.get("examples", []), ensure_ascii=False),
        )[0].text
        reformulation = clean_text(reformulation_raw)
        if not reformulation:
            raise LLMError(f"reformer query {query.qid!r}, apply stage: empty reformulation")

        expanded = self._compose(query.text, [reformulation], strategy="query_plus_generated")
        self._record_round(label="apply", query=expanded, reformulation=reformulation)
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=[reformulation],
            metadata={"pattern": str(pattern.get("pattern_name", ""))},
        )
