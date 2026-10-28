"""Shared query-composition strategies."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _joined(generated: list[str]) -> str:
    return " ".join(g.strip() for g in generated if g and g.strip())


def query_repeat_plus_generated(query: str, generated: list[str], *, repeats: int = 5, **_: Any) -> str:
    parts = [query] * max(1, int(repeats)) + [g.strip() for g in generated if g and g.strip()]
    return " ".join(parts)


def query_plus_generated(query: str, generated: list[str], **_: Any) -> str:
    return " ".join([query, _joined(generated)]).strip()


def generated_only(query: str, generated: list[str], **_: Any) -> str:
    text = _joined(generated)
    return text if text else query


def adaptive_query_repeat(query: str, generated: list[str], *, adaptive_times: int = 6, **_: Any) -> str:
    all_docs = _joined(generated)
    if not all_docs:
        return query
    rep = max(1, (len(all_docs) // max(1, len(query))) // max(1, int(adaptive_times)))
    return (query + " ") * rep + all_docs


def interleaved(query: str, generated: list[str], **_: Any) -> str:
    parts: list[str] = []
    for passage in generated:
        if passage and passage.strip():
            parts.extend([query, passage.strip()])
    return " ".join(parts) if parts else query


STRATEGIES: dict[str, Callable[..., str]] = {
    "query_repeat_plus_generated": query_repeat_plus_generated,
    "query_plus_generated": query_plus_generated,
    "generated_only": generated_only,
    "adaptive_query_repeat": adaptive_query_repeat,
    "interleaved": interleaved,
}


def cap_whitespace_tokens(text: str, cap: int | None) -> str:
    if cap is None or int(cap) <= 0:
        return text
    tokens = text.split()
    if len(tokens) <= int(cap):
        return text
    return " ".join(tokens[: int(cap)])


def compose(strategy: str, query: str, generated: list[str], **kw: Any) -> str:
    cap = kw.pop("cap_tokens", None)
    try:
        fn = STRATEGIES[strategy]
    except KeyError:
        raise KeyError(f"unknown composition strategy {strategy!r}; known: {', '.join(sorted(STRATEGIES))}") from None
    return cap_whitespace_tokens(fn(query, generated, **kw), cap)
