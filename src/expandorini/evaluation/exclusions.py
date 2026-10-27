"""The single eval-time exclusion filter."""

from __future__ import annotations

from collections.abc import Iterable

from expandorini.evaluation.bright_exclusions import applies_to as _bright_applies_to
from expandorini.evaluation.bright_exclusions import load_excluded_ids

_SELF_MATCH = frozenset({"beir-arguana"})


def applies_to(dataset: str) -> bool:
    return _bright_applies_to(dataset) or dataset in _SELF_MATCH


def load_exclusions(dataset: str, qids: Iterable[str]) -> dict[str, frozenset[str]]:
    if dataset in _SELF_MATCH:
        return {str(q): frozenset({str(q)}) for q in qids}
    return load_excluded_ids(dataset)
