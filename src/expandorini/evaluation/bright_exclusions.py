"""BRIGHT's ``excluded_ids`` protocol."""

from __future__ import annotations

from functools import cache

_SPLITS = {
    "bright-aops": "aops",
    "bright-leetcode": "leetcode",
    "bright-theoremqa-questions": "theoremqa_questions",
}


def applies_to(dataset: str) -> bool:
    return dataset in _SPLITS


@cache
def load_excluded_ids(dataset: str) -> dict[str, frozenset[str]]:
    split = _SPLITS.get(dataset)
    if split is None:
        return {}
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"{dataset} needs BRIGHT's excluded_ids, which requires the 'datasets' package"
        ) from exc
    rows = load_dataset("xlangai/BRIGHT", "examples", split=split)
    return {
        str(row["id"]): frozenset(i for i in row["excluded_ids"] if i and i != "N/A")
        for row in rows
    }
