"""Compatibility helpers delegating to registered benchmark protocols."""

from __future__ import annotations

from collections.abc import Iterable

def applies_to(dataset: str) -> bool:
    """Whether the benchmark provides a specialized exclusion hook."""
    from expandorini.benchmarks import EvaluationProtocol, benchmarks

    return dataset in benchmarks and type(benchmarks.get(dataset).protocol).load_exclusions is not EvaluationProtocol.load_exclusions


def load_exclusions(dataset: str, qids: Iterable[str]) -> dict[str, frozenset[str]]:
    from expandorini.benchmarks import benchmarks

    if dataset not in benchmarks:
        return {}
    return {qid: frozenset(docids) for qid, docids in benchmarks.get(dataset).protocol.load_exclusions(qids).items()}
