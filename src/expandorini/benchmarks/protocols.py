"""Reusable evaluation rules, independent of benchmark names and corpora."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from expandorini.evaluation.metrics import Evaluator, Qrels
    from expandorini.evaluation.trec import Run


@dataclass(frozen=True)
class EvaluationProtocol:
    metrics: tuple[str, ...] = ("nDCG@10", "R@100", "R@1000")
    collapse_segments: bool = False
    segment_separator: str = "#"

    def load_exclusions(self, query_ids: Iterable[str]) -> Mapping[str, Collection[str]]:
        """Return document IDs that must be removed for each judged query."""
        return {}

    def build_evaluator(
        self,
        qrels: Qrels,
        *,
        metrics: Iterable[str] | None = None,
        query_ids: Iterable[str] | None = None,
        collapse_segments: bool = False,
        backend: str = "auto",
    ) -> Evaluator:
        """Enforce this protocol over all judged queries or an explicit subset."""
        from expandorini.evaluation.metrics import Evaluator

        selected = None
        if query_ids is not None:
            selected = {str(qid) for qid in query_ids}
            qrels = {qid: rels for qid, rels in qrels.items() if qid in selected}
        if not qrels:
            raise ValueError("evaluation requires at least one judged query in the selected query set")
        measures = tuple(self.metrics if metrics is None else metrics)
        if not measures:
            raise ValueError("evaluation requires at least one metric")
        excluded = self.load_exclusions(qrels)
        return Evaluator(
            measures,
            qrels,
            excluded=excluded,
            run_transform=partial(self.normalize_run, collapse_segments=collapse_segments),
            query_ids=selected,
            backend=backend,
        )

    def normalize_run(self, run: Run, *, collapse_segments: bool = False) -> Run:
        """Apply required document normalization, plus any explicitly requested collapse.

        A false caller flag cannot disable a benchmark's required segment collapse.
        Exclusions are applied by the evaluator after document normalization.
        Overrides should leave the input untouched and be idempotent, since a
        saved, normalized run may be evaluated again later.
        """
        if not (self.collapse_segments or collapse_segments):
            return run
        if not self.segment_separator:
            raise ValueError("segment_separator must be nonempty when collapsing segments")
        from expandorini.retrieval.segments import collapse_run

        return collapse_run(run, sep=self.segment_separator)


@dataclass(frozen=True)
class SelfMatchProtocol(EvaluationProtocol):
    """Exclude a query's own document from its retrieval results."""

    def load_exclusions(self, query_ids: Iterable[str]) -> Mapping[str, Collection[str]]:
        return {str(qid): frozenset({str(qid)}) for qid in query_ids}


@dataclass(frozen=True)
class BrightProtocol(EvaluationProtocol):
    """Apply BRIGHT's query-specific excluded document IDs for a configured split."""

    split: str = field(kw_only=True)

    def load_exclusions(self, query_ids: Iterable[str]) -> Mapping[str, Collection[str]]:
        from expandorini.evaluation.bright_exclusions import load_excluded_ids_for_split

        excluded = load_excluded_ids_for_split(self.split)
        return {str(qid): excluded[str(qid)] for qid in query_ids if str(qid) in excluded}
