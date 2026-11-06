"""A benchmark binds query and judgment sources to a corpus and evaluation protocol."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from expandorini.benchmarks.protocols import EvaluationProtocol

if TYPE_CHECKING:
    from expandorini.benchmarks.corpus import Corpus
    from expandorini.evaluation.metrics import Evaluator, Qrels
    from expandorini.evaluation.trec import Run
    from expandorini.methods.base import Query


@dataclass(frozen=True)
class Benchmark:
    name: str
    title: str
    corpus: Corpus
    topics: dict[str, Any]
    qrels: dict[str, Any]
    protocol: EvaluationProtocol = field(default_factory=EvaluationProtocol)
    nuggets: dict[str, Any] = field(default_factory=dict)
    k1: float = 0.9
    b: float = 0.4
    notes: str = ""

    def load_queries(self) -> list[Query]:
        from expandorini.evaluation.datasets import load_topics

        return load_topics(self.topics)

    def load_qrels(self) -> Qrels:
        from expandorini.evaluation.qrels import load_qrels

        return load_qrels(self.qrels)

    def build_evaluator(
        self,
        metrics: Iterable[str] | None = None,
        *,
        qrels: Qrels | None = None,
        query_ids: Iterable[str] | None = None,
        collapse_segments: bool = False,
        backend: str = "auto",
    ) -> Evaluator:
        """Build an evaluator over all judged queries, or an explicitly selected subset.

        Judgments and query selection never depend on the run's retrieved hits.
        A custom qrels mapping replaces the source but retains the benchmark protocol.
        """
        return self.protocol.build_evaluator(
            self.load_qrels() if qrels is None else qrels,
            metrics=metrics,
            query_ids=query_ids,
            collapse_segments=collapse_segments,
            backend=backend,
        )

    def evaluate(
        self,
        run: Run,
        metrics: Iterable[str] | None = None,
        *,
        qrels: Qrels | None = None,
        query_ids: Iterable[str] | None = None,
        collapse_segments: bool = False,
        backend: str = "auto",
    ) -> dict[str, float]:
        """Score a run using this benchmark's normalization, exclusions, and query set."""
        return self.build_evaluator(
            metrics,
            qrels=qrels,
            query_ids=query_ids,
            collapse_segments=collapse_segments,
            backend=backend,
        ).aggregate(run)

    def index_for(self, searcher_kind: str) -> str:
        return self.corpus.index_for(searcher_kind)

    @property
    def castorini_index(self) -> str | None:
        return self.corpus.indexes.get("castorini")

    @property
    def pyserini_index(self) -> str | None:
        return self.corpus.indexes.get("pyserini")

    @property
    def language(self) -> str | None:
        return self.corpus.language

    @property
    def eval_metrics(self) -> tuple[str, ...]:
        return self.protocol.metrics

    @property
    def collapse_segments(self) -> bool:
        return self.protocol.collapse_segments
