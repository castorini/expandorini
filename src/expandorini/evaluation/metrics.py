"""Per-query and aggregate retrieval metrics over ``ir_measures``."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from itertools import islice

from expandorini.evaluation.trec import Run

Qrels = dict[str, dict[str, int]]


def _ir_measures():
    try:
        import ir_measures
    except ImportError as exc:  # pragma: no cover - exercised via extras
        raise RuntimeError('metrics need the eval extra: uv pip install "expandorini[eval]"') from exc
    return ir_measures


def parse_measures(names: Iterable[str]):
    ir_measures = _ir_measures()
    return [ir_measures.parse_measure(str(name)) for name in names]


class Evaluator:
    def __init__(
        self,
        measures: Iterable[str],
        qrels: Qrels,
        excluded: Mapping[str, Collection[str]] | None = None,
        *,
        run_transform: Callable[[Run], Run] | None = None,
        query_ids: Collection[str] | None = None,
    ):
        if not qrels:
            raise ValueError("evaluation requires at least one judged query in the selected query set")
        ir_measures = _ir_measures()
        self.query_ids = frozenset(qrels)
        measures = tuple(measures)
        if not measures:
            raise ValueError("evaluation requires at least one metric")
        self._pyserini_judged = {
            name: int(name.removeprefix("JudgedPyserini@"))
            for name in measures if name.startswith("JudgedPyserini@")
        }
        if any(cutoff <= 0 for cutoff in self._pyserini_judged.values()):
            raise ValueError("JudgedPyserini requires a positive cutoff")
        self.measures = parse_measures(name for name in measures if name not in self._pyserini_judged)
        self._evaluator = ir_measures.evaluator(self.measures, qrels) if self.measures else None
        self._qrels = qrels
        self._selected_queries = query_ids
        self._excluded = excluded or {}
        self._run_transform = run_transform

    def _apply_exclusions(self, run: Run) -> Run:
        if self._run_transform is not None:
            run = self._run_transform(run)
        if self._excluded:
            run = {
                qid: {
                    docid: score
                    for docid, score in docs.items()
                    if docid not in self._excluded.get(qid, ())
                }
                for qid, docs in run.items()
            }
        return {
            qid: docs for qid, docs in run.items()
            if docs and (self._selected_queries is None or qid in self._selected_queries)
        }

    def aggregate(self, run: Run) -> dict[str, float]:
        run = self._apply_exclusions(run)
        scores = (
            {str(measure): value for measure, value in self._evaluator.calc_aggregate(run).items()}
            if self._evaluator is not None else {}
        )
        for name, cutoff in self._pyserini_judged.items():
            pairs = [(qid, docid) for qid, docs in run.items() for docid in islice(docs, cutoff)]
            if not pairs:
                raise ValueError(f"{name} requires at least one retrieved document")
            scores[name] = sum(docid in self._qrels.get(qid, {}) for qid, docid in pairs) / len(pairs)
        return scores

    def per_query(self, run: Run) -> Iterator[tuple[str, str, float]]:
        if self._pyserini_judged:
            raise ValueError("JudgedPyserini is a run-level measure; select Judged for per-query output")
        for metric in self._evaluator.iter_calc(self._apply_exclusions(run)):
            yield str(metric.query_id), str(metric.measure), float(metric.value)

    def per_query_table(self, run: Run) -> dict[str, dict[str, float]]:
        table: dict[str, dict[str, float]] = {}
        for qid, measure, value in self.per_query(run):
            table.setdefault(qid, {})[measure] = value
        return table


def build_evaluator(
    measures: Iterable[str],
    qrels: Qrels,
    *,
    dataset: str | None = None,
    query_ids: Iterable[str] | None = None,
) -> Evaluator:
    """Select judged queries and apply dataset exclusions independently of run hits.

    By default every query in the qrels is evaluated, including queries with no
    retrieved documents. A subset must be supplied explicitly, for example the
    queries processed by a limited pipeline run.
    """
    if dataset is not None:
        from expandorini.benchmarks import benchmarks

        return benchmarks.get(dataset).build_evaluator(measures, qrels=qrels, query_ids=query_ids)
    from expandorini.benchmarks.protocols import EvaluationProtocol

    return EvaluationProtocol().build_evaluator(qrels, metrics=measures, query_ids=query_ids)
