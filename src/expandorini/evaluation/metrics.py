"""Per-query and aggregate retrieval metrics."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from importlib.util import find_spec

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
        backend: str = "auto",
    ):
        if not qrels:
            raise ValueError("evaluation requires at least one judged query in the selected query set")
        if backend not in ("auto", "pyserini", "ir_measures"):
            raise ValueError(f"Unknown evaluation backend: {backend!r}")
        if backend == "auto":
            backend = "pyserini" if find_spec("pyserini") is not None else "ir_measures"
        self.backend = backend
        if find_spec(self.backend) is None:
            raise RuntimeError(f"Evaluation backend {self.backend!r} is not installed")
        self.query_ids = frozenset(qrels)
        measures = tuple(measures)
        if not measures:
            raise ValueError("evaluation requires at least one metric")
        self.measures = parse_measures(measures) if self.backend == "ir_measures" else measures
        self._evaluator = _ir_measures().evaluator(self.measures, qrels) if self.backend == "ir_measures" else None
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
        if self.backend == "pyserini":
            from expandorini.evaluation.pyserini import evaluate

            return {name: values["all"] for name, values in evaluate(self.measures, self._qrels, run).items()}
        return {str(measure): value for measure, value in self._evaluator.calc_aggregate(run).items()}

    def per_query(self, run: Run) -> Iterator[tuple[str, str, float]]:
        run = self._apply_exclusions(run)
        if self.backend == "pyserini":
            from expandorini.evaluation.pyserini import evaluate

            for name, values in evaluate(self.measures, self._qrels, run, per_query=True).items():
                for qid in self.query_ids:
                    yield qid, name, values[qid]
            return
        for metric in self._evaluator.iter_calc(run):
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
    backend: str = "auto",
) -> Evaluator:
    """Select judged queries and apply dataset exclusions independently of run hits.

    By default every query in the qrels is evaluated, including queries with no
    retrieved documents. A subset must be supplied explicitly, for example the
    queries processed by a limited pipeline run.
    """
    if dataset is not None:
        from expandorini.benchmarks import benchmarks

        return benchmarks.get(dataset).build_evaluator(measures, qrels=qrels, query_ids=query_ids, backend=backend)
    from expandorini.benchmarks.protocols import EvaluationProtocol

    return EvaluationProtocol().build_evaluator(qrels, metrics=measures, query_ids=query_ids, backend=backend)
