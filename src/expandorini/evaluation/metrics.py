"""Per-query and aggregate retrieval metrics over ``ir_measures``."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping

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
    ):
        ir_measures = _ir_measures()
        self.measures = parse_measures(measures)
        self._evaluator = ir_measures.evaluator(self.measures, qrels)
        self._excluded = excluded or {}

    def _apply_exclusions(self, run: Run) -> Run:
        if self._excluded:
            run = {
                qid: {
                    docid: score
                    for docid, score in docs.items()
                    if docid not in self._excluded.get(qid, ())
                }
                for qid, docs in run.items()
            }
        return {qid: docs for qid, docs in run.items() if docs}

    def aggregate(self, run: Run) -> dict[str, float]:
        run = self._apply_exclusions(run)
        return {str(measure): value for measure, value in self._evaluator.calc_aggregate(run).items()}

    def per_query(self, run: Run) -> Iterator[tuple[str, str, float]]:
        for metric in self._evaluator.iter_calc(self._apply_exclusions(run)):
            yield str(metric.query_id), str(metric.measure), float(metric.value)

    def per_query_table(self, run: Run) -> dict[str, dict[str, float]]:
        table: dict[str, dict[str, float]] = {}
        for qid, measure, value in self.per_query(run):
            table.setdefault(qid, {})[measure] = value
        return table
