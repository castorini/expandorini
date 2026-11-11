"""Benchmark protocols use the same query set and rules through every scoring path."""

from dataclasses import replace
from types import SimpleNamespace
import sys

import pytest

from expandorini.benchmarks.base import Benchmark
from expandorini.benchmarks import benchmarks
from expandorini.benchmarks.protocols import BrightProtocol, EvaluationProtocol, SelfMatchProtocol
from expandorini.evaluation import bright_exclusions
from expandorini.evaluation.trec import read_run, write_run


@pytest.fixture
def benchmark(tmp_path):
    topics = tmp_path / "topics.tsv"
    topics.write_text("q1\tfirst query\nq2\tsecond query\n", encoding="utf-8")
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("q1 0 d1 1\nq2 0 d2 1\n", encoding="utf-8")
    corpus = SimpleNamespace(
        name="tiny-corpus", title="Tiny corpus", indexes={"pyserini": "tiny-index"}, language="en",
        index_for=lambda kind: {"pyserini": "tiny-index"}[kind],
    )
    return Benchmark(
        name="tiny", title="Tiny benchmark", corpus=corpus,
        topics={"path": str(topics)}, qrels={"path": str(qrels)},
        protocol=EvaluationProtocol(metrics=("nDCG@10",)),
    )


@pytest.fixture
def scoring():
    pytest.importorskip("ir_measures", reason="install the eval extra to run scoring regressions")


def test_benchmark_loads_topics_and_qrels_from_its_sources(benchmark):
    assert [(query.qid, query.text) for query in benchmark.load_queries()] == [
        ("q1", "first query"), ("q2", "second query"),
    ]
    assert benchmark.load_qrels() == {"q1": {"d1": 1}, "q2": {"d2": 1}}


def test_default_query_set_includes_missing_queries_in_both_scoring_paths(benchmark, scoring):
    run = {"q1": {"d1": 1.0}}
    evaluator = benchmark.build_evaluator(backend="ir_measures")

    assert benchmark.evaluate(run, backend="ir_measures") == {"nDCG@10": 0.5}
    assert evaluator.aggregate(run) == {"nDCG@10": 0.5}
    assert evaluator.per_query_table(run) == {"q1": {"nDCG@10": 1.0}, "q2": {"nDCG@10": 0.0}}
    assert evaluator.query_ids == frozenset({"q1", "q2"})


def test_standalone_protocol_enforces_the_same_rules_without_a_benchmark(scoring):
    protocol = SelfMatchProtocol(metrics=("nDCG@10",), collapse_segments=True)
    evaluator = protocol.build_evaluator({"q1": {"d1": 1}, "q2": {"d2": 1}}, backend="ir_measures")
    run = {"q1": {"q1#self": 2.0, "d1#segment": 1.0}}

    assert evaluator.aggregate(run) == {"nDCG@10": 0.5}
    assert evaluator.per_query_table(run) == {"q1": {"nDCG@10": 1.0}, "q2": {"nDCG@10": 0.0}}
    subset = protocol.build_evaluator({"q1": {"d1": 1}, "q2": {"d2": 1}}, query_ids=["q2"], backend="ir_measures")
    assert subset.aggregate(run) == {"nDCG@10": 0.0}


def test_explicit_subset_intersects_judgments_without_dropping_zero_hit_query(benchmark, scoring):
    evaluator = benchmark.build_evaluator(query_ids=["q2", "unjudged"], backend="ir_measures")

    assert evaluator.query_ids == frozenset({"q2"})
    assert evaluator.aggregate({"q1": {"d1": 1.0}}) == {"nDCG@10": 0.0}
    assert evaluator.per_query_table({}) == {"q2": {"nDCG@10": 0.0}}


@pytest.mark.parametrize("query_ids", [[], ["unjudged"]])
def test_empty_judged_subset_fails_before_loading_exclusions(benchmark, monkeypatch, query_ids):
    benchmark = replace(benchmark, protocol=BrightProtocol(split="aops"))

    def unexpected_load(_split):
        pytest.fail("exclusion data should not be loaded for an empty evaluation set")

    monkeypatch.setattr(bright_exclusions, "load_excluded_ids_for_split", unexpected_load)
    with pytest.raises(ValueError, match="at least one judged query"):
        benchmark.build_evaluator(query_ids=query_ids, backend="ir_measures")


def test_empty_qrels_override_does_not_reload_default_judgments(benchmark):
    with pytest.raises(ValueError, match="at least one judged query"):
        benchmark.build_evaluator(qrels={}, backend="ir_measures")


def test_empty_metric_selection_is_rejected(benchmark):
    with pytest.raises(ValueError, match="at least one metric"):
        benchmark.build_evaluator(metrics=[], backend="ir_measures")


def test_custom_qrels_and_metrics_keep_self_match_protocol(benchmark, scoring):
    benchmark = replace(benchmark, protocol=SelfMatchProtocol(metrics=("nDCG@10",)))
    run = {"custom": {"custom": 2.0, "relevant": 1.0}}

    assert benchmark.evaluate(run, ["R@1"], qrels={"custom": {"relevant": 1}}, backend="ir_measures") == {"R@1": 1.0}


def test_required_collapse_precedes_exclusions_for_aggregate_and_per_query(benchmark, scoring):
    benchmark = replace(benchmark, protocol=SelfMatchProtocol(
        metrics=("nDCG@10",), collapse_segments=True, segment_separator="::",
    ))
    run = {"q1": {"q1::self": 3.0, "d1::first": 1.0, "d1::second": 2.0}, "q2": {"q2::self": 1.0}}
    evaluator = benchmark.build_evaluator(collapse_segments=False, backend="ir_measures")

    assert evaluator.aggregate(run) == {"nDCG@10": 0.5}
    assert evaluator.per_query_table(run) == {"q1": {"nDCG@10": 1.0}, "q2": {"nDCG@10": 0.0}}
    assert "q1::self" in run["q1"]  # Scoring does not mutate the caller's run.


def test_caller_can_enable_additional_segment_collapse(benchmark, scoring):
    run = {"q1": {"d1#first": 1.0}}

    assert benchmark.evaluate(run, query_ids=["q1"], backend="ir_measures") == {"nDCG@10": 0.0}
    assert benchmark.evaluate(run, query_ids=["q1"], collapse_segments=True, backend="ir_measures") == {"nDCG@10": 1.0}


@pytest.mark.parametrize(("name", "judged_docid", "metric"), [
    ("rag24-raggy-dev", "d1", "nDCG@10"),
    ("rag24-test", "d1#second", "nDCG@20"),
    ("rag25-test", "d1#second", "nDCG@30"),
])
def test_registered_rag_protocol_preserves_evaluation_units_through_run_files(
    tmp_path, scoring, name, judged_docid, metric,
):
    topics = tmp_path / "topics.tsv"
    topics.write_text("q1\tfirst query\nq2\tsecond query\n", encoding="utf-8")
    qrels = tmp_path / "qrels.txt"
    qrels.write_text(f"q1 0 {judged_docid} 2\nq2 0 missing 2\n", encoding="utf-8")
    benchmark = replace(
        benchmarks.get(name), topics={"path": str(topics)}, qrels={"path": str(qrels)},
    )
    run = {"q1": {"d1#first": 2.0, "d1#second": 3.0, "d2#first": 1.0}}
    normalized = benchmark.protocol.normalize_run(run)
    path = tmp_path / "run.txt"
    write_run(path, normalized)
    saved = read_run(path)
    evaluator = benchmark.build_evaluator(query_ids=[q.qid for q in benchmark.load_queries()], backend="ir_measures")

    assert saved == normalized
    assert judged_docid in saved["q1"]
    assert benchmark.evaluate(run, backend="ir_measures")[metric] == 0.5
    assert evaluator.aggregate(saved)[metric] == 0.5
    assert evaluator.per_query_table(saved)["q2"][metric] == 0.0


def test_normalization_keeps_highest_segment_score_with_custom_separator():
    protocol = EvaluationProtocol(collapse_segments=True, segment_separator="::")
    run = {"q1": {"d1::one": 1.0, "d1::two": 3.0, "d2::one": 2.0}}

    assert protocol.normalize_run(run) == {"q1": {"d1": 3.0, "d2": 2.0}}


def test_bright_uses_configured_split_and_applies_exclusions_on_all_scoring_paths(
    benchmark, scoring, monkeypatch,
):
    loaded = []

    def load(split):
        loaded.append(split)
        return {"q1": frozenset({"blocked"}), "q2": frozenset({"blocked"})}

    monkeypatch.setattr(bright_exclusions, "load_excluded_ids_for_split", load)
    benchmark = replace(benchmark, protocol=BrightProtocol(metrics=("nDCG@10",), split="aops"))
    assert loaded == []  # Construction does not fetch optional benchmark resources.
    evaluator = benchmark.build_evaluator(backend="ir_measures")
    run = {"q1": {"blocked": 2.0, "d1": 1.0}, "q2": {"blocked": 1.0}}

    assert loaded == ["aops"]
    assert evaluator.aggregate(run) == {"nDCG@10": 0.5}
    assert evaluator.per_query_table(run) == {"q1": {"nDCG@10": 1.0}, "q2": {"nDCG@10": 0.0}}


def test_required_exclusion_load_failure_is_not_silently_ignored(benchmark, monkeypatch):
    def unavailable(_split):
        raise RuntimeError("exclusions unavailable")

    monkeypatch.setattr(bright_exclusions, "load_excluded_ids_for_split", unavailable)
    benchmark = replace(benchmark, protocol=BrightProtocol(split="leetcode"))

    with pytest.raises(RuntimeError, match="exclusions unavailable"):
        benchmark.build_evaluator(backend="ir_measures")


def test_split_loader_is_lazy_cached_and_filters_placeholder_ids(monkeypatch):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"id": "q1", "excluded_ids": ["blocked", "N/A", ""]}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    bright_exclusions.load_excluded_ids_for_split.cache_clear()
    bright_exclusions.load_excluded_ids.cache_clear()
    try:
        assert bright_exclusions.load_excluded_ids_for_split("aops") == {"q1": frozenset({"blocked"})}
        assert bright_exclusions.load_excluded_ids("bright-aops") == {"q1": frozenset({"blocked"})}
        assert calls == [(("xlangai/BRIGHT", "examples"), {"split": "aops"})]
        with pytest.raises(ValueError, match="unsupported BRIGHT exclusion split"):
            bright_exclusions.load_excluded_ids_for_split("unrecognized")
        assert len(calls) == 1
    finally:
        bright_exclusions.load_excluded_ids_for_split.cache_clear()
        bright_exclusions.load_excluded_ids.cache_clear()


def test_compatibility_properties_forward_corpus_and_protocol_settings(benchmark):
    assert benchmark.index_for("pyserini") == "tiny-index"
    assert benchmark.pyserini_index == "tiny-index"
    assert benchmark.castorini_index is None
    assert benchmark.language == "en"
    assert benchmark.eval_metrics == ("nDCG@10",)
    assert benchmark.collapse_segments is False


def test_legacy_exclusion_helpers_follow_custom_registered_protocol(benchmark, monkeypatch):
    from expandorini.benchmarks import Registry
    from expandorini.evaluation import exclusions

    registry = Registry("benchmark")
    registry.register("custom", replace(benchmark, protocol=SelfMatchProtocol()))
    registry.register("standard", benchmark)
    monkeypatch.setattr("expandorini.benchmarks.benchmarks", registry)
    assert exclusions.applies_to("custom")
    assert exclusions.load_exclusions("custom", ["q1"]) == {"q1": frozenset({"q1"})}
    assert not exclusions.applies_to("standard")
    assert exclusions.load_exclusions("standard", ["q1"]) == {}
    assert not exclusions.applies_to("unknown")
    assert exclusions.load_exclusions("unknown", ["q1"]) == {}
