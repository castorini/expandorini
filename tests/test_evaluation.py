"""Evaluation regressions using tiny local runs and judgments (no downloads)."""

from dataclasses import replace
import json

import pytest
from typer.testing import CliRunner

pytest.importorskip("ir_measures", reason="install the eval extra to run scoring regressions")

from expandorini import cli
from expandorini.benchmarks import SelfMatchProtocol, benchmarks
from expandorini.evaluation import bright_exclusions
from expandorini.evaluation.metrics import build_evaluator
from expandorini.evaluation.trec import write_run
from expandorini.retrieval.base import Hit, Searcher


def test_cli_ir_coverage_respects_query_selection_and_per_query_output(tmp_path):
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("q1 0 d1 1\nq2 0 d2 1\nq3 0 d3 1\n")
    run = tmp_path / "run.txt"
    write_run(run, {"q1": {"d1": 2.0, "u1": 1.0}, "q2": {"d2": 1.0}, "qx": {"u2": 3.0, "u3": 2.0}})
    args = ["evaluate", "--qrels", str(qrels), "--run", str(run),
            "--metrics", "nDCG@1,Judged@2", "--eval-backend", "ir_measures"]
    runner = CliRunner()
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "queries=3" in result.output
    assert "nDCG@1=0.6667" in result.output
    assert "Judged@2=0.5000" in result.output
    assert "eval_backend=ir_measures" in result.output

    subset = tmp_path / "queries.tsv"
    subset.write_text("q1\tfirst\nqx\tunjudged\n")
    result = runner.invoke(cli.app, [*args, "--queries", str(subset)])
    assert result.exit_code == 0, result.output
    assert "queries=1" in result.output
    assert "nDCG@1=1.0000" in result.output
    assert "Judged@2=0.5000" in result.output

    output = tmp_path / "per_query.jsonl"
    result = runner.invoke(cli.app, [*args, "--queries", str(subset), "--per-query-out", str(output)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [(row["qid"], row["metrics"]) for row in rows] == [("q1", {"nDCG@1": 1.0, "Judged@2": 0.5})]


def test_cli_ir_coverage_supports_standalone_evaluation_and_empty_runs(tmp_path):
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("q1 0 d1 1\nq2 0 d2 1\n")
    run = tmp_path / "run.txt"
    write_run(run, {"q1": {"d1": 1.0}, "qx": {"u1": 1.0}})
    args = ["evaluate", "--qrels", str(qrels), "--run", str(run),
            "--metrics", "Judged@20", "--eval-backend", "ir_measures"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "Judged@20=0.5000" in result.output
    run.write_text("")
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "Judged@20=0.0000" in result.output


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("q1 0 d1 1\nq2 0 d2 1\n", encoding="utf-8")
    run = tmp_path / "run.txt"
    write_run(run, {"q1": {"d1": 1.0}})
    return qrels, run


def evaluate(qrels, run, *args):
    return CliRunner().invoke(cli.app, [
        "evaluate", "--qrels", str(qrels), "--run", str(run),
        "--metrics", "nDCG@10,R@100", "--eval-backend", "ir_measures", *args,
    ])


def test_missing_query_counts_as_zero_in_aggregate_and_per_query(inputs, tmp_path):
    qrels, run = inputs
    per_query = tmp_path / "scores.jsonl"
    result = evaluate(qrels, run, "--per-query-out", str(per_query))
    assert result.exit_code == 0, result.output
    assert "queries=2" in result.output
    assert "nDCG@10=0.5000" in result.output
    assert "R@100=0.5000" in result.output
    rows = {row["qid"]: row["metrics"] for row in map(json.loads, per_query.read_text().splitlines())}
    assert rows == {
        "q1": {"nDCG@10": 1.0, "R@100": 1.0},
        "q2": {"nDCG@10": 0.0, "R@100": 0.0},
    }


def test_multiple_runs_use_the_same_judged_query_set(inputs, tmp_path):
    qrels, run = inputs
    second = tmp_path / "second.txt"
    write_run(second, {"q2": {"d2": 1.0}})
    result = evaluate(qrels, run, "--run", str(second))
    assert result.exit_code == 0, result.output
    assert result.output.count("queries=2") == 2
    assert result.output.count("nDCG@10=0.5000") == 2


def test_empty_run_still_evaluates_all_judged_queries(inputs):
    qrels, run = inputs
    write_run(run, {})
    result = evaluate(qrels, run)
    assert result.exit_code == 0, result.output
    assert "queries=2" in result.output
    assert "nDCG@10=0.0000" in result.output
    assert "R@100=0.0000" in result.output


@pytest.mark.parametrize(("query_id", "score"), [("q1", "1.0000"), ("q2", "0.0000")])
def test_explicit_subset_keeps_selected_queries_even_without_hits(inputs, tmp_path, query_id, score):
    qrels, run = inputs
    queries = tmp_path / "subset.tsv"
    queries.write_text(f"{query_id}\tsample query\n", encoding="utf-8")
    result = evaluate(qrels, run, "--queries", str(queries))
    assert result.exit_code == 0, result.output
    assert "queries=1" in result.output
    assert f"nDCG@10={score}" in result.output


@pytest.mark.parametrize("contents", ["", "unjudged\tsample query\n"])
def test_subset_without_judged_queries_fails(inputs, tmp_path, contents):
    qrels, run = inputs
    queries = tmp_path / "subset.tsv"
    queries.write_text(contents, encoding="utf-8")
    result = evaluate(qrels, run, "--queries", str(queries))
    assert result.exit_code != 0
    assert "at least one judged query" in str(result.exception)


def test_arguana_self_matches_are_excluded_with_custom_qrels(inputs):
    qrels, run = inputs
    write_run(run, {"q1": {"q1": 2.0, "d1": 1.0}, "q2": {"q2": 2.0}})
    result = evaluate(qrels, run, "--dataset", "beir-arguana")
    assert result.exit_code == 0, result.output
    assert "queries=2" in result.output
    assert "nDCG@10=0.5000" in result.output


def test_bright_exclusions_are_loaded_and_applied(inputs, monkeypatch):
    qrels, run = inputs
    write_run(run, {"q1": {"excluded": 2.0, "d1": 1.0}})
    loaded = []

    def load(dataset):
        loaded.append(dataset)
        return {"q1": frozenset({"excluded"})}

    monkeypatch.setattr(bright_exclusions, "load_excluded_ids_for_split", load)
    result = evaluate(qrels, run, "--dataset", "bright-aops")
    assert result.exit_code == 0, result.output
    assert loaded == ["aops"]
    assert "nDCG@10=0.5000" in result.output


def test_required_exclusions_cannot_be_silently_skipped(inputs, monkeypatch):
    qrels, run = inputs

    def unavailable(dataset):
        raise RuntimeError("required exclusion data unavailable")

    monkeypatch.setattr(bright_exclusions, "load_excluded_ids_for_split", unavailable)
    result = evaluate(qrels, run, "--dataset", "bright-aops")
    assert result.exit_code != 0
    assert "required exclusion data unavailable" in str(result.exception)


@pytest.mark.parametrize("dataset", ["beir-arguana", "bright-aops"])
@pytest.mark.parametrize(("limit", "count", "score"), [(None, 2, "0.5000"), (1, 1, "1.0000")])
def test_pipeline_applies_exclusions_and_scores_its_processed_query_set(
    inputs, tmp_path, monkeypatch, dataset, limit, count, score,
):
    qrels, _run = inputs
    queries = tmp_path / "queries.tsv"
    # q3 has judgments but is outside the requested topics.
    queries.write_text("q1\tfirst\nq2\tsecond\n", encoding="utf-8")
    qrels.write_text(qrels.read_text() + "q3 0 d3 1\n", encoding="utf-8")
    benchmark = benchmarks.get(dataset)
    spec = replace(
        benchmark, topics={"path": str(queries)}, qrels={"path": str(qrels)},
        protocol=replace(benchmark.protocol, metrics=("nDCG@10",)),
    )
    monkeypatch.setattr(cli, "_benchmark", lambda _name: spec)
    if dataset.startswith("bright-"):
        monkeypatch.setattr(bright_exclusions, "load_excluded_ids_for_split", lambda _name: {
            "q1": frozenset({"q1"}), "q2": frozenset({"q2"}),
        })

    class LocalSearcher(Searcher):
        def search(self, query, k=100):
            if query == "first":
                return [Hit("q1", 2.0), Hit("d1", 1.0)]
            return [Hit("q2", 2.0)]

    monkeypatch.setattr(cli, "_build_searcher", lambda *args, **kwargs: LocalSearcher())
    args = [
        "pipeline", "--method", "direct", "--dataset", dataset, "--searcher", "pyserini",
        "--workdir", str(tmp_path / "pipeline"), "--eval-backend", "ir_measures",
    ]
    if limit is not None:
        args += ["--limit", str(limit)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert f"baseline: queries={count}  nDCG@10={score}" in result.output
    assert f"direct: queries={count}  nDCG@10={score}" in result.output


def test_python_evaluator_retains_queries_after_all_hits_are_excluded():
    evaluator = build_evaluator(
        ["nDCG@10"], {"q1": {"d1": 1}, "q2": {"d2": 1}}, dataset="beir-arguana",
        backend="ir_measures",
    )
    run = {"q1": {"q1": 1.0}, "q2": {"q2": 1.0}}
    assert evaluator.aggregate(run) == {"nDCG@10": 0.0}
    assert evaluator.per_query_table(run) == {
        "q1": {"nDCG@10": 0.0}, "q2": {"nDCG@10": 0.0},
    }


@pytest.mark.parametrize("command", ["evaluate", "pipeline", "retrieve"])
def test_cli_uses_benchmark_specific_document_normalization(inputs, tmp_path, monkeypatch, command):
    qrels, run = inputs
    queries = tmp_path / "queries.tsv"
    queries.write_text("q1\tfirst\nq2\tsecond\n", encoding="utf-8")
    benchmark = replace(
        benchmarks.get("beir-arguana"), topics={"path": str(queries)}, qrels={"path": str(qrels)},
        protocol=SelfMatchProtocol(metrics=("nDCG@10",), collapse_segments=True, segment_separator="::"),
    )
    monkeypatch.setattr(cli, "_benchmark", lambda _name: benchmark)

    class LocalSearcher(Searcher):
        def search(self, query, k=100):
            return [Hit("q1::self", 2.0), Hit("d1::segment", 1.0)] if query == "first" else []

    monkeypatch.setattr(cli, "_build_searcher", lambda *args, **kwargs: LocalSearcher())
    if command == "evaluate":
        write_run(run, {"q1": {"q1::self": 2.0, "d1::segment": 1.0}})
        result = evaluate(qrels, run, "--dataset", "beir-arguana")
    elif command == "pipeline":
        result = CliRunner().invoke(cli.app, [
            "pipeline", "--method", "direct", "--dataset", "beir-arguana", "--searcher", "pyserini",
            "--workdir", str(tmp_path / "pipeline"), "--eval-backend", "ir_measures",
        ])
    else:
        result = CliRunner().invoke(cli.app, [
            "retrieve", "--dataset", "beir-arguana", "--out", str(run),
        ])
    assert result.exit_code == 0, result.output
    if command == "retrieve":
        assert "::" not in run.read_text()
        assert " d1 " in run.read_text()
    else:
        assert "queries=2" in result.output
        assert "nDCG@10=0.5000" in result.output
