"""Regression checks for query coverage, dataset protocols, and retrieval depth."""

import json

import pytest
from typer.testing import CliRunner

from expandorini import Query
from expandorini.cli import app
from expandorini.retrieval.base import Hit


def invoke(*args):
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result.output


def test_evaluate_counts_missing_queries_as_zero(tmp_path):
    pytest.importorskip("ir_measures")
    qrels = tmp_path / "qrels.txt"
    run = tmp_path / "run.txt"
    per_query = tmp_path / "metrics.jsonl"
    qrels.write_text("q1 0 relevant 1\nq2 0 other 1\n")
    run.write_text("q1 Q0 relevant 1 2.0 test\n")

    output = invoke("evaluate", "--run", str(run), "--qrels", str(qrels),
                    "--metrics", "nDCG@10", "--per-query-out", str(per_query))

    assert "queries=2" in output
    assert "nDCG@10=0.5000" in output
    rows = {row["qid"]: row for row in map(json.loads, per_query.read_text().splitlines())}
    assert rows["q2"]["metrics"]["nDCG@10"] == 0.0


def test_evaluate_applies_arguana_self_exclusion_before_cutoff(tmp_path):
    pytest.importorskip("ir_measures")
    qrels = tmp_path / "qrels.txt"
    run = tmp_path / "run.txt"
    qrels.write_text("q1 0 relevant 1\n")
    run.write_text("q1 Q0 q1 1 2.0 test\nq1 Q0 relevant 2 1.0 test\n")

    output = invoke("evaluate", "--run", str(run), "--qrels", str(qrels),
                    "--dataset", "beir-arguana", "--metrics", "nDCG@1")

    assert "nDCG@1=1.0000" in output


def test_evaluate_applies_bright_exclusions(tmp_path, monkeypatch):
    pytest.importorskip("ir_measures")
    from expandorini.evaluation import exclusions

    monkeypatch.setattr(exclusions, "load_excluded_ids", lambda dataset: {"q1": frozenset({"excluded"})})
    qrels = tmp_path / "qrels.txt"
    run = tmp_path / "run.txt"
    qrels.write_text("q1 0 relevant 1\n")
    run.write_text("q1 Q0 excluded 1 2.0 test\nq1 Q0 relevant 2 1.0 test\n")

    output = invoke("evaluate", "--run", str(run), "--qrels", str(qrels),
                    "--dataset", "bright-aops", "--metrics", "nDCG@1")

    assert "nDCG@1=1.0000" in output


def test_pipeline_applies_dataset_exclusions(tmp_path, monkeypatch):
    pytest.importorskip("ir_measures")
    import expandorini.cli as cli
    import expandorini.retrieval as retrieval

    class FakeSearcher:
        def batch_search(self, queries, k=1000):
            return [[Hit("q1", 2.0), Hit("relevant", 1.0)] for _ in queries]

    monkeypatch.setattr(cli, "_load_queries", lambda *args: [Query("q1", "query")])
    monkeypatch.setattr(cli, "_load_qrels_source", lambda *args: {"q1": {"relevant": 1}})
    monkeypatch.setattr(retrieval, "create_searcher", lambda *args: FakeSearcher())

    output = invoke("pipeline", "--method", "direct", "--dataset", "beir-arguana",
                    "--searcher", "pyserini", "--workdir", str(tmp_path / "pipeline"))

    assert output.count("nDCG@10=1.0000") == 2


def test_retrieve_honors_run_depth_independently_of_context_depth(tmp_path, monkeypatch):
    import expandorini.cli as cli

    class FakeSearcher:
        def batch_search(self, queries, k, num_threads):
            return [[Hit(f"d{i}", float(20 - i), f"passage {i}") for i in range(k)] for _ in queries]

    monkeypatch.setattr(cli, "_build_searcher", lambda *args: FakeSearcher())
    queries = tmp_path / "queries.tsv"
    run = tmp_path / "run.txt"
    contexts = tmp_path / "contexts.jsonl"
    queries.write_text("q1\tquery\n")

    invoke("retrieve", "--queries", str(queries), "--k", "2", "--context-k", "5",
           "--out", str(run), "--contexts-out", str(contexts))

    assert len(run.read_text().splitlines()) == 2
    assert len(json.loads(contexts.read_text())["contexts"]) == 5


def test_pipeline_respects_retrieval_config_and_records_model(tmp_path, monkeypatch):
    pytest.importorskip("ir_measures")
    import expandorini.cli as cli
    import expandorini.retrieval as retrieval

    observed = {}

    class FakeSearcher:
        def batch_search(self, queries, k=1000):
            observed["depth"] = k
            return [[Hit("relevant", 1.0)] for _ in queries]

    def build_searcher(config):
        observed["config"] = config
        return FakeSearcher()

    monkeypatch.setattr(cli, "_load_queries", lambda *args: [Query("q1", "query")])
    monkeypatch.setattr(cli, "_load_qrels_source", lambda *args: {"q1": {"relevant": 1}})
    monkeypatch.setattr(retrieval, "create_searcher", build_searcher)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("retrieval:\n  searcher: pyserini\n  index: /tmp/custom-index\n"
                           "  k1: 1.7\n  b: 0.2\n  rm3: true\n  k: 7\n")

    invoke("pipeline", "--method", "direct", "--dataset", "dl19",
           "--config", str(config_path), "--workdir", str(tmp_path / "pipeline"))

    assert observed["config"].searcher == "pyserini"
    assert observed["config"].index == "/tmp/custom-index"
    assert observed["config"].k1 == 1.7
    assert observed["config"].b == 0.2
    assert observed["config"].rm3 is True
    assert observed["depth"] == 7
    row = json.loads((tmp_path / "pipeline" / "expansions.jsonl").read_text())
    assert row["model"] == ""


def test_run_preserves_explicit_index_over_dataset_default(tmp_path, monkeypatch):
    import expandorini.registry as registry

    observed = {}
    original = registry.create_method

    def create_method(*args, **kwargs):
        runner = original(*args, **kwargs)
        observed["retrieval"] = runner.cfg.retrieval
        return runner

    monkeypatch.setattr(registry, "create_method", create_method)
    queries = tmp_path / "queries.tsv"
    queries.write_text("q1\tquery\n")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("retrieval:\n  searcher: pyserini\n  index: /tmp/custom-index\n")

    invoke("run", "--method", "direct", "--queries", str(queries),
           "--dataset", "rag24-raggy-dev", "--config", str(config_path),
           "--out", str(tmp_path / "results.jsonl"), "--no-progress")

    assert observed["retrieval"].searcher == "pyserini"
    assert observed["retrieval"].index == "/tmp/custom-index"
