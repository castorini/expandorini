import pytest
from typer.testing import CliRunner

from expandorini import cli
from expandorini.benchmarks import Benchmark, EvaluationProtocol, IndexedCorpus, Registry
from expandorini.evaluation.trec import read_run
from expandorini.retrieval.base import Hit, Searcher


@pytest.mark.parametrize("collapse_segments", [False, True])
def test_pipeline_reports_the_same_scores_as_evaluating_its_saved_runs(tmp_path, monkeypatch, collapse_segments):
    topics = tmp_path / "topics.tsv"
    topics.write_text("q1\tretrieved\nq2\tempty\n", encoding="utf-8")
    qrels = tmp_path / "qrels.txt"
    relevant, irrelevant = ("a", "z") if collapse_segments else ("a#0", "z#0")
    qrels.write_text(f"q1 0 {relevant} 1\nq1 0 {irrelevant} 0\nq2 0 missing 1\n", encoding="utf-8")
    benchmark = Benchmark(
        name="local-pipeline", title="Local pipeline",
        corpus=IndexedCorpus(name="local", indexes={"pyserini": "local-index"}),
        topics={"path": str(topics)}, qrels={"path": str(qrels)},
        protocol=EvaluationProtocol(metrics=("nDCG@1", "AP", "R@2"), collapse_segments=collapse_segments),
    )
    registry = Registry("benchmark")
    registry.register(benchmark.name, benchmark)
    monkeypatch.setattr("expandorini.benchmarks.benchmarks", registry)

    class LocalSearcher(Searcher):
        def search(self, query, k=100):
            if query == "empty":
                return []
            return [Hit("a#0", 0.12345649), Hit("z#0", 0.12345601), Hit("a#1", 0.01)][:k]

    monkeypatch.setattr("expandorini.retrieval.create_searcher", lambda *args, **kwargs: LocalSearcher())
    workdir = tmp_path / "pipeline"
    runner = CliRunner()
    pipeline = runner.invoke(cli.app, [
        "pipeline", "--method", "direct", "--dataset", benchmark.name,
        "--searcher", "pyserini", "--eval-backend", "ir_measures", "--workdir", str(workdir),
    ])
    assert pipeline.exit_code == 0, pipeline.output

    for name in ("baseline", "direct"):
        run = workdir / f"run.{name}.txt"
        evaluation = runner.invoke(cli.app, [
            "evaluate", "--dataset", benchmark.name, "--run", str(run),
            "--eval-backend", "ir_measures",
        ])
        assert evaluation.exit_code == 0, evaluation.output
        evaluated_line = next(line.split(": ", 1)[1] for line in evaluation.output.splitlines() if line.startswith(f"{run}: "))
        pipeline_line = next(line.split(": ", 1)[1] for line in pipeline.output.splitlines() if line.startswith(f"{name}: queries="))
        evaluated_scores = dict(token.rsplit("=", 1) for token in evaluated_line.split())
        pipeline_scores = dict(token.rsplit("=", 1) for token in pipeline_line.split())
        assert pipeline_scores == evaluated_scores == {
            "queries": "2", "AP": "0.2500", "R@2": "0.5000", "nDCG@1": "0.0000",
        }
        expected_ids = {"a", "z"} if collapse_segments else {"a#0", "a#1", "z#0"}
        assert set(read_run(run)["q1"]) == expected_ids
