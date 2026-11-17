import json
from unittest.mock import Mock

from typer.testing import CliRunner

from expandorini import cli
from expandorini.benchmarks import Benchmark, IndexedCorpus, Registry
from expandorini.llm.base import ChatResult, Usage
from expandorini.retrieval.base import Hit, Searcher


def test_xthinkqe_cli_translates_retrieves_and_expands(tmp_path, monkeypatch):
    topics = tmp_path / "topics.tsv"
    topics.write_text("q1\tinformation retrieval\n")
    benchmark = Benchmark(
        name="local-clir", title="Local CLIR", topics={"path": str(topics)}, qrels={},
        corpus=IndexedCorpus(name="local-fa", indexes={"pyserini": "local-index"}, language="fa"),
    )
    registry = Registry("benchmark")
    registry.register(benchmark.name, benchmark)
    monkeypatch.setattr("expandorini.benchmarks.benchmarks", registry)
    searched = []

    class LocalSearcher(Searcher):
        def search(self, query, k=100):
            searched.append(query)
            return [Hit(f"d{len(searched)}", 1.0, f"متن {len(searched)}")]

    monkeypatch.setattr("expandorini.retrieval.create_searcher", lambda config: LocalSearcher())
    client = Mock(model="Qwen/Qwen3.5-9B")
    client.complete.return_value = ChatResult("بازیابی اطلاعات", Usage(10, 5, 15), 0.1)
    client.complete_n.side_effect = [
        [ChatResult(f"گسترش {round_index} {sample}", Usage(10, 5, 15), 0.1) for sample in range(2)]
        for round_index in range(3)
    ]
    monkeypatch.setattr("expandorini.llm.build_llm", lambda config: client)
    output = tmp_path / "expanded.jsonl"
    runner = CliRunner()
    result = runner.invoke(cli.app, [
        "run", "--method", "xthinkqe", "--dataset", benchmark.name,
        "--searcher", "pyserini", "--translate-to", "fa", "--translate-provider", "llm",
        "--param", "num_interaction=3", "--param", "gen_num=2",
        "--model", client.model, "--out", str(output), "--no-progress",
    ])

    assert result.exit_code == 0, result.output
    row, = [json.loads(line) for line in output.read_text().splitlines()]
    assert row["method"] == "xthinkqe" and row["model"] == client.model
    assert row["query"] == "information retrieval"
    assert row["n_llm_calls"] == 7 and len(row["generated"]) == 6
    assert row["usage"] == Usage(70, 35, 105).to_dict()
    assert searched[0] == "بازیابی اطلاعات"
    assert row["rounds"][0]["label"] == "translate"
    assert "expanded=1 fallbacks=0" in result.output
