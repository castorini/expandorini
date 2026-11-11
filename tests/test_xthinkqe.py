import json
from unittest.mock import Mock

from typer.testing import CliRunner

from expandorini import cli
from expandorini.benchmarks import Benchmark, IndexedCorpus, Registry
from expandorini.llm.base import ChatResult, Usage
from expandorini.retrieval.base import Hit, Searcher


def test_xthinkqe_cli_translates_retrieves_and_expands_with_renamed_resources(tmp_path, monkeypatch):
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

    def searcher(config):
        assert config.index == "local-index" and config.language == "fa"
        assert config.k1 == 0.9 and config.b == 0.4
        return LocalSearcher()

    monkeypatch.setattr("expandorini.retrieval.create_searcher", searcher)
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
        "--model", client.model, "--out", str(output), "--no-progress",
    ])

    assert result.exit_code == 0, result.output
    row, = [json.loads(line) for line in output.read_text().splitlines()]
    assert row["method"] == "xthinkqe" and row["model"] == client.model
    assert row["query"] == "information retrieval"
    assert row["metadata"]["prompt_id"] == "xthinkqe.v1"
    assert row["metadata"]["language"] == "fa" and row["metadata"]["rounds"] == 3
    assert row["n_llm_calls"] == 7 and len(row["generated"]) == 6
    assert row["usage"] == Usage(70, 35, 105).to_dict()
    assert searched[0] == "بازیابی اطلاعات" and len(searched) == 3
    assert client.complete.call_count == 1 and client.complete_n.call_count == 3
    assert row["rounds"][0]["label"] == "translate"
    assert "expanded=1 fallbacks=0" in result.output
    methods = runner.invoke(cli.app, ["methods"])
    prompts = runner.invoke(cli.app, ["prompts", "list"])
    assert methods.exit_code == prompts.exit_code == 0
    assert "xthinkqe" in methods.output and "thinkxqe" not in methods.output
    assert "xthinkqe.v1" in prompts.output and "thinkxqe.v1" not in prompts.output
