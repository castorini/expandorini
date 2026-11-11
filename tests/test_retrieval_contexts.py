import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from expandorini.cli import app
from expandorini.llm.base import ChatResult, Usage
from expandorini.retrieval.pyserini_local import PyseriniSearcher


def local_engine(monkeypatch, hits):
    backend = Mock()
    backend.search.return_value = hits
    backend.batch_search.return_value = {"0": hits}
    engine = object.__new__(PyseriniSearcher)
    engine.searcher = backend
    engine._lock = threading.Lock()
    monkeypatch.setattr("expandorini.retrieval.create_searcher", lambda *args, **kwargs: engine)
    return engine


@pytest.mark.parametrize("storage", ["raw", "lucene_document"])
def test_retrieved_contexts_reach_expansion_prompts(tmp_path, monkeypatch, storage):
    passages = ["First retrieved passage about volcanoes.", "Second retrieved passage about eruptions."]
    hits = []
    for i, passage in enumerate(passages, start=1):
        raw = json.dumps({"contents": passage})
        fields = {"raw": raw} if storage == "raw" else {
            "raw": None, "lucene_document": Mock(get=Mock(return_value=raw)),
        }
        hits.append(SimpleNamespace(docid=f"d{i}", score=4.0-i, **fields))
    hits.append(SimpleNamespace(docid="d3", score=1.0, raw=None))
    local_engine(monkeypatch, hits)
    llm = Mock(model="test-model")
    llm.complete_n.return_value = [ChatResult(f"Generated passage {i}", Usage(1, 2, 3), 0.1) for i in range(5)]
    monkeypatch.setattr("expandorini.llm.build_llm", lambda config: llm)
    topics = tmp_path / "queries.tsv"
    topics.write_text("q1\tvolcanoes\n")
    contexts = tmp_path / "contexts.jsonl"
    ranking = tmp_path / "run.txt"
    runner = CliRunner()

    retrieved = runner.invoke(app, [
        "retrieve", "--queries", str(topics), "--searcher", "pyserini", "--index", "fixture",
        "--k", "3", "--context-k", "3", "--out", str(ranking), "--contexts-out", str(contexts),
    ])
    assert retrieved.exit_code == 0, retrieved.output
    assert json.loads(contexts.read_text()) == {"qid": "q1", "contexts": passages}
    assert [line.split()[2] for line in ranking.read_text().splitlines()] == ["d1", "d2", "d3"]

    for route in ("saved", "live"):
        output = tmp_path / f"{route}.jsonl"
        args = [
            "run", "--method", "lamer", "--queries", str(topics), "--searcher", "pyserini",
            "--index", "fixture", "--out", str(output), "--no-progress",
        ]
        if route == "saved":
            args += ["--ctx-jsonl", str(contexts)]
        expanded = runner.invoke(app, args)
        assert expanded.exit_code == 0, expanded.output
        row = json.loads(output.read_text())
        assert row["metadata"]["n_contexts"] == 2
        assert row["n_llm_calls"] == len(row["generated"]) == 5
        prompt = "\n".join(message["content"] for message in llm.complete_n.call_args.args[0])
        assert all(passage in prompt for passage in passages)


@pytest.mark.parametrize("command", ["retrieve", "run"])
def test_document_access_errors_abort_context_workflows(tmp_path, monkeypatch, command):
    error = RuntimeError("stored passage access failed")
    document = Mock(get=Mock(side_effect=error))
    local_engine(monkeypatch, [SimpleNamespace(docid="d1", score=1.0, raw=None, lucene_document=document)])
    llm = Mock(model="test-model")
    monkeypatch.setattr("expandorini.llm.build_llm", lambda config: llm)
    topics = tmp_path / "queries.tsv"
    topics.write_text("q1\tvolcanoes\n")
    output = tmp_path / "output.jsonl"
    args = [command, "--queries", str(topics), "--searcher", "pyserini", "--index", "fixture"]
    if command == "retrieve":
        args += ["--contexts-out", str(output)]
    else:
        args += ["--method", "lamer", "--out", str(output), "--no-progress"]

    result = CliRunner().invoke(app, args)

    assert result.exit_code != 0
    assert result.exception is error
    assert not output.exists()
    llm.complete_n.assert_not_called()
