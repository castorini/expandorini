from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from expandorini.benchmarks import benchmarks


@pytest.fixture
def native_source(monkeypatch):
    source = SimpleNamespace(
        get_topics=Mock(return_value={"native": {"title": "native query"}}),
        get_qrels=Mock(return_value={"native": {"document": 1}}),
    )
    monkeypatch.setitem(sys.modules, "pyserini.search", source)
    return source


@pytest.mark.parametrize("loader, source_name, content", [
    ("load_queries", "topics", "local\tlocal query\n"),
    ("load_qrels", "qrels", "local 0 document 2\n"),
])
def test_benchmark_requires_its_declared_local_file(tmp_path, monkeypatch, native_source, loader, source_name, content):
    monkeypatch.chdir(tmp_path)
    benchmark = benchmarks.get("rag24-raggy-dev")
    path = Path(getattr(benchmark, source_name)["path"])

    with pytest.raises(FileNotFoundError) as error:
        getattr(benchmark, loader)()
    assert error.value.filename == str(path)
    native_source.get_topics.assert_not_called()
    native_source.get_qrels.assert_not_called()

    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    loaded = getattr(benchmark, loader)()
    if source_name == "topics":
        assert [(q.qid, q.text) for q in loaded] == [("local", "local query")]
    else:
        assert loaded == {"local": {"document": 2}}
    native_source.get_topics.assert_not_called()
    native_source.get_qrels.assert_not_called()


@pytest.mark.parametrize("loader", ["load_queries", "load_qrels"])
@pytest.mark.parametrize("failure", ["import", "load", "iteration"])
def test_benchmark_does_not_switch_provider_after_irds_failure(monkeypatch, native_source, loader, failure):
    benchmark = benchmarks.get("beir-scifact")
    error = OSError("configured IR dataset failed")

    def failing_records():
        yield SimpleNamespace(query_id="q", text="partial query", doc_id="d", relevance=1)
        raise error

    if failure == "import":
        monkeypatch.setitem(sys.modules, "ir_datasets", None)
        expected = ModuleNotFoundError
    else:
        dataset = SimpleNamespace(queries_iter=failing_records, qrels_iter=failing_records)
        load = Mock(side_effect=error) if failure == "load" else Mock(return_value=dataset)
        monkeypatch.setitem(sys.modules, "ir_datasets", SimpleNamespace(load=load))
        expected = OSError

    with pytest.raises(expected) as raised:
        getattr(benchmark, loader)()
    if failure != "import":
        assert raised.value is error
    native_source.get_topics.assert_not_called()
    native_source.get_qrels.assert_not_called()


@pytest.mark.parametrize("loader, native_loader", [
    ("load_queries", "get_topics"), ("load_qrels", "get_qrels"),
])
def test_benchmark_propagates_selected_native_provider_errors(native_source, loader, native_loader):
    benchmark = replace(benchmarks.get("beir-scifact"), topics={"pyserini": "selected"}, qrels={"pyserini": "selected"})
    error = OSError("configured native dataset failed")
    getattr(native_source, native_loader).side_effect = error

    with pytest.raises(OSError) as raised:
        getattr(benchmark, loader)()
    assert raised.value is error
    getattr(native_source, native_loader).assert_called_once_with("selected")
