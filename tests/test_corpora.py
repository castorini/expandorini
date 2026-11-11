"""Corpus adapters are lazy and preserve document identity and useful text."""

from collections import namedtuple
import json
import sys
from types import SimpleNamespace

import pytest

from expandorini.benchmarks.corpus import Document, IndexedCorpus, IRDatasetsCorpus, JsonlCorpus


def test_index_reference_expands_environment_and_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("EXPANDORINI_TEST_INDEX", "/tmp/test-index")
    corpus = IndexedCorpus(name="example", indexes={"pyserini": "${EXPANDORINI_TEST_INDEX}/docs"})
    assert corpus.index_for("pyserini") == "/tmp/test-index/docs"
    with pytest.raises(ValueError, match="no 'faiss' index; available backends: pyserini"):
        corpus.index_for("faiss")


def test_jsonl_streams_documents_and_looks_up_ids(tmp_path):
    path = tmp_path / "docs.jsonl"
    rows = [
        {"docid": "d1", "title": "Title", "text": "Body"},
        {"id": 0, "contents": "Second body"},
        {"id": "d3", "title": "Title only"},
    ]
    path.write_text("\n" + "\n\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    corpus = JsonlCorpus(name="local", path=path)
    assert list(corpus.iter_documents()) == [
        Document("d1", "Title\nBody", "Title"),
        Document("0", "Second body"),
        Document("d3", "Title only", "Title only"),
    ]
    assert corpus.get_document("0") == Document("0", "Second body")
    assert corpus.get_document("absent") is None


def test_jsonl_defers_io_and_reports_bad_rows_during_iteration(tmp_path):
    path = tmp_path / "docs.jsonl"
    corpus = JsonlCorpus(name="local", path=path)
    documents = corpus.iter_documents()
    path.write_text('{"id":"first","text":"valid"}\n{"id":"bad","text":42}\n', encoding="utf-8")
    assert next(documents) == Document("first", "valid")
    with pytest.raises(ValueError, match=r"docs.jsonl:2: text/contents must be a string"):
        next(documents)


@pytest.mark.parametrize("row", [[], {"text": "no ID"}, {"id": "d"}, {"id": "d", "title": 1}])
def test_jsonl_rejects_invalid_document_contract(tmp_path, row):
    path = tmp_path / "docs.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"docs.jsonl:1:"):
        list(JsonlCorpus(name="local", path=path).iter_documents())


def test_ir_datasets_is_lazy_and_shares_document_normalization(monkeypatch):
    record_type = namedtuple("Record", ["doc_id", "title", "body"])
    record = record_type("d1", "Title", "Body")
    calls = []

    class Store:
        def get(self, docid):
            return {record.doc_id: record}[docid]

    dataset = SimpleNamespace(has_docs=lambda: True, docs_iter=lambda: iter([record]), docs_store=Store)
    monkeypatch.setitem(sys.modules, "ir_datasets", SimpleNamespace(load=lambda dataset_id: calls.append(dataset_id) or dataset))
    corpus = IRDatasetsCorpus(name="example", dataset_id="example/test")
    documents = corpus.iter_documents()
    assert calls == []
    expected = Document("d1", "Title\nBody", "Title")
    assert list(documents) == [expected]
    assert corpus.get_document("d1") == expected
    assert corpus.get_document("missing") is None
    assert calls == ["example/test"]


def test_ir_datasets_uses_dataset_defined_text_composition(monkeypatch):
    record = SimpleNamespace(doc_id="d1", title="Title", text="Body", default_text=lambda: "Title: Body (extra field)")
    dataset = SimpleNamespace(has_docs=lambda: True, docs_iter=lambda: iter([record]))
    monkeypatch.setitem(sys.modules, "ir_datasets", SimpleNamespace(load=lambda _: dataset))
    corpus = IRDatasetsCorpus(name="example", dataset_id="example")
    assert list(corpus.iter_documents()) == [Document("d1", "Title: Body (extra field)", "Title")]


def test_ir_datasets_loading_errors_are_not_reported_as_missing_documents(monkeypatch):
    def fail(_):
        raise KeyError("unregistered dataset")

    monkeypatch.setitem(sys.modules, "ir_datasets", SimpleNamespace(load=fail))
    with pytest.raises(KeyError, match="unregistered dataset"):
        IRDatasetsCorpus(name="example", dataset_id="unknown").get_document("d1")


def test_ir_datasets_missing_extra_is_reported_on_access_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "ir_datasets", None)
    corpus = IRDatasetsCorpus(name="example", dataset_id="example")
    with pytest.raises(RuntimeError, match="needs the 'datasets' extra"):
        next(corpus.iter_documents())


def test_indexed_corpus_constructs_searcher_lazily_once(monkeypatch):
    calls = []
    searcher = SimpleNamespace(doc=lambda docid: {"d1": "Body"}.get(docid))

    def create_searcher(**kwargs):
        calls.append(kwargs)
        return searcher

    monkeypatch.setattr("expandorini.retrieval.create_searcher", create_searcher)
    corpus = IndexedCorpus(name="example", indexes={"pyserini": "example-index"})
    assert calls == []
    assert corpus.get_document("d1") == Document("d1", "Body")
    assert corpus.get_document("absent") is None
    assert calls == [{"kind": "pyserini", "index": "example-index"}]
    with pytest.raises(NotImplementedError, match="index only"):
        corpus.iter_documents()


def test_indexed_corpus_accepts_injected_searcher_and_preserves_empty_documents():
    searcher = SimpleNamespace(doc=lambda _: "")
    assert IndexedCorpus(name="example", searcher=searcher).get_document("d1") == Document("d1", "")


def test_indexed_corpus_without_index_errors_on_access():
    corpus = IndexedCorpus(name="unavailable")
    with pytest.raises(ValueError, match="available backends: none"):
        corpus.get_document("d1")
