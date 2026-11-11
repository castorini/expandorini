from dataclasses import replace
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
from typer.testing import CliRunner

from expandorini.benchmarks import Registry, benchmarks
from expandorini.benchmarks import neuclir
from expandorini.cli import app


def test_prepare_neuclir_cli_loads_evaluable_inputs_and_publishes_only_valid_indexes(tmp_path, monkeypatch):
    pytest.importorskip("ir_measures")
    docids = ["00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"]
    topics = "\n".join(json.dumps({
        "topic_id": qid, "topics": [{"lang": "eng", "source": "original", "topic_title": f"query {qid}"}],
        "description": "first\nsecond",
    }).replace("\\n", "\n") for qid in (300, 301)).encode()
    qrels = "".join(f"{qid} fas fas {gain}\n{qid} fas {docid} {gain}\n"
                    for qid, docid, gain in zip((300, 301), docids, (1, 3), strict=True)).encode()
    corpus = gzip.compress("".join(json.dumps({"id": docid, "title": "title", "text": "body"}) + "\n"
                                    for docid in docids).encode(), mtime=0)
    monkeypatch.setattr(neuclir, "_TOPICS_SHA256", hashlib.sha256(topics).hexdigest())
    monkeypatch.setattr(neuclir, "_QRELS_SHA256", {"fa": hashlib.sha256(qrels).hexdigest()})
    monkeypatch.setattr(neuclir, "_CORPORA", {"fa": {
        "code": "fas", "sha256": hashlib.sha256(corpus).hexdigest(),
        "documents": 2, "non_empty_documents": 2,
    }})
    benchmark = replace(benchmarks.get("neuclir24-fa"),
                        topics={"path": str(tmp_path / "topics.tsv")},
                        qrels={"path": str(tmp_path / "qrels.txt")})
    registry = Registry("benchmark")
    registry.register(benchmark.name, benchmark)
    monkeypatch.setattr(neuclir, "benchmarks", registry)
    responses = {
        neuclir._NIST_BASE + "neuclir24.topics.0614.jsonl": topics,
        neuclir._NIST_BASE + "2024-qrels.fas.with-gains": qrels,
        neuclir._CORPUS_BASE + "/fas-00000-of-00001.jsonl.gz": corpus,
    }
    downloads, index_calls = [], []
    state = {"corrupt_download": False, "index_failure": False, "invalid_index": False}

    def urlopen(request, *, timeout):
        downloads.append(request.full_url)
        payload = responses[request.full_url]
        if state["corrupt_download"] and request.full_url.endswith("jsonl.gz"):
            payload = b"incomplete corpus"
        return io.BytesIO(payload)

    def run(argv, *, check):
        assert check is True
        assert argv[1:3] == ["-m", "pyserini.index.lucene"]
        assert argv[argv.index("--collection") + 1] == "NeuClirCollection"
        assert argv[argv.index("--language") + 1] == "fa"
        assert argv[argv.index("--threads") + 1] == "2"
        index_calls.append(argv)
        staged = Path(argv[argv.index("--index") + 1])
        assert staged != Path(benchmark.index_for("pyserini"))
        staged.mkdir()
        (staged / "index-marker").write_text("complete")
        if state["index_failure"]:
            raise subprocess.CalledProcessError(1, argv)
        return SimpleNamespace(returncode=0)

    class Reader:
        def __init__(self, path):
            assert (Path(path) / "index-marker").read_text() == "complete"

        def stats(self):
            return {"documents": 3 if state["invalid_index"] else 2, "non_empty_documents": 2}

    monkeypatch.setattr(neuclir.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(neuclir.subprocess, "run", run)
    for name in ("pyserini", "pyserini.index", "pyserini.index.lucene"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["pyserini.index.lucene"].LuceneIndexReader = Reader
    cli = CliRunner()
    args = ["datasets", "prepare-neuclir", benchmark.name, "--threads", "2"]
    monkeypatch.delenv("PYSERINI_CACHE", raising=False)
    missing_cache = cli.invoke(app, args)
    assert isinstance(missing_cache.exception, ValueError)
    assert "PYSERINI_CACHE" in str(missing_cache.exception)
    assert downloads == []

    cache = tmp_path / "cache"
    monkeypatch.setenv("PYSERINI_CACHE", str(cache))
    result = cli.invoke(app, args)
    assert result.exit_code == 0, result.exception
    index = Path(benchmark.index_for("pyserini"))
    assert (index / "index-marker").is_file()
    assert [(q.qid, q.text) for q in benchmark.load_queries()] == [("300", "query 300"), ("301", "query 301")]
    assert benchmark.load_qrels() == {"300": {docids[0]: 1}, "301": {docids[1]: 3}}
    assert benchmark.evaluate({"300": {docids[0]: 1.0}}, ["nDCG@20", "R@1000"], backend="ir_measures") == {
        "nDCG@20": 0.5, "R@1000": 0.5,
    }
    assert len(downloads) == 3 and len(index_calls) == 1
    assert cli.invoke(app, args).exit_code == 0
    assert len(downloads) == 3 and len(index_calls) == 1

    state["invalid_index"] = True
    invalid_index = cli.invoke(app, args)
    assert isinstance(invalid_index.exception, ValueError)
    assert "documents=3, expected 2" in str(invalid_index.exception)
    assert len(index_calls) == 1 and (index / "index-marker").is_file()

    state.update(invalid_index=False, index_failure=True)
    failed_cache = tmp_path / "failed-cache"
    monkeypatch.setenv("PYSERINI_CACHE", str(failed_cache))
    failed_index = cli.invoke(app, args)
    assert isinstance(failed_index.exception, subprocess.CalledProcessError)
    assert list((failed_cache / "indexes").iterdir()) == []

    state.update(index_failure=False, corrupt_download=True)
    corrupt_cache = tmp_path / "corrupt-cache"
    monkeypatch.setenv("PYSERINI_CACHE", str(corrupt_cache))
    corrupt_download = cli.invoke(app, args)
    assert isinstance(corrupt_download.exception, ValueError)
    assert "SHA256 mismatch" in str(corrupt_download.exception)
    assert len(index_calls) == 2
    assert list((corrupt_cache / "collections/neuclir22-fa").iterdir()) == []
