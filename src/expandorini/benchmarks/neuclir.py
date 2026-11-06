from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
from uuid import UUID

from expandorini.benchmarks import benchmarks
from expandorini.evaluation.datasets import fetch_source


_CORPORA = {
    "fa": {"code": "fas", "documents": 2232016, "non_empty_documents": 2232016,
           "sha256": "86dee138ba370b57da79303b3fb33ed10129a9ab088f63f2ffaf96a0a326b5dd"},
    "ru": {"code": "rus", "documents": 4627541, "non_empty_documents": 4627532,
           "sha256": "a2fb7891d502592c381a7cb963f3c7dcc1ae994c7bb5ccd4364860396678ca11"},
    "zh": {"code": "zho", "documents": 3179206, "non_empty_documents": 3179206,
           "sha256": "b0938a32e52e445c635a16f330c56dbc390d94e5af809dbe7b8008519df2bf04"},
}
_CORPUS_BASE = "https://huggingface.co/datasets/neuclir/neuclir1/resolve/cefdd2300894bf2329428d0262f60e2dd9e59a25/data"
_NIST_BASE = "https://trec.nist.gov/data/neuclir/"
_TOPICS_SHA256 = "66e141a136d1f8c04cd5ea7f28e0cd043cd0416316c1092852bb8459990b6ca6"
_QRELS_SHA256 = {
    "fa": "cda34d56453e2bd93a9294ba28f115ad93539885b8a9231920f9cb8d207a3a89",
    "ru": "5c419d88725110e1a77807ef89b37caf1fe28f28c2d83762717b4eb926d412bd",
    "zh": "6a2a1a5ffe571824bc9e917e717fa6cf8a46c7a1547b3851e44bc8dd6d14e2cf",
}


def _download(url: str, path: Path, expected_sha256: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"SHA256 mismatch: {path}")
        return path
    partial = None
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                partial = Path(handle.name)
                digest = hashlib.sha256()
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(chunk)
                    handle.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"SHA256 mismatch downloading {url}")
        partial.replace(path)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return path


def _write(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Prepared resource already exists with different contents: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        partial = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def _prepare_2024(benchmark, cache: Path, language: str, code: str) -> None:
    raw = cache / "topics-and-qrels" / "neuclir24"
    filename = "neuclir24.topics.0614.jsonl"
    topics_path = _download(_NIST_BASE + filename, raw / filename, _TOPICS_SHA256)
    text = topics_path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder(strict=False)
    offset, topics = 0, {}
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset == len(text):
            break
        row, offset = decoder.raw_decode(text, offset)
        qid = str(row["topic_id"])
        titles = [topic["topic_title"] for topic in row["topics"]
                  if topic["lang"] == "eng" and topic["source"] == "original"]
        if not qid.isdigit() or qid in topics or len(titles) != 1:
            raise ValueError(f"Invalid or duplicate NeuCLIR 2024 topic: {qid}")
        title = titles[0].strip()
        if not title or any(char in title for char in "\t\r\n"):
            raise ValueError(f"Invalid NeuCLIR 2024 title: {qid}")
        topics[qid] = title
    if not topics:
        raise ValueError("NeuCLIR 2024 topics are empty")
    _write(Path(benchmark.topics["path"]), "".join(f"{qid}\t{title}\n" for qid, title in topics.items()))

    filename = f"2024-qrels.{code}.with-gains"
    qrels_path = _download(_NIST_BASE + filename, raw / filename, _QRELS_SHA256[language])
    qrels, removed, retained = {}, Counter(), Counter()
    for line in qrels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        qid, iteration, docid, gain = line.split()
        if not qid.isdigit() or iteration != code or gain not in {"0", "1", "3"}:
            raise ValueError(f"Invalid NeuCLIR 2024 judgment: {line}")
        if docid == code:
            removed[(qid, gain)] += 1
        else:
            if str(UUID(docid)) != docid or (qid, docid) in qrels:
                raise ValueError(f"Invalid or duplicate NeuCLIR 2024 document ID: {docid}")
            qrels[(qid, docid)] = gain
            retained[(qid, gain)] += 1
    if not qrels or removed != retained:
        raise ValueError("NeuCLIR 2024 language-ID judgments do not pair with valid judgments")
    _write(Path(benchmark.qrels["path"]), "".join(
        f"{qid} 0 {docid} {gain}\n" for (qid, docid), gain in qrels.items()
    ))


def _check_index(path: Path, expected: dict) -> None:
    from pyserini.index.lucene import LuceneIndexReader

    stats = LuceneIndexReader(str(path)).stats()
    for key in ("documents", "non_empty_documents"):
        if stats[key] != expected[key]:
            raise ValueError(f"NeuCLIR index {path}: {key}={stats[key]}, expected {expected[key]}")


def prepare_neuclir(name: str, *, threads: int = 8) -> Path:
    benchmark = benchmarks.get(name)
    language = benchmark.language
    year = name.split("-", 1)[0]
    if (language not in _CORPORA or benchmark.corpus.name != f"neuclir-v1-{language}"
            or year not in {"neuclir22", "neuclir23", "neuclir24"}):
        raise ValueError(f"Not a supported NeuCLIR benchmark: {name}")
    if threads < 1:
        raise ValueError("threads must be positive")
    configured_cache = os.environ.get("PYSERINI_CACHE")
    if not configured_cache:
        raise ValueError("Set PYSERINI_CACHE before preparing NeuCLIR")
    cache = Path(configured_cache).expanduser().resolve()
    corpus = _CORPORA[language]
    code = corpus["code"]
    if year == "neuclir24":
        _prepare_2024(benchmark, cache, language, code)
    elif year == "neuclir22":
        for source in (benchmark.topics, benchmark.qrels):
            fetch_source(source)
            if not Path(source["path"]).is_file():
                raise ValueError(f"NeuCLIR input was not prepared: {source['path']}")
    benchmark.load_queries()
    benchmark.load_qrels()
    index = Path(benchmark.index_for("pyserini")).expanduser().resolve()
    if index.exists():
        _check_index(index, corpus)
        return index
    collection = cache / "collections" / f"neuclir22-{language}"
    _download(f"{_CORPUS_BASE}/{code}-00000-of-00001.jsonl.gz", collection / "docs.jsonl.gz", corpus["sha256"])
    index.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".neuclir22-{language}-", dir=index.parent) as temporary:
        staged = Path(temporary) / "index"
        subprocess.run([
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "NeuClirCollection", "--generator", "DefaultLuceneDocumentGenerator",
            "--input", str(collection), "--index", str(staged), "--threads", str(threads),
            "--storePositions", "--storeDocvectors", "--storeRaw", "--language", language,
        ], check=True)
        _check_index(staged, corpus)
        staged.rename(index)
    return index
