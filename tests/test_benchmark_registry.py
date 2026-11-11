"""Offline catalog contracts: identity, compatibility, validation, and lazy loading."""

import subprocess
import sys
import textwrap
from dataclasses import replace

import pytest
import yaml

from expandorini.benchmarks import (
    BrightProtocol, Document, Registry, SelfMatchProtocol, benchmarks, corpora, load_catalog,
)


EXPECTED_BENCHMARKS = set("""
dl19 dl20 dl21 dl22 dl23 dl-hard
beir-trec-covid beir-scifact beir-fiqa beir-nfcorpus beir-dbpedia-entity beir-arguana beir-trec-news
bright-biology bright-earth-science bright-economics bright-psychology bright-robotics
bright-stackoverflow bright-sustainable-living bright-pony bright-leetcode bright-aops
bright-theoremqa-theorems bright-theoremqa-questions
rag24-raggy-dev rag24-test rag25-test
neuclir22-fa neuclir22-fa-ht-title neuclir22-fa-mt-title
neuclir22-ru neuclir22-ru-ht-title neuclir22-ru-mt-title
neuclir22-zh neuclir22-zh-ht-title neuclir22-zh-mt-title
neuclir23-fa neuclir23-ru neuclir23-zh neuclir24-fa neuclir24-ru neuclir24-zh
""".split())


def write_catalog(tmp_path, contents):
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump(contents), encoding="utf-8")
    return path


def test_builtin_catalog_preserves_names_and_uses_shared_corpora():
    catalog = load_catalog()
    assert set(catalog.benchmarks) == EXPECTED_BENCHMARKS
    assert len(catalog.benchmarks) == 43
    assert len(catalog.corpora) == 25
    assert set(benchmarks) == EXPECTED_BENCHMARKS
    assert len(corpora) == 25
    for name, benchmark in catalog.benchmarks.items():
        assert benchmarks.get(name) is benchmark
        assert corpora.get(benchmark.corpus.name) is benchmark.corpus


@pytest.mark.parametrize("names", [
    ("dl19", "dl20", "dl-hard"),
    ("dl21", "dl22", "dl23"),
    ("rag24-raggy-dev", "rag24-test", "rag25-test"),
])
def test_query_sets_share_collection_identity_without_sharing_judgments(names):
    entries = [benchmarks.get(name) for name in names]
    assert all(entry.corpus is entries[0].corpus for entry in entries)
    assert entries[0].topics != entries[1].topics
    assert entries[0].qrels != entries[1].qrels
    assert benchmarks.get("dl19").corpus is not benchmarks.get("dl22").corpus
    assert benchmarks.get("dl22").corpus is not benchmarks.get("rag24-test").corpus


@pytest.mark.parametrize("language", ["fa", "ru", "zh"])
def test_neuclir_query_variants_and_years_share_the_language_corpus(language):
    names = [
        f"neuclir22-{language}", f"neuclir22-{language}-ht-title", f"neuclir22-{language}-mt-title",
        f"neuclir23-{language}", f"neuclir24-{language}",
    ]
    entries = [benchmarks.get(name) for name in names]
    assert all(entry.corpus is entries[0].corpus for entry in entries)
    assert entries[0].corpus.language == language
    assert entries[0].topics != entries[1].topics
    assert entries[0].qrels == entries[1].qrels
    assert entries[0].qrels != entries[-1].qrels


def test_custom_v2_local_sources_resolve_relative_to_catalog(tmp_path, monkeypatch):
    directory = tmp_path / "catalog"
    directory.mkdir()
    data = directory / "data"
    data.mkdir()
    (data / "docs.jsonl").write_text('{"docid":"d1","title":"Heading","text":"Body"}\n', encoding="utf-8")
    (data / "queries.tsv").write_text("q1\tfirst query\n", encoding="utf-8")
    (data / "qrels.txt").write_text("q1 0 d1 2\n", encoding="utf-8")
    path = write_catalog(directory, {
        "version": 2,
        "corpora": {"local": {"documents": {"path": "data/docs.jsonl"}}},
        "datasets": {"tiny": {
            "corpus": "local", "topics": {"path": "data/queries.tsv"},
            "qrels": {"path": "data/qrels.txt"}, "nuggets": {"path": "data/nuggets.jsonl"},
            "eval_metrics": ["nDCG@10"],
        }},
    })
    monkeypatch.chdir(tmp_path)
    benchmark = load_catalog(path).benchmarks.get("tiny")
    assert list(benchmark.corpus.iter_documents()) == [Document("d1", "Heading\nBody", "Heading")]
    assert [(query.qid, query.text) for query in benchmark.load_queries()] == [("q1", "first query")]
    assert benchmark.load_qrels() == {"q1": {"d1": 2}}
    assert benchmark.nuggets["path"] == str(data / "nuggets.jsonl")


def test_relative_catalog_names_are_resolved_before_cache_lookup(tmp_path, monkeypatch):
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        write_catalog(directory, {
            "version": 2, "corpora": {"docs": {}},
            "datasets": {name: {"corpus": "docs", "topics": {"path": "topics.tsv"}}},
        })

    monkeypatch.chdir(tmp_path / "first")
    first = load_catalog("catalog.yaml")
    monkeypatch.chdir(tmp_path / "second")
    second = load_catalog("catalog.yaml")

    assert list(first.benchmarks) == ["first"]
    assert list(second.benchmarks) == ["second"]
    assert first is not second
    assert second.benchmarks.get("second").topics["path"] == str(tmp_path / "second" / "topics.tsv")
    assert load_catalog(tmp_path / "first" / "catalog.yaml") is first


def test_loading_custom_catalogs_cannot_evict_global_registrations(tmp_path, monkeypatch):
    default = load_catalog()
    # Register normally, but restore the built-in registry contents at teardown.
    monkeypatch.setattr(default.benchmarks, "_entries", dict(default.benchmarks._entries))
    original = benchmarks.get("dl19")
    local = replace(original, name="temporary-custom", title="Temporary custom benchmark")
    benchmarks.register(local.name, local)

    for number in range(10):
        directory = tmp_path / str(number)
        directory.mkdir()
        load_catalog(write_catalog(directory, {"version": 2}))

    assert benchmarks.get(local.name) is local
    assert benchmarks.get("dl19") is original
    assert corpora.get(original.corpus.name) is original.corpus
    assert load_catalog() is default


def test_registry_rejects_duplicate_names_without_replacing_existing_value():
    registry = Registry("example")
    original = object()
    registry.register("tiny", original)
    with pytest.raises(ValueError, match="duplicate example"):
        registry.register("tiny", object())
    assert registry.get("tiny") is original
    with pytest.raises(KeyError, match="unknown example.*missing"):
        registry.get("missing")


@pytest.mark.parametrize(("name", "protocol_type", "split"), [
    ("beir-arguana", SelfMatchProtocol, None),
    ("bright-aops", BrightProtocol, "aops"),
    ("bright-leetcode", BrightProtocol, "leetcode"),
    ("bright-theoremqa-questions", BrightProtocol, "theoremqa_questions"),
])
def test_v1_catalog_keeps_sources_and_implicit_special_protocols(tmp_path, name, protocol_type, split):
    path = write_catalog(tmp_path, {"version": 1, "datasets": {name: {
        "title": "Legacy benchmark", "index": {"pyserini": "legacy-index"}, "language": "en",
        "topics": {"path": "data/topics.tsv"}, "qrels": {"path": "data/qrels.txt"},
        "bm25": {"k1": 1.2, "b": 0.75}, "eval_metrics": ["AP(rel=2)", "R@100"],
        "collapse_segments": True, "notes": "Retained note",
    }}})
    benchmark = load_catalog(path).benchmarks.get(name)
    assert benchmark.index_for("pyserini") == "legacy-index"
    assert benchmark.language == "en"
    assert benchmark.topics == {"path": "data/topics.tsv"}  # Version 1 keeps cwd-relative paths.
    assert benchmark.qrels == {"path": "data/qrels.txt"}
    assert (benchmark.k1, benchmark.b) == (1.2, 0.75)
    assert benchmark.eval_metrics == ("AP(rel=2)", "R@100")
    assert benchmark.collapse_segments is True
    assert benchmark.notes == "Retained note"
    assert isinstance(benchmark.protocol, protocol_type)
    if split is not None:
        assert benchmark.protocol.split == split
    else:
        assert benchmark.protocol.load_exclusions(["q1"]) == {"q1": frozenset({"q1"})}


@pytest.mark.parametrize(("entry", "message"), [
    ({"corpus": "missing"}, "unknown corpus"),
    ({}, "unknown corpus"),
    ({"corpus": "local", "evaluation_protocol": "unknown"}, "unknown evaluation_protocol"),
    ({"corpus": "local", "evaluation_protocol": "bright"}, "requires exclusion_split"),
])
def test_invalid_corpus_references_and_protocols_fail_at_catalog_load(tmp_path, entry, message):
    path = write_catalog(tmp_path, {
        "version": 2, "corpora": {"local": {"index": {"pyserini": "index"}}},
        "datasets": {"tiny": entry},
    })
    with pytest.raises(ValueError, match=message):
        load_catalog(path)


def test_catalog_metadata_needs_no_optional_imports_or_dataset_access(tmp_path):
    path = write_catalog(tmp_path, {
        "version": 2,
        "corpora": {"local": {"documents": {"path": "missing-docs.jsonl"}}},
        "datasets": {"tiny": {
            "corpus": "local", "topics": {"path": "missing-topics.tsv"},
            "qrels": {"path": "missing-qrels.txt"},
        }},
    })
    # A fresh interpreter proves the first public import and catalog lookup are lazy.
    code = textwrap.dedent("""
        import sys
        import urllib.request

        optional = {'ir_datasets', 'datasets', 'pyserini', 'ir_measures', 'pyarrow',
                    'torch', 'transformers', 'faiss', 'jnius', 'openai'}

        class BlockOptionalImports:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in optional:
                    raise AssertionError('metadata imported optional dependency: ' + fullname)

        def no_download(*args, **kwargs):
            raise AssertionError('metadata attempted a download')

        sys.meta_path.insert(0, BlockOptionalImports())
        urllib.request.urlopen = no_download
        from expandorini.benchmarks import benchmarks, corpora, load_catalog
        assert len(benchmarks) == 43
        assert len(corpora) == 25
        assert benchmarks.get('bright-aops').protocol.split == 'aops'
        assert load_catalog(sys.argv[1]).benchmarks.get('tiny').corpus.name == 'local'
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(path)], cwd=tmp_path,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
