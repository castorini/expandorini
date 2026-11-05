"""Corpus access and benchmark-owned evaluation protocols."""

from expandorini.benchmarks.base import Benchmark
from expandorini.benchmarks.corpus import Corpus, Document, IndexedCorpus, IRDatasetsCorpus, JsonlCorpus
from expandorini.benchmarks.protocols import BrightProtocol, EvaluationProtocol, SelfMatchProtocol
from expandorini.benchmarks.registry import Catalog, Registry, benchmarks, corpora, load_catalog

__all__ = [
    "Benchmark", "BrightProtocol", "Catalog", "Corpus", "Document", "EvaluationProtocol",
    "IRDatasetsCorpus", "IndexedCorpus", "JsonlCorpus", "Registry", "SelfMatchProtocol",
    "benchmarks", "corpora", "load_catalog",
]
