"""Named corpora and benchmarks, loaded without opening datasets or indexes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import os
from pathlib import Path
from typing import Generic, TypeVar

import yaml

from expandorini.benchmarks.base import Benchmark
from expandorini.benchmarks.corpus import Corpus, IndexedCorpus, IRDatasetsCorpus, JsonlCorpus
from expandorini.benchmarks.protocols import BrightProtocol, EvaluationProtocol, SelfMatchProtocol

T = TypeVar("T")


class Registry(Generic[T]):
    """A small name registry; registration never replaces an existing entry."""

    def __init__(self, kind: str, *, loader: Callable[[], Registry[T]] | None = None):
        self.kind = kind
        self._entries: dict[str, T] = {}
        self._loader = loader

    def _data(self) -> dict[str, T]:
        return self._loader()._data() if self._loader is not None else self._entries

    def register(self, name: str, value: T) -> None:
        if not name or not isinstance(name, str):
            raise ValueError(f"{self.kind} name must be a nonempty string")
        entries = self._data()
        if name in entries:
            raise ValueError(f"duplicate {self.kind} name {name!r}")
        entries[name] = value

    def get(self, name: str) -> T:
        try:
            return self._data()[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} {name!r}; known: {', '.join(sorted(self))}") from None

    def __getitem__(self, name: str) -> T:
        return self.get(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data())

    def __len__(self) -> int:
        return len(self._data())

    def __contains__(self, name: object) -> bool:
        return name in self._data()

    def items(self):
        return self._data().items()

    def values(self):
        return self._data().values()


@dataclass(frozen=True)
class Catalog:
    corpora: Registry[Corpus]
    benchmarks: Registry[Benchmark]


def _source(value, directory: Path | None = None) -> dict:
    source = dict(value or {})
    if source.get("path"):
        path = Path(os.path.expandvars(str(source["path"]))).expanduser()
        if directory is not None and not path.is_absolute():
            path = directory / path
        source["path"] = str(path)
    return source


def _corpus(name: str, entry: Mapping, directory: Path | None) -> Corpus:
    fields = dict(
        name=name, title=str(entry.get("title", name)), language=entry.get("language"),
        indexes={kind: str(index) for kind, index in (entry.get("index") or {}).items() if index},
    )
    source = _source(entry.get("documents"), directory)
    if source.get("irds") and source.get("path"):
        raise ValueError(f"corpus {name!r}: choose one documents source (irds or path)")
    if source.get("irds"):
        return IRDatasetsCorpus(**fields, dataset_id=str(source["irds"]))
    if source.get("path"):
        if source.get("format", "jsonl") != "jsonl":
            raise ValueError(f"corpus {name!r}: local documents must use JSONL format")
        return JsonlCorpus(**fields, path=Path(source["path"]))
    if source:
        raise ValueError(f"corpus {name!r}: unsupported documents source {source!r}")
    backend = "pyserini" if fields["indexes"].get("pyserini") else "castorini"
    return IndexedCorpus(**fields, searcher_kind=backend)


def _protocol(name: str, entry: Mapping, version: int) -> EvaluationProtocol:
    kind = entry.get("evaluation_protocol", "standard")
    # Preserve special rules when reading an older, standalone version-1 catalog.
    split = entry.get("exclusion_split")
    if version == 1 and "evaluation_protocol" not in entry:
        if name == "beir-arguana":
            kind = "self_match"
        else:
            from expandorini.evaluation.bright_exclusions import _SPLITS

            if name in _SPLITS:
                kind, split = "bright", _SPLITS[name]
    fields = dict(
        metrics=tuple(entry.get("eval_metrics") or ("nDCG@10", "R@100", "R@1000")),
        collapse_segments=bool(entry.get("collapse_segments", False)),
        segment_separator=str(entry.get("segment_separator", "#")),
    )
    if kind == "standard":
        return EvaluationProtocol(**fields)
    if kind == "self_match":
        return SelfMatchProtocol(**fields)
    if kind == "bright":
        if not split:
            raise ValueError(f"benchmark {name!r}: bright protocol requires exclusion_split")
        return BrightProtocol(**fields, split=str(split))
    raise ValueError(f"benchmark {name!r}: unknown evaluation_protocol {kind!r}")


def _read_catalog(path: Path | None = None) -> Catalog:
    text = Path(path).read_text(encoding="utf-8") if path is not None else (
        files("expandorini.config").joinpath("dataset_registry.yaml").read_text(encoding="utf-8")
    )
    raw = yaml.safe_load(text) or {}
    version = raw.get("version", 1)
    if version not in (1, 2):
        raise ValueError(f"unsupported dataset registry version: {version!r}")
    directory = Path(path).resolve().parent if path is not None and version == 2 else None
    catalog = Catalog(Registry("corpus"), Registry("benchmark"))
    for name, entry in (raw.get("corpora") or {}).items():
        catalog.corpora.register(name, _corpus(name, entry, directory))
    for name, entry in (raw.get("datasets") or {}).items():
        corpus_name = entry.get("corpus")
        if corpus_name is None and version == 1:
            corpus_name = name
            catalog.corpora.register(name, _corpus(name, entry, directory))
        if corpus_name not in catalog.corpora:
            raise ValueError(f"benchmark {name!r} references unknown corpus {corpus_name!r}")
        bm25 = entry.get("bm25") or {}
        catalog.benchmarks.register(name, Benchmark(
            name=name, title=str(entry.get("title", name)), corpus=catalog.corpora.get(corpus_name),
            topics=_source(entry.get("topics"), directory), qrels=_source(entry.get("qrels"), directory),
            nuggets=_source(entry.get("nuggets"), directory), protocol=_protocol(name, entry, version),
            k1=float(bm25.get("k1", 0.9)), b=float(bm25.get("b", 0.4)), notes=str(entry.get("notes", "")),
        ))
    return catalog


@lru_cache(maxsize=1)
def _default_catalog() -> Catalog:
    # Keep programmatic registrations alive independently of custom-file caching.
    return _read_catalog()


@lru_cache(maxsize=8)
def _custom_catalog(path: Path) -> Catalog:
    return _read_catalog(path)


def load_catalog(path: Path | str | None = None) -> Catalog:
    """Load a catalog; custom v2 file paths are relative to the YAML file."""
    if path is None:
        return _default_catalog()
    return _custom_catalog(Path(path).expanduser().resolve())


corpora: Registry[Corpus] = Registry("corpus", loader=lambda: load_catalog().corpora)
benchmarks: Registry[Benchmark] = Registry("benchmark", loader=lambda: load_catalog().benchmarks)
