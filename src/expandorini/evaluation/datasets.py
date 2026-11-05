"""Legacy dataset metadata views and reusable query/source loaders.

Use expandorini.benchmarks for corpus access and benchmark-owned evaluation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from expandorini.methods.base import Query


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    castorini_index: str | None
    pyserini_index: str | None
    topics: dict[str, Any] = field(default_factory=dict)
    qrels: dict[str, Any] = field(default_factory=dict)
    nuggets: dict[str, Any] = field(default_factory=dict)
    k1: float = 0.9
    b: float = 0.4
    collapse_segments: bool = False
    eval_metrics: tuple[str, ...] = ()
    language: str | None = None
    notes: str = ""

    def index_for(self, searcher_kind: str) -> str:
        index = self.castorini_index if searcher_kind == "castorini" else self.pyserini_index
        if not index:
            alternative = "pyserini" if searcher_kind == "castorini" else "castorini"
            raise ValueError(
                f"dataset {self.name!r} has no {searcher_kind} index; try --searcher {alternative} "
                f"or set retrieval.index explicitly"
            )
        return os.path.expandvars(index)


def load_registry(path: Path | None = None) -> dict[str, DatasetSpec]:
    from expandorini.benchmarks import benchmarks, load_catalog

    registry = benchmarks if path is None else load_catalog(path).benchmarks
    return {
        name: DatasetSpec(
            name=name, title=benchmark.title,
            castorini_index=benchmark.castorini_index, pyserini_index=benchmark.pyserini_index,
            topics=dict(benchmark.topics), qrels=dict(benchmark.qrels), nuggets=dict(benchmark.nuggets),
            k1=benchmark.k1, b=benchmark.b, collapse_segments=benchmark.collapse_segments,
            eval_metrics=benchmark.eval_metrics, language=benchmark.language, notes=benchmark.notes,
        )
        for name, benchmark in registry.items()
    }


def get_dataset(name: str) -> DatasetSpec:
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"unknown dataset {name!r}; known: {', '.join(sorted(registry))}")
    return registry[name]


def fetch_source(source: dict[str, Any], *, force: bool = False) -> str:
    path = source.get("path")
    if not path:
        runtime = [key for key in ("pyserini", "irds") if source.get(key)]
        return f"resolved at runtime via {'/'.join(runtime)}" if runtime else "no source configured"
    target = Path(path)
    if target.exists() and not force:
        return f"ok ({target})"
    url = source.get("url")
    if not url:
        return f"MISSING {target} — no url in registry, obtain manually"
    download_file(url, target)
    return f"downloaded {target}"


def download_file(url: str, target: Path | str) -> None:
    import shutil
    import urllib.request

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    part.replace(target)


def load_topics(source: dict[str, Any] | str | Path) -> list[Query]:
    if isinstance(source, (str, Path)):
        return read_queries_tsv(source)
    if source.get("path") and Path(source["path"]).exists():
        return read_queries_tsv(source["path"])
    if source.get("irds"):
        try:
            import ir_datasets

            dataset = ir_datasets.load(source["irds"])
            return [Query(qid=str(q.query_id), text=_query_text(q)) for q in dataset.queries_iter()]
        except Exception:
            if not source.get("pyserini"):
                raise
    if source.get("pyserini"):
        from pyserini.search import get_topics

        topics = get_topics(source["pyserini"])
        return [
            Query(qid=str(qid), text=str(body.get("title", "")))
            for qid, body in sorted(topics.items(), key=lambda kv: str(kv[0]))
        ]
    raise ValueError(f"unsupported topics source: {source!r} (expected path/pyserini/irds)")


def _query_text(query: Any) -> str:
    for attr in ("text", "title", "query"):
        value = getattr(query, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return str(query)


def read_queries_tsv(path: Path | str) -> list[Query]:
    queries: list[Query] = []
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            raise ValueError(f"{path}:{lineno}: expected 'qid<TAB>query' lines")
        queries.append(Query(qid=parts[0].strip(), text=parts[1].strip()))
    return queries


def write_queries_tsv(path: Path | str, queries: list[Query]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for query in queries:
            handle.write(f"{query.qid}\t{query.text}\n")
    return len(queries)
