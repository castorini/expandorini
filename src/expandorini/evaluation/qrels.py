"""Qrels loading from TREC files, Pyserini names, or ir_datasets ids."""

from __future__ import annotations

from pathlib import Path

Qrels = dict[str, dict[str, int]]


def read_trec_qrels(path: Path | str) -> Qrels:
    qrels: Qrels = {}
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"{path}:{lineno}: expected 4-column TREC qrels line")
        qid, _iteration, docid, rel = parts[0], parts[1], parts[2], parts[3]
        qrels.setdefault(qid, {})[docid] = int(rel)
    return qrels


def load_qrels(source: dict[str, str] | str | Path) -> Qrels:
    if isinstance(source, (str, Path)):
        return read_trec_qrels(source)
    if source.get("path") and Path(source["path"]).exists():
        return read_trec_qrels(source["path"])
    if "irds" in source:
        try:
            import ir_datasets

            dataset = ir_datasets.load(source["irds"])
            qrels: Qrels = {}
            for entry in dataset.qrels_iter():
                qrels.setdefault(str(entry.query_id), {})[str(entry.doc_id)] = int(entry.relevance)
            return qrels
        except Exception:
            if "pyserini" not in source:
                raise
    if "pyserini" in source:
        from pyserini.search import get_qrels

        raw = get_qrels(source["pyserini"])
        return {str(qid): {str(docid): int(rel) for docid, rel in docs.items()} for qid, docs in raw.items()}
    raise ValueError(f"unsupported qrels source: {source!r} (expected path/pyserini/irds)")
