"""Local Pyserini/Lucene adapter."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from expandorini.retrieval.base import Hit, Searcher


def _hit_content(raw: str | None) -> str:
    if not raw:
        return ""
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw.strip()
    if isinstance(payload, dict):
        for key in ("contents", "content", "text", "passage", "body"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        parts = [payload.get(k) for k in ("title", "segment")]
        joined = " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
        if joined:
            return joined
    return raw.strip()


class PyseriniSearcher(Searcher):
    def __init__(
        self,
        index: str,
        *,
        k1: float = 0.9,
        b: float = 0.4,
        rm3: bool = False,
        rocchio: bool = False,
        language: str | None = None,
    ):
        try:
            from pyserini.search.lucene import LuceneSearcher
        except ImportError as exc:
            raise RuntimeError('local retrieval needs the pyserini extra: uv pip install "expandorini[pyserini]"') from exc
        from pathlib import Path

        index = os.path.expandvars(index)
        if Path(index).exists():
            self.searcher = LuceneSearcher(index)
        else:
            self.searcher = LuceneSearcher.from_prebuilt_index(index)
        self.index = index
        self.searcher.set_bm25(k1, b)

        from jnius import autoclass

        _IS = autoclass("org.apache.lucene.search.IndexSearcher")
        if _IS.getMaxClauseCount() < 65536:
            _IS.setMaxClauseCount(65536)
        if language:
            self.searcher.set_language(language)
        if rm3:
            self.searcher.set_rm3()
        if rocchio:
            self.searcher.set_rocchio()
        self._settings = {"k1": k1, "b": b, "rm3": rm3, "rocchio": rocchio, "language": language}
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 100) -> list[Hit]:
        if not query or not query.strip():
            return []
        with self._lock:
            hits = self.searcher.search(query, k=k)
            results: list[Hit] = []
            for rank, hit in enumerate(hits, start=1):
                raw = getattr(hit, "raw", None)
                if raw is None and getattr(hit, "lucene_document", None) is not None:
                    try:
                        raw = hit.lucene_document.get("raw")
                    except Exception:
                        raw = None
                results.append(Hit(docid=str(hit.docid), score=float(hit.score), content=_hit_content(raw), rank=rank))
            return results

    def _to_hits(self, hits: Any) -> list[Hit]:
        return [
            Hit(docid=str(h.docid), score=float(h.score), content=_hit_content(getattr(h, "raw", None)), rank=r)
            for r, h in enumerate(hits, start=1)
        ]

    def batch_search(self, queries: list[str], k: int = 100, num_threads: int = 8) -> list[list[Hit]]:
        out: list[list[Hit]] = [[] for _ in queries]
        nonempty = [(i, q) for i, q in enumerate(queries) if q and q.strip()]
        if not nonempty:
            return out
        idxs = [i for i, _ in nonempty]
        qs = [q for _, q in nonempty]
        qids = [str(j) for j in range(len(qs))]
        raw = self.searcher.batch_search(qs, qids, k=k, threads=num_threads)
        missing = [qid for qid in qids if qid not in raw]
        if missing:
            raise RuntimeError(f"pyserini batch_search omitted query IDs: {', '.join(missing)}")
        for pos, qid in enumerate(qids):
            out[idxs[pos]] = self._to_hits(raw[qid])
        return out

    def doc(self, docid: str) -> str | None:
        with self._lock:
            document = self.searcher.doc(docid)
            if document is None:
                return None
            return _hit_content(document.raw())

    def info(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "index": self.index, **self._settings}
