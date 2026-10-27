"""Disk cache for retrieval results, keyed by the composed query."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from expandorini.retrieval.base import Hit, Searcher


class CachedSearcher(Searcher):
    def __init__(self, inner: Searcher, cache_dir: Path | str):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._searcher_id = json.dumps(inner.info(), sort_keys=True, default=str)

    def _key(self, query: str, k: int) -> str:
        digest = hashlib.sha256()
        for part in (self._searcher_id, query, str(int(k))):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x00")
        return digest.hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def search(self, query: str, k: int = 100) -> list[Hit]:
        path = self._path(self._key(query, k))
        if path.exists():
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                with self._lock:
                    self.hits += 1
                return [
                    Hit(
                        docid=str(row["docid"]),
                        score=float(row["score"]),
                        content=str(row.get("content", "")),
                        rank=row.get("rank"),
                    )
                    for row in rows
                ]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                path.unlink(missing_ok=True)
        hits = self.inner.search(query, k=k)
        with self._lock:
            self.misses += 1
        payload = json.dumps(
            [{"docid": h.docid, "score": h.score, "content": h.content, "rank": h.rank} for h in hits],
            ensure_ascii=False,
        )
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
        return hits

    def doc(self, docid: str) -> str | None:
        return self.inner.doc(docid)

    def info(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "cache_dir": str(self.cache_dir),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "inner": self.inner.info(),
        }
