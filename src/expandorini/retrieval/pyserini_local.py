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

        # Expand ${ENV} refs (e.g. registry entries like
        # "${PYSERINI_CACHE}/indexes/neuclir22-fa-rebuilt") so any code path that
        # constructs a searcher directly from the raw config value resolves the
        # local index dir; a prebuilt-index name (no "$") is unchanged.
        index = os.path.expandvars(index)
        if Path(index).exists():
            self.searcher = LuceneSearcher(index)
        else:
            self.searcher = LuceneSearcher.from_prebuilt_index(index)
        self.index = index
        self.searcher.set_bm25(k1, b)
        # Some methods emit long expanded queries - thinkqe's iterative
        # refinement especially can exceed Lucene's default 1024 boolean-clause
        # cap, throwing IndexSearcher.TooManyClauses and aborting the whole
        # method (observed across BRIGHT subsets). Raise the JVM-global limit so
        # the method's full query runs as intended. This only rescues queries
        # that previously FAILED (>1024 terms); every query that already scored
        # (necessarily <=1024 terms) is byte-for-byte unchanged, so validated
        # numbers don't move.
        from jnius import autoclass

        _IS = autoclass("org.apache.lucene.search.IndexSearcher")
        if _IS.getMaxClauseCount() < 65536:
            _IS.setMaxClauseCount(65536)
        if language:
            # Match the index-time analyzer (anserini's -language flag), e.g.
            # "fa" for neuclir22-fa; without it queries get the English analyzer.
            self.searcher.set_language(language)
        if rm3:
            self.searcher.set_rm3()
        if rocchio:
            self.searcher.set_rocchio()
        self._settings = {"k1": k1, "b": b, "rm3": rm3, "rocchio": rocchio, "language": language}
        # `search()` (unlike `batch_search`, which hands threading to
        # Anserini's own Java thread pool) is called per-query from Python
        # ThreadPoolExecutor workers (context-fetching methods like csqe).
        # pyjnius doesn't reliably attach ad-hoc Python threads to the JVM,
        # so concurrent calls into the same searcher have caused a native
        # SIGSEGV inside Document.get (not a catchable Java exception - a
        # process-killing JVM crash). Serialize all JVM interaction here.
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
                    # pyjnius' Java-object wrapper for `lucene_document` isn't
                    # `is None` even when the underlying reference is Java null
                    # (observed on some msmarco-v1-passage hits), so `.get(...)`
                    # can raise a JVM NullPointerException instead of returning
                    # None - treat that the same as "no stored raw field".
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
        # anserini's batch_search aborts the WHOLE batch if any single query
        # fails in a worker thread ("queryCount != completedTaskCount") — which
        # happens for a degenerate/empty query that analyzes to zero tokens
        # (common in generated CJK context queries). Skip empty queries up
        # front; _batch_search_raw handles the remaining failure modes (pool
        # race retry, then per-query isolation).
        out: list[list[Hit]] = [[] for _ in queries]
        nonempty = [(i, q) for i, q in enumerate(queries) if q and q.strip()]
        if not nonempty:
            return out
        idxs = [i for i, _ in nonempty]
        qs = [q for _, q in nonempty]
        qids = [str(j) for j in range(len(qs))]
        raw = self._batch_search_raw(qs, qids, k, num_threads)
        for pos, qid in enumerate(qids):
            out[idxs[pos]] = self._to_hits(raw.get(qid, []))
        return out

    def _batch_search_raw(self, queries: list[str], qids: list[str], k: int, num_threads: int):
        # Anserini's SimpleSearcher.batch_search dispatches to its OWN Java
        # ThreadPoolExecutor (not the Python threads self._lock guards). Under
        # load that pool intermittently drops a task and throws
        # `RuntimeException: queryCount = N is not equal to completedTaskCount
        # = N-1` from batch_search_fields - a flaky race, not a deterministic
        # failure (re-running the same queries usually succeeds). One dropped
        # task otherwise aborts an entire 14-method sweep (observed killing the
        # 0.5B raggy-dev backfill at the thinkqe step). Retry once at the
        # requested concurrency, then fall back to single-threaded: one worker
        # means no pool and no race, so a transient hiccup can't sink the run.
        import sys

        for threads in (num_threads, 1):
            try:
                return self.searcher.batch_search(queries, qids, k=k, threads=threads)
            except Exception as exc:
                print(
                    f"[pyserini_local] batch_search failed at threads={threads} ({exc})",
                    file=sys.stderr,
                    flush=True,
                )
        # Both batch attempts (multi- then single-threaded) failed. Single
        # thread has no pool race, so a persistent
        # "queryCount = N != completedTaskCount = N-1" here is NOT the flaky
        # race - it's one deterministically-bad expanded query (e.g. a
        # degenerate expansion from a small model that trips Anserini's query
        # parser) failing inside the batch every time. Retrying can't help, so
        # isolate per query to name the offenders, then fail: empty results for
        # a bad query are indistinguishable from a genuinely hard one.
        print(
            "[pyserini_local] batch_search unrecoverable; isolating via per-query search",
            file=sys.stderr,
            flush=True,
        )
        result: dict[str, Any] = {}
        failures: list[str] = []
        for q, qid in zip(queries, qids, strict=True):
            try:
                result[qid] = self.searcher.search(q, k=k)
            except Exception as exc:
                failures.append(f"qid={qid}: {exc} | query={q[:200]!r}")
        if failures:
            raise RuntimeError(
                f"pyserini search failed for {len(failures)} of {len(queries)} queries:\n" + "\n".join(failures)
            )
        return result

    def doc(self, docid: str) -> str | None:
        with self._lock:
            document = self.searcher.doc(docid)
            if document is None:
                return None
            return _hit_content(document.raw())

    def info(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "index": self.index, **self._settings}
