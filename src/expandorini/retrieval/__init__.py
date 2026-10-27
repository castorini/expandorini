"""Retrieval adapters behind one dense-ready ``Searcher`` interface."""

from __future__ import annotations

from expandorini.config import RetrievalConfig
from expandorini.retrieval.base import Hit, Searcher

__all__ = ["Hit", "Searcher", "create_searcher"]


def create_searcher(config: RetrievalConfig | None = None, /, **kwargs) -> Searcher:
    if config is not None:
        kwargs = {
            "kind": config.searcher,
            "index": config.index,
            "base_url": config.base_url,
            "k1": config.k1,
            "b": config.b,
            "rm3": config.rm3,
            "rocchio": config.rocchio,
            "language": config.language,
            "cache_dir": config.cache_dir,
            "encoder": config.encoder,
            **kwargs,
        }
    kind = str(kwargs.pop("kind", "castorini")).lower()
    index = kwargs.pop("index", None)
    cache_dir = kwargs.pop("cache_dir", None)
    if not index:
        raise ValueError("create_searcher needs an index name")
    searcher: Searcher
    if kind == "castorini":
        from expandorini.retrieval.castorini import CastoriniSearcher

        allowed = {
            k: v
            for k, v in kwargs.items()
            if k in ("base_url", "token_env", "timeout_seconds", "retries") and v is not None
        }
        searcher = CastoriniSearcher(index, **allowed)
    elif kind == "pyserini":
        from expandorini.retrieval.pyserini_local import PyseriniSearcher

        allowed = {k: v for k, v in kwargs.items() if k in ("k1", "b", "rm3", "rocchio", "language") and v is not None}
        searcher = PyseriniSearcher(index, **allowed)
    elif kind == "faiss":
        from expandorini.retrieval.dense import DenseSearcher

        allowed = {
            k: v for k, v in kwargs.items()
            if k in ("encoder", "device", "text_index", "hydrate_k", "pooling", "l2_norm", "encoder_class", "prefix") and v is not None
        }
        searcher = DenseSearcher(index, **allowed)
    else:
        raise ValueError(f"unknown searcher kind {kind!r}; expected 'castorini', 'pyserini', or 'faiss'")
    if cache_dir:
        from expandorini.retrieval.cache import CachedSearcher

        searcher = CachedSearcher(searcher, cache_dir)
    return searcher
