"""Retrieval contract: adapters take query strings and return scored hits; nothing here assumes BM25."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Hit:
    docid: str
    score: float
    content: str = ""
    rank: int | None = None


class Searcher(ABC):
    @abstractmethod
    def search(self, query: str, k: int = 100) -> list[Hit]: ...

    def batch_search(self, queries: list[str], k: int = 100, num_threads: int = 8) -> list[list[Hit]]:
        if num_threads <= 1 or len(queries) <= 1:
            return [self.search(query, k=k) for query in queries]
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(pool.map(lambda q: self.search(q, k=k), queries))

    def doc(self, docid: str) -> str | None:
        return None

    def info(self) -> dict[str, Any]:
        return {"class": type(self).__name__}
