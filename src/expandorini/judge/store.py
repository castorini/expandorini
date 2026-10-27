"""Append-only, thread-safe store for LLM judgments (grades, assignments)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from expandorini.jsonl import append_jsonl, read_jsonl


class JudgeStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else None
        self._index: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path is not None and self.path.exists():
            for row in read_jsonl(self.path):
                key = row.get("key")
                if key is not None:
                    self._index[str(key)] = dict(row.get("payload", {}))

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            payload = self._index.get(key)
        return dict(payload) if payload is not None else None

    def put(self, key: str, payload: dict[str, Any], *, kind: str = "") -> None:
        with self._lock:
            if key in self._index:
                return
            self._index[key] = dict(payload)
            if self.path is not None:
                append_jsonl(self.path, {"key": key, "kind": kind, "payload": payload})

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)
