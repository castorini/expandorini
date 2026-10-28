"""Opt-in disk cache for prompt completions."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

CACHE_TTL_SECONDS = 3 * 60 * 60


def cache_key(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def read_cache(cache_dir: Path, key: str, *, now: float | None = None) -> dict[str, Any] | None:
    now = time.time() if now is None else now
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cached_at = cached.get("cached_at")
    if not isinstance(cached_at, (int, float)) or now - cached_at > CACHE_TTL_SECONDS:
        path.unlink(missing_ok=True)
        return None
    return cached


def write_cache(cache_dir: Path, key: str, result: dict[str, Any], *, now: float | None = None) -> None:
    now = time.time() if now is None else now
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(json.dumps({**result, "cached_at": now}, ensure_ascii=False), encoding="utf-8")
