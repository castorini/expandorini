"""Hosted castorini search API adapter (stdlib only — no pyserini, no JVM)."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from expandorini.retrieval.base import Hit, Searcher

DEFAULT_BASE_URL = "http://api.castorini.uwaterloo.ca"
BASE_URL_ENV = "CASTORINI_BASE_URL"
TOKEN_ENV = "CASTORINI_API_TOKEN"
DEFAULT_MIN_INTERVAL_SECONDS = 0.25
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class _NoAuthenticatedRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(
            "authenticated Castorini requests do not follow redirects; "
            "set CASTORINI_BASE_URL to the verified final HTTPS endpoint"
        )


def doc_text(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        structured = [payload.get(key) for key in ("title", "headings", "segment")]
        parts = [part.strip() for part in structured if isinstance(part, str) and part.strip()]
        if parts:
            return " ".join(parts)
        for key in ("contents", "content", "text", "body", "passage"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return json.dumps(payload, ensure_ascii=False)


class CastoriniSearcher(Searcher):
    def __init__(
        self,
        index: str,
        *,
        base_url: str | None = None,
        token_env: str = TOKEN_ENV,
        timeout_seconds: float = 30.0,
        retries: int = 7,
        min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
        max_query_bytes: int = 6000,
    ):
        if not index:
            raise ValueError("castorini searcher needs an index name (e.g. msmarco-v2.1-doc-segmented)")
        self.index = index
        self.base_url = (base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")
        self.token_env = token_env
        self.timeout_seconds = timeout_seconds
        self.retries = max(0, int(retries))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.max_query_bytes = int(max_query_bytes)
        self._pace_lock = threading.Lock()
        self._next_slot = 0.0


    def search(self, query: str, k: int = 100) -> list[Hit]:
        query = self._fit_url_budget(query.strip())
        if not query:
            return []
        params = urlencode({"query": query, "hits": str(k)})
        payload = self._get(f"{self.base_url}/v1/{self.index}/search?{params}")
        hits: list[Hit] = []
        for rank, candidate in enumerate(payload.get("candidates", []), start=1):
            if not isinstance(candidate, dict) or candidate.get("docid") is None:
                continue
            hits.append(
                Hit(
                    docid=str(candidate["docid"]),
                    score=float(candidate.get("score") or 0.0),
                    content=doc_text(candidate.get("doc")),
                    rank=rank,
                )
            )
        return hits[:k]

    def doc(self, docid: str) -> str | None:
        payload = self._get(f"{self.base_url}/v1/{self.index}/doc/{quote(docid, safe='')}")
        raw = payload.get("doc")
        return doc_text(raw) if raw is not None else None

    def info(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "index": self.index, "base_url": self.base_url}


    def _headers(self) -> dict[str, str]:
        token = os.environ.get(self.token_env, "").strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _fit_url_budget(self, query: str) -> str:
        if self.max_query_bytes <= 0 or len(urlencode({"query": query})) <= self.max_query_bytes:
            return query
        words = query.split()
        while len(words) > 1 and len(urlencode({"query": " ".join(words)})) > self.max_query_bytes:
            words = words[: max(1, int(len(words) * 0.9))]
        fitted = " ".join(words)
        if len(urlencode({"query": fitted})) > self.max_query_bytes:
            fitted = fitted[: max(1, self.max_query_bytes // 9)]
        return fitted

    def _pace(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval_seconds
        if wait > 0:
            time.sleep(wait)

    def _get(self, url: str) -> dict[str, Any]:
        headers = self._headers()
        authenticated = bool(headers.get("Authorization"))
        if authenticated and urlsplit(url).scheme.lower() != "https":
            raise ValueError(
                "refusing to send CASTORINI_API_TOKEN over non-HTTPS transport; "
                "set CASTORINI_BASE_URL to a verified HTTPS endpoint or use local Pyserini retrieval"
            )
        # urllib's default redirect handler can forward Authorization. Refuse
        # all redirects on authenticated requests, including same-origin ones,
        # until the caller explicitly configures the verified final endpoint.
        open_request = build_opener(_NoAuthenticatedRedirects()).open if authenticated else urlopen
        last_error: Exception | None = None
        retry_after: float | None = None
        for attempt in range(self.retries + 1):
            self._pace()
            request = Request(url, headers=headers, method="GET")
            try:
                with open_request(request, timeout=self.timeout_seconds) as response:
                    value = json.loads(response.read().decode("utf-8"))
                if not isinstance(value, dict):
                    raise RuntimeError("castorini API returned non-object JSON")
                return value
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = RuntimeError(f"castorini API HTTP {exc.code}: {detail}")
                if exc.code not in _RETRYABLE_STATUS:
                    break
                header = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    retry_after = float(header) if header else None
                except ValueError:
                    retry_after = None
            except URLError as exc:
                last_error = RuntimeError(f"castorini API unavailable: {exc.reason}")
            if attempt < self.retries:
                backoff = min(60.0, (2.0**attempt) + random.random())
                time.sleep(max(backoff, retry_after or 0.0))
        raise RuntimeError(f"castorini request failed after {self.retries + 1} attempt(s): {last_error}")
