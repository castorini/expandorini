"""Google Cloud Translation v2 adapter (stdlib only, like the castorini client)."""

from __future__ import annotations

import html
import json
import os
import random
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from expandorini.translate.base import TranslationResult, Translator

DEFAULT_ENDPOINT = "https://translation.googleapis.com/language/translate/v2"
API_KEY_ENV = "GOOGLE_TRANSLATE_API_KEY"
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class GoogleTranslator(Translator):
    def __init__(
        self,
        *,
        target_lang: str,
        source_lang: str = "en",
        api_key: str | None = None,
        endpoint: str | None = None,
        timeout_seconds: float = 30.0,
        retries: int = 5,
    ):
        self.target_lang = target_lang
        self.source_lang = source_lang
        self.endpoint = (endpoint or DEFAULT_ENDPOINT).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.retries = max(0, int(retries))
        self._api_key = (api_key or os.environ.get(API_KEY_ENV, "")).strip()
        if not self._api_key:
            raise RuntimeError(f"google translation needs an API key: set {API_KEY_ENV} (e.g. in .env)")

    def translate(self, text: str) -> TranslationResult:
        body = json.dumps(
            {"q": [text], "source": self.source_lang, "target": self.target_lang, "format": "text"}
        ).encode("utf-8")
        payload = self._post(body)
        try:
            translated = payload["data"]["translations"][0]["translatedText"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"google translation returned an unexpected payload: {payload!r:.300}") from exc
        cleaned = " ".join(html.unescape(str(translated)).split())
        return TranslationResult(cleaned or text, [])

    def info(self) -> dict[str, Any]:
        return {"provider": "google", "target_lang": self.target_lang, "source_lang": self.source_lang}

    def _post(self, body: bytes) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            request = Request(
                f"{self.endpoint}?key={self._api_key}",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    value = json.loads(response.read().decode("utf-8"))
                if not isinstance(value, dict):
                    raise RuntimeError("google translation API returned non-object JSON")
                return value
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                last_error = RuntimeError(f"google translation API HTTP {exc.code}: {detail}")
                if exc.code not in _RETRYABLE_STATUS:
                    break
            except URLError as exc:
                last_error = RuntimeError(f"google translation API unavailable: {exc.reason}")
            if attempt < self.retries:
                time.sleep(min(30.0, (2.0**attempt) + random.random()))
        raise RuntimeError(f"google translation failed after {self.retries + 1} attempt(s): {last_error}")
