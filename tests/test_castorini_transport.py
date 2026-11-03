"""Never send a hosted-search bearer token over HTTP or through a redirect."""

import io

import pytest
from urllib.request import Request

import expandorini.retrieval.castorini as castorini


def test_token_refuses_http_before_any_network_request(monkeypatch):
    monkeypatch.setenv("CASTORINI_API_TOKEN", "test-only-token")

    def unexpected_network(*args, **kwargs):
        pytest.fail("HTTP request must be rejected before opening a connection")

    monkeypatch.setattr(castorini, "urlopen", unexpected_network)
    monkeypatch.setattr(castorini, "build_opener", unexpected_network)
    engine = castorini.CastoriniSearcher("test-index", min_interval_seconds=0)
    with pytest.raises(ValueError, match="non-HTTPS"):
        engine._get("http://example.test/search")


def test_unauthenticated_http_remains_available(monkeypatch):
    monkeypatch.delenv("CASTORINI_API_TOKEN", raising=False)

    def open_request(request, timeout):
        assert request.get_header("Authorization") is None
        return io.BytesIO(b'{"candidates": []}')

    monkeypatch.setattr(castorini, "urlopen", open_request)
    engine = castorini.CastoriniSearcher("test-index", min_interval_seconds=0)
    assert engine._get("http://example.test/search") == {"candidates": []}


def test_https_token_uses_redirect_rejecting_opener(monkeypatch):
    monkeypatch.setenv("CASTORINI_API_TOKEN", "test-only-token")

    class FakeOpener:
        def open(self, request, timeout):
            assert request.get_header("Authorization") == "Bearer test-only-token"
            return io.BytesIO(b'{"candidates": []}')

    def build_opener(handler):
        assert isinstance(handler, castorini._NoAuthenticatedRedirects)
        return FakeOpener()

    monkeypatch.setattr(castorini, "build_opener", build_opener)
    engine = castorini.CastoriniSearcher("test-index", min_interval_seconds=0)
    assert engine._get("https://example.test/search") == {"candidates": []}


@pytest.mark.parametrize("destination", [
    "https://example.test/redirected",
    "https://other.example.test/search",
    "http://example.test/search",
])
def test_authenticated_redirects_are_rejected(destination):
    handler = castorini._NoAuthenticatedRedirects()
    request = Request("https://example.test/search", headers={"Authorization": "Bearer test-only-token"})
    with pytest.raises(RuntimeError, match="do not follow redirects"):
        handler.redirect_request(request, None, 302, "Found", {}, destination)
