"""Tests for the orchestration web tool's search fallback chain."""

import json
from urllib.parse import parse_qs, urlparse

import pytest

from orchestration.tools import web


def response(data):
    return {"status_code": 200, "body": json.dumps(data)}


def test_searxng_primary(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_SEARXNG_DEFAULT", "1")
    monkeypatch.setenv("SEARXNG_URL", "http://search.local/")
    calls = []

    def get(url, headers=None, timeout=None):
        calls.append(url)
        assert urlparse(url).netloc == "search.local"
        assert parse_qs(urlparse(url).query) == {"q": ["test & query"], "format": ["json"]}
        assert headers == {"Accept": "application/json"} and timeout == 10
        return response({"results": [{"title": "T", "url": "https://example.com", "content": "S"},
                                     {"title": "", "url": "https://example.org"}]})

    monkeypatch.setattr(web, "http_get", get)
    assert web.web_search("test & query") == [
        {"title": "T", "url": "https://example.com", "snippet": "S", "source": "searxng"}
    ]
    assert len(calls) == 1


@pytest.mark.parametrize("searx", [{"status_code": 0, "error": "connection refused"},
                                     {"status_code": 200, "body": '{"results": []}'}])
def test_fallback_to_duckduckgo(monkeypatch, searx):
    monkeypatch.setenv("ORCHESTRATOR_SEARXNG_DEFAULT", "1")
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if "localhost:8888" in url:
            return searx
        assert "duckduckgo.com" in url
        return {"status_code": 200, "body": '<a rel="nofollow" class="result__a" href="https://example.com">Title</a>'}

    monkeypatch.setattr(web, "http_get", get)
    assert web.web_search("test")[0]["title"] == "Title"
    assert len(calls) == 2


def test_fallback_to_wikipedia_query_after_empty_opensearch(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_SEARXNG_DEFAULT", "1")
    monkeypatch.setattr(web.time, "sleep", lambda _: None)
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if "localhost:8888" in url or "duckduckgo.com" in url:
            return {"status_code": 503, "error": "down"}
        if "action=opensearch" in url:
            return response(["test", [], [], []])
        assert "action=query" in url and "list=search" in url
        return response({"query": {"search": [{"title": "A B", "snippet": "<b>Found</b>"}]}})

    monkeypatch.setattr(web, "http_get", get)
    assert web.web_search("test") == [{"title": "A B", "url": "https://en.wikipedia.org/wiki/A_B",
                                       "snippet": "Found", "source": "wikipedia"}]
    assert len(calls) == 5


def test_disabled_skips_searxng(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_SEARXNG_DEFAULT", "0")
    monkeypatch.setattr(web, "_search_searxng", lambda *a, **k: pytest.fail("SearXNG called"))
    monkeypatch.setattr(web, "http_get", lambda *a, **k: {
        "status_code": 200,
        "body": '<a rel="nofollow" class="result__a" href="https://example.com">Title</a>',
    })
    assert web.web_search("test")[0]["title"] == "Title"
