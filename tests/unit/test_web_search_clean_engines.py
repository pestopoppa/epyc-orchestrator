"""Offline checks for SearXNG engine and domain filtering."""

import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from src.tools.web import search


@pytest.mark.parametrize("configured, expected", [
    (None, "google cse,yandex"),
    ("bing, yandex, BING", "yandex"),
    ("bing", "google cse,yandex"),
])
def test_searxng_requests_clean_engines(monkeypatch, configured, expected):
    monkeypatch.delenv("SEARXNG_ENGINES", raising=False)
    if configured is not None:
        monkeypatch.setenv("SEARXNG_ENGINES", configured)

    def urlopen(request, timeout):
        params = parse_qs(urlsplit(request.full_url).query)
        assert params["engines"] == [expected]
        assert params["safesearch"] == ["1"]
        return io.BytesIO(b'{"results": []}')

    monkeypatch.setattr(search.urllib.request, "urlopen", urlopen)
    assert search._search_searxng("Wikipedia") == []


def test_searxng_filters_before_limiting(monkeypatch):
    items = [
        {"engine": "bing", "engines": ["bing", "yandex"], "url": "https://example.org"},
        {"engine": "yandex", "engines": ["bing"], "url": "https://example.org"},
        {"engines": ["yandex"], "url": "https://www.Pornhub.com./video"},
        {"engines": ["google cse"], "url": "https://wowhead.com/spam"},
        {"engines": ["google cse"], "url": "https://en.wikipedia.org/wiki/Brussels"},
        {"engines": ["yandex"], "url": "https://en.wikipedia.org/wiki/Rome"},
    ]

    def urlopen(request, timeout):
        return io.BytesIO(json.dumps({"results": items}).encode())

    monkeypatch.setattr(search.urllib.request, "urlopen", urlopen)
    results = search._search_searxng("Wikipedia", max_results=2)
    assert [item["url"] for item in results] == [item["url"] for item in items[-2:]]
    assert [item["engines"] for item in results] == [["google cse"], ["yandex"]]
