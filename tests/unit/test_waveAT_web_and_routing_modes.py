import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlparse

import pytest

from src.api.routes.chat_routing import _select_mode, detect_tool_requirement
from src.tools.web import search


class Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return json.dumps(self.data).encode()


def test_wikipedia_fallback_and_enrichment(monkeypatch):
    monkeypatch.setattr(search, "_SEARXNG_DEFAULT", True)
    monkeypatch.setattr(search, "_search_searxng", Mock(side_effect=RuntimeError("down")))
    monkeypatch.setattr(search, "_search_duckduckgo", Mock(return_value=[]))
    calls = []

    def urlopen(request, timeout):
        params = parse_qs(urlparse(request.full_url).query)
        calls.append((params, timeout, request.get_header("User-agent")))
        if params.get("list"):
            return Response({"query": {"search": [
                {"title": "Ada Lovelace", "pageid": 42, "snippet": "<b>Ada</b> &amp; computing"},
            ]}})
        return Response({"query": {"pages": {"42": {
            "title": "Ada Lovelace", "extract": "Ada Lovelace was a computing pioneer."
        }}}})

    monkeypatch.setattr(search.urllib.request, "urlopen", urlopen)
    result = search.web_search("Ada Lovelace")
    assert result["success"] and result["backend"] == "wikipedia_api"
    assert result["results"] == [{"title": "Ada Lovelace", "url": "https://en.wikipedia.org/wiki/Ada_Lovelace", "snippet": "Ada Lovelace was a computing pioneer."}]
    assert calls[0] == ({"action": ["query"], "list": ["search"], "srsearch": ["Ada Lovelace"], "format": ["json"], "srlimit": ["5"]}, 8, "epyc-orchestrator/1.0")
    assert calls[1][0]["pageids"] == ["42"] and calls[1][1] == 6


def test_extract_failure_preserves_clean_snippet(monkeypatch):
    responses = iter([Response({"query": {"search": [{"title": "A/B", "pageid": 1, "snippet": "<b>One</b> &amp; two"}]}}), OSError("down")])

    def urlopen(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(search.urllib.request, "urlopen", urlopen)
    assert search._search_wikipedia_api("one") == [{"title": "A/B", "url": "https://en.wikipedia.org/wiki/A/B", "snippet": "One & two"}]


@pytest.mark.parametrize("phrase", ["web search", "search the web", "search online", "look up online"])
def test_web_tool_requirement(phrase):
    assert detect_tool_requirement(f"Use {phrase} to find: Who won?") == (True, "web_search")


@pytest.mark.parametrize("prompt", [
    "Use web search to find: Who won?",
    "Problem node_1: x=1\nProblem node_2: use node_1\nProblem node_3: use node_2\nsolution = [...]",
    "What is the result? Calculate it.",
])
def test_required_repl_overrides_memrl(prompt, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_SYMBOLIC_GUARD", "1")
    router = SimpleNamespace(route_with_mode=Mock(return_value=(None, None, "direct")))
    assert _select_mode(prompt, "", SimpleNamespace(hybrid_router=router)) == "repl"
    router.route_with_mode.assert_not_called()


def test_wikipedia_relevance_guard_and_backend_order(monkeypatch):
    monkeypatch.setattr(search, "_SEARXNG_DEFAULT", True)
    calls = []

    def backend(name, results):
        def run(*args, **kwargs):
            calls.append(name)
            return results
        return run

    monkeypatch.setattr(search, "_search_searxng", backend("searxng", []))
    monkeypatch.setattr(search, "_search_duckduckgo", backend("duckduckgo", []))
    monkeypatch.setattr(search, "_search_wikipedia_api", backend("wikipedia", [
        {"title": "Unrelated", "url": "https://example.com", "snippet": "Nothing here"}
    ]))
    result = search.web_search("Ada Lovelace")
    assert calls == ["searxng", "duckduckgo", "wikipedia"]
    assert result["success"] is False
