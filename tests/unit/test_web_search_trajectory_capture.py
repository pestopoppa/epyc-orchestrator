"""SearXNG trajectory capture and post-hoc leakage checks."""

import io
import json
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import pytest

from orchestration.tools import web
from src.tools.web import search, trajectory_capture

QUERY = "Apollo 11 lunar module"


@pytest.fixture
def payload():
    return {
        "query": QUERY,
        "number_of_results": 143,
        "results": [
            {
                "url": "https://www.nasa.gov/mission/apollo-11/",
                "title": "Apollo 11 Mission Overview",
                "content": "The lunar module <b>Eagle</b> landed in the Sea of Tranquility.",
                "engine": "google",
                "engines": ["google", "bing"],
                "score": 4.5,
                "positions": [1, 2],
                "category": "general",
            },
            {
                "url": "https://airandspace.si.edu/explore/stories/apollo-11",
                "title": "Apollo 11",
                "content": "The first crewed Moon landing took place in July 1969.",
                "engines": ["brave"],
                "score": 1.0,
            },
        ],
        "unresponsive_engines": [["duckduckgo", "timeout"]],
    }


@pytest.fixture(params=[search, web], ids=["registered", "orchestration"])
def backend(request, monkeypatch):
    module = request.param
    monkeypatch.delenv(trajectory_capture.CAPTURE_PATH_ENV, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_SEARXNG_DEFAULT", "1")
    monkeypatch.setattr(search, "_SEARXNG_DEFAULT", True)
    return module


def stub_response(monkeypatch, backend, body):
    def check_request(url):
        assert parse_qs(urlparse(url).query) == {"q": [QUERY], "format": ["json"]}

    if backend is search:

        def urlopen(request, timeout):
            check_request(request.full_url)
            assert timeout == 10
            return io.BytesIO(body.encode("utf-8"))

        monkeypatch.setattr(search.urllib.request, "urlopen", urlopen)
    else:

        def http_get(url, *, headers, timeout):
            check_request(url)
            assert headers == {"Accept": "application/json"}
            assert timeout == 10
            return {"status_code": 200, "body": body}

        monkeypatch.setattr(web, "http_get", http_get)


def test_capture_is_off_by_default(backend, monkeypatch, payload):
    stub_response(monkeypatch, backend, json.dumps(payload))
    monkeypatch.setattr(
        backend, "capture_search", lambda *_: pytest.fail("capture called with no opt-in")
    )
    assert len(backend._search_searxng(QUERY)) == 2


def test_capture_appends_hits_without_changing_live_results(
    backend, monkeypatch, tmp_path, payload
):
    stub_response(monkeypatch, backend, json.dumps(payload))
    baseline = backend.web_search(QUERY, max_results=1)
    path = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv(trajectory_capture.CAPTURE_PATH_ENV, str(path))
    captured = backend.web_search(QUERY, max_results=1)
    if backend is search:
        assert captured["backend"] == "searxng"
        assert captured["results"] == baseline["results"]
    else:
        assert captured == baseline
    backend._search_searxng(QUERY)

    first, second = [json.loads(line) for line in path.read_text().splitlines()]
    assert datetime.fromisoformat(first.pop("ts")).utcoffset().total_seconds() == 0
    assert first == {
        "task_id": None,
        "query": QUERY,
        "results": [
            {
                "url": "https://www.nasa.gov/mission/apollo-11/",
                "title": "Apollo 11 Mission Overview",
                "snippet": "The lunar module <b>Eagle</b> landed in the Sea of Tranquility.",
                "engines": ["google", "bing"],
                "score": 4.5,
            }
        ],
        "result_count": 1,
    }
    assert second["result_count"] == len(second["results"]) == 2
    assert second["results"][0] == first["results"][0]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('{"results": []}', None),
        ("<html>bad gateway</html>", Exception),
        ('{"results": [null]}', AttributeError),
    ],
)
def test_empty_and_malformed_attempts(backend, monkeypatch, tmp_path, body, error):
    stub_response(monkeypatch, backend, body)
    path = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv(trajectory_capture.CAPTURE_PATH_ENV, str(path))

    if backend is search and error is not None:
        with pytest.raises(error):
            backend._search_searxng(QUERY)
    else:
        assert backend._search_searxng(QUERY) == []

    row = json.loads(path.read_text())
    assert row["query"] == QUERY
    assert row["results"] == []
    assert row["result_count"] == 0


def test_capture_write_failure_preserves_search(backend, monkeypatch, tmp_path, payload, caplog):
    stub_response(monkeypatch, backend, json.dumps(payload))
    monkeypatch.setenv(trajectory_capture.CAPTURE_PATH_ENV, str(tmp_path))

    assert len(backend._search_searxng(QUERY)) == 2
    assert "SearXNG trajectory capture failed" in caplog.text


def test_audit_leakage_detects_exact_and_partial_matches():
    record = {
        "query": "Apollo 11 lunar module",
        "results": [
            {
                "url": "https://example.org/Sea%20of%20Tranquility",
                "title": "Apollo 11 Mission Overview",
                "snippet": "The lunar module <b>EAGLE</b> landed in the Sea of Tranquility.",
            }
        ],
    }
    references = {
        "answer": trajectory_capture.fingerprint("Sea of Tranquility"),
        "context": trajectory_capture.fingerprint("Apollo 11 lunar module Eagle"),
        "short_answer": trajectory_capture.fingerprint("Eagle"),
        "unrelated": trajectory_capture.fingerprint("Apollo 13 command module"),
        "empty": trajectory_capture.fingerprint("  "),
    }
    findings = {
        (hit["reference"], hit["field"], hit["result_index"]): (hit["exact_match"], hit["overlap"])
        for hit in trajectory_capture.audit_leakage(record, references)
    }
    assert findings == {
        ("context", "query", None): (False, 2 / 3),
        ("answer", "url", 0): (True, 1.0),
        ("answer", "snippet", 0): (True, 1.0),
        ("context", "snippet", 0): (False, 1 / 3),
        ("short_answer", "snippet", 0): (True, 1.0),
    }
