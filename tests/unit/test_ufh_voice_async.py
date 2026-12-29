"""Dual-track async frontdoor interlocutor routes (offline)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import ufh_voice_async as va


def parse(text):
    out = []
    for block in text.strip().split("\n\n"):
        name, data = "message", None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                raw = line[6:]
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = raw
        out.append((name, data))
    return out


@pytest.fixture(autouse=True)
def _clean():
    va._SESSIONS.clear()
    va._JOB_INDEX.clear()
    yield


def make(runner, searcher=None):
    app = FastAPI()
    app.include_router(va.router)
    app.state.ufh_voice_runner = runner
    app.state.ufh_voice_searcher = searcher
    return TestClient(app)


def echo(prompt, role):
    if role == "frontdoor" and "Summarize" in prompt:
        return "Done. It works."
    return f"{role}: Hello there. Second sentence."


def poll_job(c, sid, status="ready"):
    for _ in range(100):
        jobs = c.get("/v1/ufh/voice/jobs", params={"session_id": sid}).json()["jobs"]
        if jobs and jobs[0]["status"] == status:
            return jobs[0]
        time.sleep(0.02)
    raise AssertionError(jobs)


def test_routing():
    assert va.route_turn("refactor this module", "s", "en", "fast")[0] == "coder_escalation"
    assert va.route_turn("design the system architecture", "s", "en", "fast")[0] == "architect_general"
    assert va.route_turn("ask the specialist", "s", "en", "fast")[0] == "coder_escalation"
    assert va.route_turn("how are you today?", "s", "en", "fast")[0] == "frontdoor"
    t = time.perf_counter()
    va.route_turn("what time is it", "s", "en", "balanced")
    assert time.perf_counter() - t < 0.05


def test_direct_path():
    with make(echo) as c:
        r = c.post("/v1/ufh/voice/converse", json={"prompt": "how are you?", "session_id": "d1"})
        ev = parse(r.text)
    names = [n for n, _ in ev]
    assert names[0] == "turn_start" and names[-2:] == ["turn_end", "done"]
    assert names.count("token") == 2
    assert ev[0][1]["session_id"] == "d1" and ev[-1][1] == "[DONE]"
    assert [h["role"] for h in va._SESSIONS["d1"].history] == ["user", "assistant"]


@pytest.mark.parametrize("prompt,role", [
    ("please refactor and debug this", "coder_escalation"),
    ("explain the architecture trade-offs", "architect_general"),
    ("What is the weather in Rome today?", "research"),
])
@pytest.mark.parametrize("lang", ["en", "it"])
def test_escalation_flow(prompt, role, lang):
    with make(echo) as c:
        r = c.post("/v1/ufh/voice/converse", json={"prompt": prompt, "session_id": "e1", "language": lang})
        ev = parse(r.text)
        assert [n for n, _ in ev] == ["preamble", "escalation_started", "done"]
        pre = ev[0][1]
        assert pre["target_role"] == role and pre["role"] == "frontdoor"
        assert pre["content"] == va._PREAMBLES[lang][role]
        assert ev[1][1]["role"] == role
        job = poll_job(c, "e1")
        assert job["job_id"] == ev[1][1]["job_id"]
        assert job["spoken_summary"] == "Done. It works." and role in job["full_answer"]
        assert job["prompt_preview"] and job["completed_at"]
    assert any(h["text"] == "Done. It works." for h in va._SESSIONS["e1"].history)


@pytest.mark.parametrize("role", sorted(va.ESCALATION_ROLES))
def test_background_roles_use_repl(monkeypatch, role):
    from src.api.routes import chat

    state = SimpleNamespace(llm_primitives=object())

    async def handle_chat(request, actual_state):
        assert actual_state is state
        assert request.prompt == "What is the weather in Rome today?"
        assert request.force_mode == "repl"
        assert request.role == ("frontdoor" if role == "research" else role)
        return SimpleNamespace(answer="Weather answer")

    monkeypatch.setattr(va, "get_state", lambda: state)
    monkeypatch.setattr(chat, "_handle_chat", handle_chat)
    request = SimpleNamespace(app=FastAPI())
    request.app.state.llm_primitives = object()
    assert asyncio.run(
        va._run_role(request, "What is the weather in Rome today?", role)
    ) == "Weather answer"


def test_events_replay_ready():
    with make(echo) as c:
        c.post("/v1/ufh/voice/converse", json={"prompt": "refactor this", "session_id": "r1"})
        job = poll_job(c, "r1")
    va._SESSIONS["r1"].jobs[job["job_id"]].delivered = False

    class Req:
        async def is_disconnected(self):
            return False

    async def go():
        resp = await va.voice_events("r1", Req())
        it = resp.body_iterator
        first = await it.__anext__()
        assert len(va._SESSIONS["r1"].subscribers) == 1
        await it.aclose()
        return first

    first = asyncio.run(go())
    d = json.loads(first.split("data: ", 1)[1])
    assert d["type"] == "background_ready" and d["job_id"] == job["job_id"]
    assert d["full_answer"] and d["spoken_summary"]
    assert not va._SESSIONS["r1"].subscribers


def test_live_publish_to_subscriber():
    async def go():
        sess = va._get_session("L")
        q = asyncio.Queue()
        sess.subscribers.append(q)
        va._publish(sess, "background_ready", {"type": "background_ready"})
        return await q.get()

    assert asyncio.run(go())[0] == "background_ready"


def test_cancel():
    async def slow(prompt, role):
        await asyncio.sleep(30)

    with make(slow) as c:
        ev = parse(c.post("/v1/ufh/voice/converse", json={"prompt": "debug this", "session_id": "c1"}).text)
        jid = ev[1][1]["job_id"]
        r = c.post(f"/v1/ufh/voice/jobs/{jid}/cancel")
        assert r.json() == {"job_id": jid, "status": "cancelled"}
        assert poll_job(c, "c1", "cancelled")
        assert c.post("/v1/ufh/voice/jobs/nope/cancel").status_code == 404


def test_background_failure_and_direct_error():
    def boom(prompt, role):
        raise RuntimeError("kaput")

    with make(boom) as c:
        c.post("/v1/ufh/voice/converse", json={"prompt": "debug this", "session_id": "f1"})
        job = poll_job(c, "f1", "failed")
        assert "kaput" in job["error"]
        ev = parse(c.post("/v1/ufh/voice/converse", json={"prompt": "hi", "session_id": "f2"}).text)
        assert [n for n, _ in ev] == ["turn_start", "error", "done"]


def test_extractive_fallback_when_summary_fails():
    def runner(prompt, role):
        if "Summarize" in prompt:
            raise RuntimeError("no")
        return "```py\nx=1\n```\nFirst point. Second point. Third point."

    with make(runner) as c:
        c.post("/v1/ufh/voice/converse", json={"prompt": "implement it", "session_id": "x1"})
        job = poll_job(c, "x1")
    assert job["spoken_summary"] == "First point. Second point."
    assert "```" in job["full_answer"]


def test_jobs_empty_and_validation():
    with make(echo) as c:
        assert c.get("/v1/ufh/voice/jobs", params={"session_id": "none"}).json() == {"session_id": "none", "jobs": []}
        assert c.post("/v1/ufh/voice/converse", json={"prompt": "x", "language": "fr"}).status_code == 422


@pytest.mark.parametrize("language, spoken_language", [("en", "English"), ("it", "Italian")])
def test_research_uses_searxng_and_spoken_synthesis(language, spoken_language):
    def searcher(query, limit, timeout):
        assert (query, limit, timeout) == ("weather in Brussels today", 6, 6.0)
        return [{"title": "Brussels forecast", "content": "Light rain and 9 degrees."}]

    answer = "Expect light rain and nine degrees." if language == "en" else "Pioggia debole e nove gradi."

    def runner(prompt, role):
        assert role == "frontdoor"
        assert f"natural spoken {spoken_language}" in prompt
        assert "Light rain and 9 degrees." in prompt
        assert "Never output JSON, URLs, markdown, or the word 'None'." in prompt
        return answer

    with make(runner, searcher) as c:
        c.post("/v1/ufh/voice/converse", json={
            "prompt": "Hello, what's the weather in Brussels today?",
            "session_id": "weather",
            "language": language,
        })
        job = poll_job(c, "weather")
    assert job["spoken_summary"] == job["full_answer"] == answer


@pytest.mark.parametrize("followup", [
    "No, I'll just wait for you to tell me what the weather is.",
    "What is the Brussels weather forecast?",
    "Okay, thanks.",
])
def test_running_job_followup_does_not_escalate(followup):
    async def runner(prompt, role):
        if role == "research":
            await asyncio.Event().wait()
        assert "Active background jobs:" in prompt
        assert "research checking 'What is the weather in Brussels today?'" in prompt
        return "I'm still checking."

    with make(runner) as c:
        first = c.post("/v1/ufh/voice/converse", json={
            "prompt": "What is the weather in Brussels today?", "session_id": "wait",
        })
        job_id = parse(first.text)[1][1]["job_id"]
        reply = c.post("/v1/ufh/voice/converse", json={"prompt": followup, "session_id": "wait"})
        assert [name for name, _ in parse(reply.text)] == ["turn_start", "token", "turn_end", "done"]
        jobs = c.get("/v1/ufh/voice/jobs", params={"session_id": "wait"}).json()["jobs"]
        assert [(job["job_id"], job["status"]) for job in jobs] == [(job_id, "running")]
        c.post(f"/v1/ufh/voice/jobs/{job_id}/cancel")


@pytest.mark.parametrize("bad", ['{"answer": "rain"}', '["rain"]', "None", "null", ""])
@pytest.mark.parametrize("prompt", [
    "What is the weather in Brussels today?",
    "Refactor this module",
    "Explain the architecture",
])
def test_invalid_background_answer_fails_closed(bad, prompt):
    searcher = None
    if "weather" in prompt:
        def searcher(query, limit, timeout):
            return [{"title": "Forecast", "snippet": "Rain"}]

    with make(lambda prompt, role: bad, searcher) as c:
        c.post("/v1/ufh/voice/converse", json={"prompt": prompt, "session_id": "invalid"})
        job = poll_job(c, "invalid", "failed")
    assert job["spoken_summary"] is job["full_answer"] is None


@pytest.mark.parametrize("bad", ['{"answer": "done"}', "None"])
def test_invalid_specialist_summary_uses_plain_fallback(bad):
    def runner(prompt, role):
        return bad if role == "frontdoor" else "The module is ready."

    with make(runner) as c:
        c.post("/v1/ufh/voice/converse", json={"prompt": "Refactor this", "session_id": "summary"})
        job = poll_job(c, "summary")
    assert job["spoken_summary"] == job["full_answer"] == "The module is ready."


def test_searxng_filters_bing_and_blocked_domains(monkeypatch):
    monkeypatch.delenv("SEARXNG_ENGINES", raising=False)
    clean = {"engine": "yandex", "engines": ["yandex"], "url": "https://en.wikipedia.org/wiki/Rome", "title": "Rome"}

    def urlopen(request, timeout):
        params = parse_qs(urlsplit(request.full_url).query)
        assert params["engines"] == ["google cse,yandex"]
        assert params["safesearch"] == ["1"]
        items = [
            dict(clean, engine="bing"),
            dict(clean, engines=["bing"]),
            dict(clean, url="https://www.pornhub.com/video"),
            clean,
        ]
        return io.BytesIO(json.dumps({"results": items}).encode())

    monkeypatch.setattr(va, "urlopen", urlopen)
    assert va._searxng_search("Rome", limit=1) == [clean]


def test_github_lookup_enriches_top_hit(monkeypatch):
    def urlopen(request, timeout):
        url = urlsplit(request.full_url)
        assert url.netloc == "api.github.com"
        if url.path == "/search/repositories":
            assert parse_qs(url.query) == {"q": ["epyc-root"], "per_page": ["3"]}
            payload = {"items": [{
                "full_name": "example/epyc-root", "html_url": "https://github.com/example/epyc-root",
                "description": "Project coordination",
            }]}
        else:
            assert url.path == "/repos/example/epyc-root/readme"
            payload = {"content": base64.b64encode(b"Tracks project handoffs.").decode()}
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(va, "urlopen", urlopen)
    assert "Tracks project handoffs." in va._github_lookup("epyc-root")[0]["snippet"]


def test_github_question_routes_to_grounded_synthesis():
    def github(query, limit, timeout):
        assert (query, limit, timeout) == ("epyc-root", 3, 6.0)
        return [{"title": "example/epyc-root", "snippet": "Tracks project handoffs."}]

    def runner(prompt, role):
        assert role == "frontdoor"
        assert "Live search results:" in prompt
        assert "example/epyc-root: Tracks project handoffs." in prompt
        return "The repository tracks project handoffs."

    with make(runner) as c:
        c.app.state.ufh_voice_github_searcher = github
        c.post("/v1/ufh/voice/converse", json={
            "prompt": "Tell me about the epyc-root github repo", "session_id": "github",
        })
        assert poll_job(c, "github")["full_answer"] == "The repository tracks project handoffs."


@pytest.mark.parametrize("name, argument, target", [
    ("web_search", "query", "research"),
    ("github_lookup", "query", "research"),
    ("delegate_specialist", "prompt", "coder_escalation"),
    ("delegate_architect", "prompt", "architect_general"),
    (None, None, "frontdoor"),
])
def test_native_frontdoor_tool_dispatch(name, argument, target):
    calls = []

    async def router(prompt, tools):
        assert {tool["function"]["name"] for tool in tools} == {
            "web_search", "github_lookup", "workspace_status", "delegate_specialist", "delegate_architect",
        }
        if name is None:
            assert "Hello there" in prompt
            return {"content": "Hello there!"}
        return {"tool_calls": [{"type": "function", "id": "call_1", "function": {
            "name": name, "arguments": json.dumps({argument: "Tool input"}),
        }}]}

    def search(kind):
        def lookup(query, limit, timeout):
            assert query == "Tool input"
            calls.append(kind)
            return [{"title": "Result", "snippet": "Grounding fact."}]
        return lookup

    def runner(prompt, role):
        if role != "frontdoor":
            assert "Tool input" in prompt
            calls.append(role)
        elif target == "research":
            assert "Grounding fact." in prompt
        else:
            assert "Summarize" in prompt
        return "Grounded answer."

    with make(runner, search("web_search")) as c:
        c.app.state.ufh_voice_tool_router = router
        c.app.state.ufh_voice_github_searcher = search("github_lookup")
        response = c.post("/v1/ufh/voice/converse", json={
            "prompt": "Hello there" if name is None else "Can you help me?", "session_id": "native",
        })
        events = parse(response.text)
        if name is None:
            assert [data["content"] for event, data in events if event == "token"] == ["Hello there!"]
            assert not c.get("/v1/ufh/voice/jobs", params={"session_id": "native"}).json()["jobs"]
        elif target == "research":
            assert events[0][1]["tool"] == name
            assert [data["content"] for event, data in events if event == "token"] == [
                "Grounded answer."
            ]
            assert not c.get("/v1/ufh/voice/jobs", params={"session_id": "native"}).json()["jobs"]
        else:
            assert events[1][1]["role"] == target
            assert poll_job(c, "native")["full_answer"] == "Grounded answer."
    assert calls == ([name if target == "research" else target] if name else [])


def test_live_frontdoor_openai_request(monkeypatch):
    import httpx

    client = httpx.AsyncClient
    message = {"role": "assistant", "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"Rome weather"}'},
    }]}

    def respond(request):
        assert str(request.url) == "http://localhost:8070/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "frontdoor"
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert payload["tools"] == va.FRONTDOOR_TOOLS
        assert payload["tool_choice"] == "auto"
        assert payload["messages"][0]["role"] == "system"
        assert "Sunday, December 27, 2026, 14:05 UTC+02:00" in payload["messages"][0]["content"]
        assert payload["messages"][-1] == {"role": "user", "content": "Look up Rome weather."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setattr(va, "get_config", lambda: SimpleNamespace(
        server_urls=SimpleNamespace(frontdoor="http://localhost:8070"),
    ))
    monkeypatch.setattr(va, "datetime", _FixedLocalDatetime)
    request = SimpleNamespace(app=FastAPI())
    result = asyncio.run(va._frontdoor_message(request, "Look up Rome weather."))
    assert va._frontdoor_tool(result) == ("web_search", "Rome weather")


class _FixedLocalDatetime:
    @staticmethod
    def now():
        local = datetime(2026, 12, 27, 14, 5, tzinfo=timezone(timedelta(hours=2)))
        return SimpleNamespace(astimezone=lambda: local)


def test_lookup_synthesis_injects_local_datetime_into_system_message(monkeypatch):
    monkeypatch.setattr(va, "datetime", _FixedLocalDatetime)
    app = FastAPI()
    app.state.ufh_voice_searcher = lambda *args, **kwargs: [{"title": "Forecast", "snippet": "Rain."}]

    def llm_call(prompt, *, role, system_prompt, enable_thinking):
        assert role == "frontdoor"
        assert enable_thinking is False
        assert "Forecast: Rain." in prompt
        assert "Sunday, December 27, 2026, 14:05 UTC+02:00" in system_prompt
        return "Rain is expected."

    app.state.llm_primitives = SimpleNamespace(llm_call=llm_call)
    answer = asyncio.run(va._research_answer(
        SimpleNamespace(app=app), "Weather?", "en", "web_search", "weather"
    ))
    assert answer == "Rain is expected."


def test_searxng_secondary_runs_after_primary_results_are_filtered(monkeypatch):
    monkeypatch.delenv("SEARXNG_ENGINES", raising=False)
    requests = []
    clean = {"engine": "wikipedia", "engines": ["wikipedia"], "url": "https://en.wikipedia.org/wiki/Rome", "title": "Rome"}
    blocked = [
        dict(clean, engine="bing"),
        dict(clean, url="https://www.pornhub.com/video"),
        dict(clean, url="https://mail.yahoo.com/spam"),
        dict(clean, engines=["wikipedia", " Bing "]),
        dict(clean, title=""),
    ]

    def urlopen(request, timeout):
        params = parse_qs(urlsplit(request.full_url).query)
        requests.append(params["engines"][0])
        assert params["safesearch"] == ["1"]
        results = blocked if len(requests) == 1 else [*blocked, clean, clean]
        return io.BytesIO(json.dumps({"results": results}).encode())

    monkeypatch.setattr(va, "urlopen", urlopen)
    assert va._searxng_search("Rome") == [clean]
    assert requests == ["google cse,yandex", "wikipedia,wikidata,duckduckgo"]


@pytest.mark.parametrize("stage", ["first", "synthesis", "lookup_error"])
@pytest.mark.parametrize("bad", ["", '{"answer": "leak"}'])
@pytest.mark.parametrize("retry", ["A clean answer.", "[invalid retry]"])
def test_native_voice_retries_once_without_tools(stage, bad, retry):
    calls = []

    def router(prompt, tools):
        calls.append("routing")
        assert tools == va.FRONTDOOR_TOOLS
        if stage == "first":
            return {"content": bad}
        return {"tool_calls": [{"function": {
            "name": "web_search", "arguments": '{"query":"Rome"}',
        }}]}

    def lookup(query, **kwargs):
        calls.append("lookup")
        if stage == "lookup_error":
            raise RuntimeError("Lookup failed")
        return [{"title": "Rome", "snippet": "A grounding fact."}]

    def runner(prompt, role):
        assert role == "frontdoor"
        if "Live search results:" in prompt:
            calls.append("synthesis")
            return bad
        assert "without tools" in prompt
        assert "A grounding fact." not in prompt
        calls.append("retry")
        return retry

    with make(runner, lookup) as c:
        c.app.state.ufh_voice_tool_router = router
        response = c.post("/v1/ufh/voice/converse", json={"prompt": "Look up Rome", "session_id": "retry"})
        events = parse(response.text)
        assert not c.get("/v1/ufh/voice/jobs", params={"session_id": "retry"}).json()["jobs"]
    expected = {"first": [], "synthesis": ["lookup", "synthesis"], "lookup_error": ["lookup"]}
    assert calls == ["routing", *expected[stage], "retry"]
    if retry.startswith("["):
        assert [event for event, _ in events] == ["turn_start", "error", "done"]
        assert [entry["role"] for entry in va._get_session("retry").history] == ["user"]
    else:
        assert [data["content"] for event, data in events if event == "token"] == [retry]
