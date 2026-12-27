"""Dual-track async frontdoor interlocutor routes (offline)."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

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
