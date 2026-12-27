"""Dual-Track Async Frontdoor Interlocutor routes (UFH voice mode).

Fast conversational turns stream directly from the frontdoor; heavy requests
(deep code / architecture) are escalated to a background asyncio task so Voice
Mode returns to Listening immediately, and the result arrives later through a
per-session SSE channel (``background_ready``), a polling endpoint, or both.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.state import get_state
from src.voice.context_manager import InterlocutorContextManager
from src.voice.contracts import VoiceTurn
from src.voice.d5_routing import PromptRuleD5Policy
from src.voice.tts_text_normalize import normalize_for_tts

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_SESSIONS = 64
MAX_JOBS_PER_SESSION = 16
MAX_REPLAY = 16
KEEPALIVE_S = 15.0
ESCALATION_ROLES = frozenset({"coder_escalation", "architect_general", "research"})

_ARCHITECT_RE = re.compile(
    r"\b(architect(?:ure|ural)?|system design|design (?:a|the) system|trade-?offs?|"
    r"architetto|architettura|progett(?:a|are) (?:un|il) sistema)\b", re.I)
_CODER_RE = re.compile(
    r"\b(refactor\w*|debug\w*|algorithm\w*|proof|prove|implement\w*|stack ?trace|"
    r"unit tests?|multi-?step|code review|specialist|rifattori\w*|algoritmo|dimostra\w*|"
    r"implementa\w*|specialista|scrivi (?:il )?codice)\b", re.I)
_RESEARCH_RE = re.compile(
    r"\b(search|look ?up|find out|fact[- ]?check|verify|latest|current|recent|news|"
    r"history|historical|treaty|war|battle|president|prime minister|nobel|population|"
    r"when (?:was|did)|who (?:won|invented|discovered|wrote|signed)|what year|exact date|"
    r"cerca|verifica|notizie|storia|storico|quando (?:è|fu)|chi ha vinto|in che anno)\b", re.I)

_PREAMBLES = {
    "en": {
        "coder_escalation": "Good one, let me bring in a specialist for that. I'll tell you as soon as it's ready.",
        "architect_general": "That needs some careful thought, so I'm asking the architect. I'll let you know when it's done.",
        "research": "Let me look that up for you right now. Keep talking while I check.",
    },
    "it": {
        "coder_escalation": "Bella domanda, chiamo uno specialista. Ti avviso appena è pronto.",
        "architect_general": "Serve un ragionamento approfondito, quindi consulto l'architetto. Ti dico appena ho fatto.",
        "research": "Controllo subito per te. Continua pure a parlare mentre cerco.",
    },
}
_STYLE = {
    "en": "Reply in concise spoken English, plain sentences, no markdown.",
    "it": "Rispondi in italiano parlato, conciso, frasi semplici, senza markdown.",
}


class VoiceConverseRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    session_id: str = Field(default_factory=lambda: f"voice-{uuid.uuid4().hex[:12]}")
    language: Literal["en", "it"] = "en"
    routing_effort: Literal["ultra_fast", "fast", "balanced", "quality"] = "fast"
    x_terseness_scale: float = 1.0
    cancel_token: str | None = None


@dataclass
class _Job:
    job_id: str
    session_id: str
    role: str
    prompt: str
    status: str = "running"
    spoken_summary: str | None = None
    full_answer: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    task: asyncio.Task | None = None
    delivered: bool = False

    def view(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "role": self.role, "status": self.status,
            "prompt_preview": self.prompt[:80], "spoken_summary": self.spoken_summary,
            "full_answer": self.full_answer, "created_at": self.created_at,
            "completed_at": self.completed_at, "error": self.error,
        }


class _Session:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.history: list[dict[str, Any]] = []
        self.jobs: OrderedDict[str, _Job] = OrderedDict()
        self.subscribers: list[asyncio.Queue] = []
        self.ctx = InterlocutorContextManager()
        self.turn_no = 0


_SESSIONS: OrderedDict[str, _Session] = OrderedDict()
_JOB_INDEX: dict[str, str] = {}


def _sse(event: str, data: Any) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _get_session(session_id: str) -> _Session:
    sess = _SESSIONS.get(session_id)
    if sess is None:
        sess = _SESSIONS[session_id] = _Session(session_id)
        while len(_SESSIONS) > MAX_SESSIONS:
            for sid, old in _SESSIONS.items():
                if not any(j.status == "running" for j in old.jobs.values()):
                    for jid in old.jobs:
                        _JOB_INDEX.pop(jid, None)
                    del _SESSIONS[sid]
                    break
            else:
                break
    _SESSIONS.move_to_end(session_id)
    return sess


def route_turn(prompt: str, session_id: str, language: str, effort: str) -> tuple[str, str]:
    """Fast (<50ms, no I/O) routing: returns (target_role, reason)."""
    if _ARCHITECT_RE.search(prompt):
        return "architect_general", "architect_cue"
    if _CODER_RE.search(prompt):
        return "coder_escalation", "complexity_cue"
    if effort == "ultra_fast":
        return "frontdoor", "ultra_fast"
    if _RESEARCH_RE.search(prompt):
        return "research", "factual_lookup_cue"
    try:
        turn = VoiceTurn(turn_id="route", session_id=session_id, audio_chunk=b"",
                         language=language, transcript=prompt)
        dec = PromptRuleD5Policy().evaluate(turn)
        if effort == "quality" and dec.route_to_orchestrator and len(prompt.split()) > 40:
            return "architect_general", f"d5:{dec.reason}"
        if dec.route_to_orchestrator and len(prompt.split()) > 60:
            return "coder_escalation", f"d5:{dec.reason}"
        if dec.route_to_orchestrator:
            return "research", f"d5:{dec.reason}"
        return "frontdoor", f"d5:{dec.reason}"
    except Exception:  # routing must never block the turn
        return "frontdoor", "d5_error"


def _build_prompt(sess: _Session, prompt: str, language: str, terse: float, role: str) -> str:
    history = list(sess.history)
    try:
        res = sess.ctx.prepare_context(session_id=sess.session_id, history=history,
                                       active_turn={"turn_id": "active", "role": "user", "text": prompt})
        lines = [f"{t.role}: {t.effective_text}" for t in res.retained_turns if t.effective_text]
        if res.summary_text:
            lines.insert(0, f"Summary: {res.summary_text}")
    except Exception:
        lines = [f"{h['role']}: {h['text']}" for h in history[-12:]]
    style = _STYLE[language] if role == "frontdoor" else "Give a complete, accurate answer; markdown is fine."
    if role == "frontdoor" and terse > 1.0:
        style += " Be extra brief."
    return f"{style}\n\nConversation so far:\n" + "\n".join(lines) + f"\n\nuser: {prompt}\nassistant:"


async def _run_role(request: Request, prompt: str, role: str) -> str:
    runner = getattr(request.app.state, "ufh_voice_runner", None)
    if runner is not None:
        out = runner(prompt, role)
        if asyncio.iscoroutine(out):
            out = await out
        return str(out)
    # For background research/specialist/architect jobs, prefer the full tool-enabled
    # orchestrator pipeline (web_search/SearXNG/Crawl4AI/REPL, NEVER force_mode='direct').
    if role in ESCALATION_ROLES and getattr(request.app.state, "llm_primitives", None) is None:
        state = get_state()
        if getattr(state, "llm_primitives", None) is not None:
            try:
                from src.api.models import ChatRequest
                from src.api.routes.chat import _handle_chat

                chat_req = ChatRequest(
                    prompt=prompt,
                    real_mode=True,
                    mock_mode=False,
                    role=None if role == "research" else role,
                )
                resp = await _handle_chat(chat_req, state)
                ans = str(getattr(resp, "answer", "") or "").strip()
                if ans:
                    return ans
            except Exception as exc:
                logger.warning("tool-enabled background _handle_chat fallback (%s): %s", role, exc)
    prims = getattr(request.app.state, "llm_primitives", None) or get_state().llm_primitives
    if prims is None:
        raise HTTPException(status_code=503, detail="orchestrator backend not initialized")
    effective_role = "frontdoor" if role == "research" else role
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def work() -> None:
        try:
            r = prims.llm_call(prompt, role=effective_role)
            loop.call_soon_threadsafe(fut.set_result, str(getattr(r, "text", r)))
        except Exception as exc:
            loop.call_soon_threadsafe(fut.set_exception, exc)

    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
    return await fut


def _sentences(text: str) -> list[str]:
    parts = re.findall(r"[^.!?\n]+[.!?]*\s*", text)
    return [p for p in parts if p.strip()] or ([text] if text.strip() else [])


def _extractive_summary(text: str, language: str) -> str:
    plain = re.sub(r"```.*?```", " ", text, flags=re.S)
    plain = re.sub(r"[`*#>_|]", "", plain)
    plain = re.sub(r"\s+", " ", plain).strip()
    out = " ".join(s.strip() for s in _sentences(plain)[:2])[:300]
    if not out:
        out = "Ho finito, la risposta è pronta." if language == "it" else "It's done, the answer is ready."
    return normalize_for_tts(out, language)


def _publish(sess: _Session, event: str, payload: dict[str, Any]) -> None:
    for q in list(sess.subscribers):
        q.put_nowait((event, payload))


async def _background(request: Request, sess: _Session, job: _Job, prompt: str, language: str) -> None:
    ev = "background_failed"
    payload: dict[str, Any] = {"type": ev, "job_id": job.job_id, "role": job.role, "session_id": sess.session_id}
    try:
        answer = await _run_role(request, prompt, job.role)
        try:
            sp_prompt = (f"{_STYLE[language]} Summarize in at most two spoken sentences:\n\n{answer[:4000]}")
            summary = (await _run_role(request, sp_prompt, "frontdoor")).strip()
            summary = normalize_for_tts(summary, language) if summary else ""
        except Exception:
            summary = ""
        job.full_answer = answer
        job.spoken_summary = summary or _extractive_summary(answer, language)
        job.status, ev = "ready", "background_ready"
        sess.history.append({"turn_id": f"bg-{job.job_id}", "role": "assistant",
                             "text": job.spoken_summary, "metadata": {"job_id": job.job_id}})
        payload = {"type": ev, "job_id": job.job_id, "role": job.role, "session_id": sess.session_id,
                   "spoken_summary": job.spoken_summary, "full_answer": answer}
    except asyncio.CancelledError:
        job.status, ev = "cancelled", "background_cancelled"
        payload = {"type": ev, "job_id": job.job_id, "role": job.role, "session_id": sess.session_id}
    except Exception as exc:
        logger.warning("voice background job %s failed: %s", job.job_id, exc)
        job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        payload["error"] = job.error
    finally:
        job.completed_at = time.time()
    if sess.subscribers:
        job.delivered = True
    _publish(sess, ev, payload)


@router.post("/v1/ufh/voice/converse")
async def voice_converse(body: VoiceConverseRequest, request: Request) -> StreamingResponse:
    sess = _get_session(body.session_id)
    role, reason = route_turn(body.prompt, body.session_id, body.language, body.routing_effort)

    async def gen():
        t0 = time.perf_counter()
        sess.turn_no += 1
        sess.history.append({"turn_id": f"u{sess.turn_no}", "role": "user", "text": body.prompt})
        if role in ESCALATION_ROLES:
            running = sum(1 for j in sess.jobs.values() if j.status == "running")
            if running >= MAX_JOBS_PER_SESSION:
                yield _sse("error", {"type": "error", "message": "too many background jobs"})
                yield "event: done\ndata: [DONE]\n\n"
                return
            pre = _PREAMBLES[body.language][role]
            yield _sse("preamble", {"type": "preamble", "content": pre, "role": "frontdoor", "target_role": role})
            sess.history.append({"turn_id": f"a{sess.turn_no}", "role": "assistant", "text": pre})
            job = _Job(uuid.uuid4().hex[:12], sess.session_id, role, body.prompt)
            prompt = _build_prompt(sess, body.prompt, body.language, body.x_terseness_scale, role)
            job.task = asyncio.get_running_loop().create_task(_background(request, sess, job, prompt, body.language))
            sess.jobs[job.job_id] = job
            _JOB_INDEX[job.job_id] = sess.session_id
            while len(sess.jobs) > MAX_JOBS_PER_SESSION:
                for jid, j in sess.jobs.items():
                    if j.status != "running":
                        del sess.jobs[jid]
                        _JOB_INDEX.pop(jid, None)
                        break
                else:
                    break
            yield _sse("escalation_started", {"type": "escalation_started", "job_id": job.job_id,
                                              "role": role, "session_id": sess.session_id})
            yield "event: done\ndata: [DONE]\n\n"
            return
        yield _sse("turn_start", {"type": "turn_start", "turn": 1, "role": "frontdoor", "session_id": sess.session_id})
        try:
            prompt = _build_prompt(sess, body.prompt, body.language, body.x_terseness_scale, "frontdoor")
            answer = (await _run_role(request, prompt, "frontdoor")).strip()
        except Exception as exc:
            msg = exc.detail if isinstance(exc, HTTPException) else f"{type(exc).__name__}: {exc}"
            yield _sse("error", {"type": "error", "message": str(msg)})
            yield "event: done\ndata: [DONE]\n\n"
            return
        n = 0
        for chunk in _sentences(normalize_for_tts(answer, body.language)):
            n += len(chunk.split())
            yield _sse("token", {"type": "token", "content": chunk})
        sess.history.append({"turn_id": f"a{sess.turn_no}", "role": "assistant", "text": answer})
        yield _sse("turn_end", {"type": "turn_end", "tokens": n,
                                "elapsed_ms": int((time.perf_counter() - t0) * 1000), "role": "frontdoor"})
        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Route-Reason": reason})


@router.get("/v1/ufh/voice/events/{session_id}")
async def voice_events(session_id: str, request: Request) -> StreamingResponse:
    sess = _get_session(session_id)
    q: asyncio.Queue = asyncio.Queue()
    replay = [j for j in sess.jobs.values() if j.status == "ready" and not j.delivered][:MAX_REPLAY]
    for j in replay:
        j.delivered = True
    sess.subscribers.append(q)

    async def gen():
        try:
            for j in replay:
                yield _sse("background_ready", {"type": "background_ready", "job_id": j.job_id, "role": j.role,
                                                "session_id": session_id, "spoken_summary": j.spoken_summary,
                                                "full_answer": j.full_answer})
            while True:
                try:
                    ev, payload = await asyncio.wait_for(q.get(), timeout=KEEPALIVE_S)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        return
                    yield ": keepalive\n\n"
                    continue
                yield _sse(ev, payload)
        finally:
            if q in sess.subscribers:
                sess.subscribers.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/v1/ufh/voice/jobs")
def voice_jobs(session_id: str) -> dict[str, Any]:
    sess = _SESSIONS.get(session_id)
    jobs = [j.view() for j in sess.jobs.values()] if sess else []
    if sess:
        for j in sess.jobs.values():
            if j.status == "ready":
                j.delivered = True
    return {"session_id": session_id, "jobs": jobs}


@router.post("/v1/ufh/voice/jobs/{job_id}/cancel")
async def voice_job_cancel(job_id: str) -> dict[str, Any]:
    sid = _JOB_INDEX.get(job_id)
    job = _SESSIONS[sid].jobs.get(job_id) if sid in _SESSIONS else None
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status == "running" and job.task is not None:
        job.task.cancel()
        try:
            await job.task
        except (asyncio.CancelledError, Exception):
            pass
        job.status = "cancelled"
    return {"job_id": job_id, "status": job.status}
