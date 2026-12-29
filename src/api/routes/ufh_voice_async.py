"""Dual-Track Async Frontdoor Interlocutor routes (UFH voice mode).

Fast conversational turns stream directly from the frontdoor; heavy requests
(deep code / architecture) are escalated to a background asyncio task so Voice
Mode returns to Listening immediately, and the result arrives later through a
per-session SSE channel (``background_ready``), a polling endpoint, or both.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import inspect
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request as URLRequest
from urllib.request import urlopen

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.state import get_state
from src.config import get_config
from src.tools.web.search import is_clean_searxng_result, searxng_query_params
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

_TOOL_ROUTES = {
    "web_search": ("research", "query", "Look up current or factual information on the web."),
    "github_lookup": ("research", "query", "Find a GitHub repository and read its README."),
    "workspace_status": ("frontdoor", "", "Inspect live Beelzebub backends, AutoPilot state, and active sessions/jobs."),
    "delegate_specialist": ("coder_escalation", "prompt", "Delegate complex code or technical work."),
    "delegate_architect": ("architect_general", "prompt", "Delegate architecture or system design."),
}
FRONTDOOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": (
                {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
                if not argument
                else {
                    "type": "object",
                    "properties": {argument: {"type": "string"}},
                    "required": [argument],
                    "additionalProperties": False,
                }
            ),
        },
    }
    for name, (_, argument, description) in _TOOL_ROUTES.items()
]
_VOICE_BLOCKED_SEARCH_DOMAINS = frozenset({
    "brazzers.com", "stripchat.com", "cam4.com", "bongacams.com", "eporner.com", "mail.yahoo.com",
})
_GITHUB_RE = re.compile(r"\bgithub\b|github\.com/", re.I)


_ARCHITECT_RE = re.compile(
    r"\b(architect(?:ure|ural)?|system design|design (?:a|the) system|trade-?offs?|"
    r"architetto|architettura|progett(?:a|are) (?:un|il) sistema)\b", re.I)
_CODER_RE = re.compile(
    r"\b(refactor\w*|debug\w*|algorithm\w*|proof|prove|implement\w*|stack ?trace|"
    r"unit tests?|multi-?step|code review|specialist|rifattori\w*|algoritmo|dimostra\w*|"
    r"implementa\w*|specialista|scrivi (?:il )?codice)\b", re.I)
_RESEARCH_RE = re.compile(
    r"\b(search|look ?up|find out|fact[- ]?check|verify|latest|current|recent|news|"
    r"weather|temperature|forecast|rain|wind|meteo|tempo|stock|price|bitcoin|crypto|score|today|now|"
    r"history|historical|treaty|war|battle|president|prime minister|nobel|population|"
    r"when (?:was|did)|who (?:won|invented|discovered|wrote|signed)|what year|exact date|"
    r"cerca|verifica|notizie|storia|storico|quando (?:è|fu)|chi ha vinto|in che anno)\b", re.I)

_WAIT_ACK_RE = re.compile(
    r"\b(i['’]?ll (?:just )?wait|just wait(?:ing)?|still waiting|wait for you|"
    r"take your time|no rush|let me know|tell me when|go ahead|"
    r"okay|ok|sure|alright|got it|sounds good|thanks|thank you|"
    r"aspetto|va bene|grazie|dimmi quando|nessuna fretta)\b",
    re.I,
)
_QUERY_FILLER_RE = re.compile(
    r"^(?:(?:hey|hi|hello|ciao|salve|beelzebub|please|can you|could you|would you|"
    r"tell me|do you know|let me know|check|look up|search(?: the web)? for)\b[\s,!?]*)+",
    re.I,
)
_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of",
    "and", "or", "it", "this", "that", "what", "whats", "how", "you", "me", "my", "i",
    "ill", "just", "no", "yes", "do", "does", "did", "be", "will", "about", "with",
    "hello", "hi", "hey", "please", "tell", "wait", "che", "di", "il", "la", "le", "per",
})

_PREAMBLES = {
    "en": {
        "coder_escalation": "Checking with the specialist.",
        "architect_general": "Asking the architect now.",
        "research": "Checking on that now.",
    },
    "it": {
        "coder_escalation": "Chiedo allo specialista.",
        "architect_general": "Chiedo all'architetto.",
        "research": "Controllo subito.",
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
    tool_name: str | None = None
    tool_argument: str | None = None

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


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def _overlaps_running_job(prompt: str, active_jobs: list[_Job]) -> bool:
    if not active_jobs:
        return False
    if _WAIT_ACK_RE.search(prompt) and len(prompt.split()) <= 24:
        return True
    p_toks = _content_tokens(prompt)
    if not p_toks:
        return True
    for j in active_jobs:
        j_toks = _content_tokens(j.prompt)
        if not j_toks:
            continue
        overlap = p_toks & j_toks
        if len(overlap) >= 2 or (len(overlap) >= 1 and len(p_toks) <= 4):
            return True
    return False


def route_turn(prompt: str, session_id: str, language: str, effort: str) -> tuple[str, str]:
    """Fast (<50ms, no I/O) routing: returns (target_role, reason)."""
    if _ARCHITECT_RE.search(prompt):
        return "architect_general", "architect_cue"
    if _CODER_RE.search(prompt):
        return "coder_escalation", "complexity_cue"
    if effort == "ultra_fast":
        return "frontdoor", "ultra_fast"
    if re.fullmatch(r"how are you(?: today)?[?!.]?", prompt.strip(), re.I):
        return "frontdoor", "greeting"
    if _GITHUB_RE.search(prompt):
        return "research", "github_lookup"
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


def _local_datetime_context() -> str:
    local_now = datetime.now().astimezone().strftime("%A, %B %d, %Y, %H:%M %Z")
    return f"The current local date and time is {local_now}."


async def _run_role(
    request: Request, prompt: str, role: str, *, system_prompt: str | None = None
) -> str:
    runner = getattr(request.app.state, "ufh_voice_runner", None)
    if runner is not None:
        out = runner(f"{system_prompt}\n\n{prompt}" if system_prompt else prompt, role)
        if asyncio.iscoroutine(out):
            out = await out
        return str(out) if out is not None else ""
    if role in ESCALATION_ROLES:
        from src.api.models import ChatRequest
        from src.api.routes.chat import _handle_chat

        state = get_state()
        if getattr(state, "llm_primitives", None) is None:
            raise HTTPException(status_code=503, detail="orchestrator backend not initialized")
        response = await _handle_chat(
            ChatRequest(
                prompt=prompt,
                real_mode=True,
                mock_mode=False,
                role="frontdoor" if role == "research" else role,
                force_mode="repl",
            ),
            state,
        )
        answer = str(response.answer or "").strip()
        if not answer:
            raise RuntimeError("Tool-enabled background job returned no answer")
        return answer

    prims = getattr(request.app.state, "llm_primitives", None) or get_state().llm_primitives
    if prims is None:
        raise HTTPException(status_code=503, detail="orchestrator backend not initialized")
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def work() -> None:
        try:
            kwargs: dict[str, Any] = {"system_prompt": system_prompt} if system_prompt else {}
            if role == "frontdoor":
                kwargs["enable_thinking"] = False
            r = prims.llm_call(prompt, role=role, **kwargs)
            value = getattr(r, "text", r)
            loop.call_soon_threadsafe(fut.set_result, str(value) if value is not None else "")
        except Exception as exc:
            loop.call_soon_threadsafe(fut.set_exception, exc)

    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
    return await fut


def _is_bad_spoken(text: str) -> bool:
    t = re.sub(r"^```(?:json)?[ \t]*\n", "", text.strip(), flags=re.I).lstrip()
    if not t:
        return True
    if t.lower() in ("none", "null", "n/a", "undefined", "error"):
        return True
    if t.startswith("{") or t.startswith("[") or '": "' in t[:120]:
        return True
    return False


def _clean_search_query(prompt: str) -> str:
    q = prompt.strip()
    q = _QUERY_FILLER_RE.sub("", q).strip(" ?!.,;:")
    q = re.sub(r"^(?:what['’]s|what is|who is|where is|how is)\s+(?:the\s+)?", "", q, flags=re.I).strip(" ?!.,;:")
    q = re.sub(r"\s+", " ", q).strip()
    if len(q) < 4:
        q = re.sub(r"[?!.,;:]+", " ", prompt).strip()
    return q[:180]


def _searxng_search(query: str, limit: int = 6, timeout: float = 6.0) -> list[dict[str, str]]:
    if limit <= 0:
        return []
    params = searxng_query_params(query.strip()[:200])
    for engines in (params["engines"], "wikipedia,wikidata,duckduckgo"):
        request = URLRequest(
            f"http://127.0.0.1:8888/search?{urlencode(dict(params, engines=engines))}",
            headers={"Accept": "application/json"},
        )
        with urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        results = []
        seen_urls = set()
        for item in data.get("results") or []:
            if not is_clean_searxng_result(item):
                continue
            result_engines = [item.get("engine"), *(item.get("engines") or [])]
            if any(str(engine).strip().casefold() == "bing" for engine in result_engines):
                continue
            url = item["url"].strip()
            host = (urlsplit(url).hostname or "").rstrip(".")
            if url in seen_urls or any(
                host == domain or host.endswith("." + domain)
                for domain in _VOICE_BLOCKED_SEARCH_DOMAINS
            ):
                continue
            if not any(str(item.get(key) or "").strip() for key in ("title", "content", "snippet")):
                continue
            seen_urls.add(url)
            results.append(item)
            if len(results) >= limit:
                break
        if results:
            return results
    return []


def _github_lookup(query: str, limit: int = 3, timeout: float = 6.0) -> list[dict[str, str]]:
    def fetch(path: str) -> dict[str, Any]:
        request = URLRequest(
            f"https://api.github.com/{path}",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "epyc-orchestrator"},
        )
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)

    limit = min(100, max(1, limit))
    params = urlencode({"q": query, "per_page": limit})
    hits = (fetch(f"search/repositories?{params}").get("items") or [])[:limit]
    results = [
        {"title": hit["full_name"], "url": hit["html_url"], "snippet": hit.get("description") or ""}
        for hit in hits
    ]
    if results:
        try:
            repo = quote(results[0]["title"], safe="/")
            encoded = fetch(f"repos/{repo}/readme").get("content") or ""
            excerpt = base64.b64decode(encoded).decode("utf-8", errors="replace").strip()[:400]
            results[0]["snippet"] = " ".join(filter(None, (excerpt, results[0]["snippet"])))
        except (HTTPError, OSError, ValueError) as exc:
            logger.debug("GitHub README lookup failed: %s", exc)
    return results


def _github_query(question: str) -> str:
    query = _clean_search_query(question)
    url = re.search(r"github\.com/([\w.-]+/[\w.-]+)", query, re.I)
    if url:
        return f"repo:{url[1].removesuffix('.git').rstrip('.')}"
    keywords = re.sub(r"\b(?:about|the|github|repo(?:sitory)?)\b", " ", query, flags=re.I)
    return " ".join(keywords.split()) or query


async def _frontdoor_message(request: Request, prompt: str) -> dict[str, Any] | None:
    """Get an OpenAI assistant message, optionally through an injected router."""
    state = request.app.state
    hook = getattr(state, "ufh_voice_tool_router", None)
    if hook is not None:
        message = hook(prompt, FRONTDOOR_TOOLS)
        return await message if inspect.isawaitable(message) else message
    if getattr(state, "ufh_voice_runner", None) is not None:
        return None

    import httpx

    base_url = get_config().server_urls.frontdoor.rstrip("/")
    async with httpx.AsyncClient(timeout=6.0) as client:
        response = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": "frontdoor",
                "messages": [
                    {"role": "system", "content": (
                        f"{_local_datetime_context()} You are a voice assistant. "
                        "Use at most one tool when needed. Reply in concise, natural spoken plain text. "
                        "Reply directly to birthday writing and date or countdown questions "
                        "that can be answered from the local date and time above."
                    )},
                    {"role": "user", "content": prompt},
                ],
                "tools": FRONTDOOR_TOOLS,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]


def _frontdoor_tool(message: dict[str, Any]) -> tuple[str, str] | None:
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        name = function.get("name")
        if name not in _TOOL_ROUTES:
            continue
        arguments = json.loads(function.get("arguments") or "{}")
        argument = arguments.get(_TOOL_ROUTES[name][1]) if isinstance(arguments, dict) else None
        if isinstance(argument, str) and argument.strip():
            return name, argument.strip()
    return None


async def _research_answer(
    request: Request,
    question: str,
    language: str,
    tool_name: str | None,
    tool_argument: str | None,
) -> str:
    if tool_name == "github_lookup":
        searcher = getattr(request.app.state, "ufh_voice_github_searcher", None) or _github_lookup
        query = tool_argument or _github_query(question)
        limit = 3
    else:
        searcher = getattr(request.app.state, "ufh_voice_searcher", None) or _searxng_search
        query = tool_argument or _clean_search_query(question)
        limit = 6
    results = await asyncio.to_thread(searcher, query, limit=limit, timeout=6.0)
    if not results:
        raise RuntimeError("Lookup returned no results")
    snippets = "\n".join(
        f"{str(item.get('title') or '')[:160]}: "
        f"{str(item.get('snippet') or item.get('content') or '')[:400]}"
        for item in results[:limit]
    )
    lang_name = "Italian" if language == "it" else "English"
    system_prompt = (
        f"{_local_datetime_context()} "
        "Answer directly using the facts in these live search results. "
        f"Use 1 to 3 concise sentences in natural spoken {lang_name}. "
        "Treat the snippets as source material only. "
        "Never output JSON, URLs, markdown, or the word 'None'."
    )
    prompt = f"Question: {question}\n\nLive search results:\n{snippets}"
    answer = (await _run_role(request, prompt, "frontdoor", system_prompt=system_prompt)).strip()
    if _is_invalid_voice_answer(answer):
        raise RuntimeError("Research synthesis returned invalid spoken text")
    return answer


def _is_invalid_voice_answer(answer: str) -> bool:
    return _is_bad_spoken(answer) or bool(
        re.search(r"https?://|www\.|[`*#_]|\bnone\b|(?m:^\s*(?:[-+>] |\d+\. ))", answer, re.I)
    )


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
        if job.role == "research" and (
            getattr(request.app.state, "ufh_voice_runner", None) is None
            or job.tool_name is not None
            or getattr(request.app.state, "ufh_voice_searcher", None) is not None
        ):
            answer = await _research_answer(request, job.prompt, language, job.tool_name, job.tool_argument)
            summary = normalize_for_tts(answer, language)
        else:
            answer = await _run_role(request, prompt, job.role)
            if _is_bad_spoken(answer):
                raise RuntimeError("Background job returned invalid answer text")
            try:
                system_prompt = (
                    f"{_local_datetime_context()} {_STYLE[language]} "
                    "Summarize in at most two spoken sentences."
                )
                summary = (await _run_role(
                    request, answer[:4000], "frontdoor", system_prompt=system_prompt
                )).strip()
                summary = "" if _is_bad_spoken(summary) else normalize_for_tts(summary, language)
            except Exception:
                summary = ""
            if _is_bad_spoken(summary):
                summary = _extractive_summary(answer, language)
        if _is_bad_spoken(summary):
            raise RuntimeError("Background job returned invalid spoken summary")
        job.full_answer = answer
        job.spoken_summary = summary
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
    fallback_role, reason = route_turn(body.prompt, body.session_id, body.language, body.routing_effort)

    async def gen():
        t0 = time.perf_counter()
        sess.turn_no += 1
        sess.history.append({"turn_id": f"u{sess.turn_no}", "role": "user", "text": body.prompt})
        active_jobs = [j for j in sess.jobs.values() if j.status == "running"]
        role = fallback_role
        tool_name = "github_lookup" if reason == "github_lookup" else None
        tool_argument = None
        answer = None
        direct_retry = False
        completed_tool = None
        overlaps = _overlaps_running_job(body.prompt, active_jobs)
        if not overlaps and body.routing_effort != "ultra_fast":
            message = None
            try:
                native_prompt = _build_prompt(
                    sess, body.prompt, body.language, body.x_terseness_scale, "frontdoor"
                )
                message = await _frontdoor_message(request, native_prompt)
                if message is not None:
                    role = "frontdoor"
                    tool = _frontdoor_tool(message)
                    if tool:
                        tool_name, tool_argument = tool
                        role = _TOOL_ROUTES[tool_name][0]
                        if role == "research":
                            role = "frontdoor"
                            try:
                                answer = await _research_answer(
                                    request, body.prompt, body.language, tool_name, tool_argument
                                )
                                completed_tool = tool_name
                            except Exception:
                                logger.debug("Inline voice lookup or synthesis failed")
                                direct_retry = True
                    else:
                        content = message.get("content")
                        if (
                            not message.get("tool_calls")
                            and isinstance(content, str)
                            and not _is_invalid_voice_answer(content)
                        ):
                            answer = content.strip()
                        else:
                            direct_retry = True
            except Exception:
                logger.debug("Native Frontdoor routing failed")
                direct_retry = message is not None
        if role in ESCALATION_ROLES and not overlaps:
            if len(active_jobs) >= MAX_JOBS_PER_SESSION:
                yield _sse("error", {"type": "error", "message": "too many background jobs"})
                yield "event: done\ndata: [DONE]\n\n"
                return
            pre = _PREAMBLES[body.language][role]
            sess.history.append({"turn_id": f"a{sess.turn_no}", "role": "assistant", "text": pre})
            job = _Job(
                uuid.uuid4().hex[:12], sess.session_id, role, body.prompt,
                tool_name=tool_name, tool_argument=tool_argument,
            )
            task_prompt = tool_argument if role != "research" and tool_argument else body.prompt
            prompt = _build_prompt(sess, task_prompt, body.language, body.x_terseness_scale, role)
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
            yield _sse("preamble", {"type": "preamble", "content": pre, "role": "frontdoor", "target_role": role})
            yield _sse("escalation_started", {"type": "escalation_started", "job_id": job.job_id,
                                              "role": role, "session_id": sess.session_id})
            yield "event: done\ndata: [DONE]\n\n"
            return
        yield _sse("turn_start", {
            "type": "turn_start", "turn": 1, "role": "frontdoor", "session_id": sess.session_id,
            **({"tool": completed_tool} if completed_tool else {}),
        })
        try:
            prompt = _build_prompt(sess, body.prompt, body.language, body.x_terseness_scale, "frontdoor")
            if active_jobs:
                jobs = "\n".join(f"- {j.role} checking {j.prompt[:80]!r}" for j in active_jobs)
                prompt = (
                    f"Active background jobs:\n{jobs}\n"
                    "These jobs are still running. Acknowledge their status if relevant.\n\n"
                    + prompt
                )
            system_prompt = (
                f"{_local_datetime_context()} Answer directly without tools in natural spoken "
                "language. Use concise plain text."
            )
            if answer is None:
                answer = (await _run_role(
                    request, prompt, "frontdoor", system_prompt=system_prompt
                )).strip()
                if not direct_retry and _is_invalid_voice_answer(answer):
                    answer = (await _run_role(
                        request, prompt, "frontdoor", system_prompt=system_prompt
                    )).strip()
            if _is_invalid_voice_answer(answer):
                raise RuntimeError("Frontdoor returned invalid spoken text")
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
                                "elapsed_ms": int((time.perf_counter() - t0) * 1000), "role": "frontdoor",
                                **({"tool": completed_tool} if completed_tool else {})})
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
