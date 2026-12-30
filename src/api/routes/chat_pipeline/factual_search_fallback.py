"""Niche-factual fallback: web_search + one synthesis call on abstention / low confidence."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_CONF_THRESHOLD = 0.45
_ANSWER_TAGS_RE = re.compile(r"</?answer>", re.IGNORECASE)
_FORMAT_SENTENCE_RE = re.compile(
    r"[^.?!\n]*(?:<answer>|answer\s+tags?|final\s+answer|format\s+your\s+answer|"
    r"respond\s+(?:only\s+)?with|wrap\s+your\s+answer)[^.?!\n]*[.?!]?",
    re.IGNORECASE,
)


def conf_threshold() -> float:
    try:
        return float(os.environ.get("ORCHESTRATOR_FACTUAL_SEARCH_CONF_THRESHOLD", DEFAULT_CONF_THRESHOLD))
    except ValueError:
        return DEFAULT_CONF_THRESHOLD


def clean_search_query(prompt: str) -> str:
    """Strip answer-format boilerplate and tags, collapse whitespace."""
    q = _FORMAT_SENTENCE_RE.sub(" ", prompt or "")
    q = _ANSWER_TAGS_RE.sub(" ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q or re.sub(r"\s+", " ", _ANSWER_TAGS_RE.sub(" ", prompt or "")).strip()


def _confidence(primitives: Any) -> float | None:
    try:
        from src.api.routes.worker_fast_tier0 import dm_fast_worker_confidence

        read = getattr(primitives, "get_last_inference_meta", None)
        meta = read() if callable(read) else getattr(primitives, "_last_inference_meta", None)
        return dm_fast_worker_confidence(meta) if isinstance(meta, dict) else None
    except Exception:
        return None


def should_fire(request: Any, answer: str, primitives: Any, enabled: bool) -> bool:
    from src.classifiers.factual_risk import is_abstention_answer, is_closed_book_niche_factual

    if not enabled or not getattr(request, "real_mode", False):
        return False
    if not (answer or "").strip() or answer.lstrip().startswith("[ERROR"):
        return False
    if not is_closed_book_niche_factual(request.prompt or "", request.context or ""):
        return False
    if is_abstention_answer(answer):
        return True
    conf = _confidence(primitives)
    return conf is not None and conf < conf_threshold()


def _format_snippets(results: list[dict[str, Any]]) -> str:
    lines = []
    for i, r in enumerate(results[:5], 1):
        title = str(r.get("title") or "").strip()
        snip = str(r.get("snippet") or r.get("content") or r.get("body") or "").strip()
        if title or snip:
            lines.append(f"[{i}] {title}: {snip}")
    return "\n".join(lines)


def maybe_search_fallback(
    request: Any, answer: str, primitives: Any, role: Any, *, enabled: bool
) -> tuple[str, bool]:
    """Return ``(answer, fired)``. Any failure keeps the original answer."""
    try:
        if not should_fire(request, answer, primitives, enabled):
            return answer, False
        from src.tools.web.search import web_search

        query = clean_search_query(request.prompt)
        res = web_search(query, max_results=5)
        results = res.get("results") if isinstance(res, dict) else None
        snippets = _format_snippets(results or [])
        if not snippets:
            return answer, False
        tagged = bool(re.search(r"<answer>", request.prompt or "", re.IGNORECASE))
        fmt = (
            "Wrap it as <answer>...</answer>." if tagged else "Reply with the answer only, no preamble."
        )
        synth_prompt = (
            "Use the search results to answer the question. Give ONLY the shortest direct "
            f"factual answer. {fmt} If the results do not contain the answer, reply exactly: "
            "I don't know.\n\n"
            f"Question: {query}\n\nSearch results:\n{snippets}\n"
        )
        out = primitives.llm_call(synth_prompt, role=str(role), n_tokens=256, temperature=0.0)
        out = out.strip() if isinstance(out, str) else ""
        if not out or out.startswith("[ERROR"):
            return answer, False
        from src.classifiers.factual_risk import is_abstention_answer

        if is_abstention_answer(out):
            return answer, False
        if tagged and not re.search(r"<answer>", out, re.IGNORECASE):
            out = f"<answer>{out}</answer>"
        return out, True
    except Exception as exc:  # fail-safe: never break the direct lane
        log.debug("factual_search_fallback failed: %s", exc)
        return answer, False
