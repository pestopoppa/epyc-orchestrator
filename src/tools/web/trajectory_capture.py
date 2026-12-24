"""Opt-in SearXNG JSONL capture and offline lexical leakage checks."""

from __future__ import annotations

import html
import json
import logging
import os
import re
import unicodedata
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote

CAPTURE_PATH_ENV = "ORCHESTRATOR_WEB_SEARCH_CAPTURE_PATH"
logger = logging.getLogger(__name__)


def searxng_result(item: Mapping[str, Any]) -> dict[str, Any]:
    """Project a SearXNG hit onto the trajectory result fields."""
    return {
        "title": item.get("title", ""),
        "url": item.get("url", ""),
        "snippet": item.get("content", ""),
        "score": item.get("score", 0),
        "engines": item.get("engines", []),
    }


def capture_search(path: str, query: str, results: list[dict[str, Any]]) -> None:
    """Append one attempt, allowing search to continue if the write fails."""
    try:
        import fcntl

        line = json.dumps(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "task_id": None,
                "query": query,
                "results": results,
                "result_count": len(results),
            },
            allow_nan=False,
        )
        with open(
            path, "a", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)
        ) as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.write(line + "\n")
    except (ImportError, OSError, ValueError, TypeError) as exc:
        logger.warning("SearXNG trajectory capture failed: %s", exc)


def fingerprint(text: str) -> tuple[str, ...]:
    """Return normalized word tokens for an answer, context, or captured field."""
    plain = re.sub(r"</?[a-zA-Z][^>]*>", " ", html.unescape(text))
    normalized = unicodedata.normalize("NFKC", plain).casefold()
    return tuple(re.findall(r"[^\W_]+", normalized))


def _ngrams(tokens: tuple[str, ...], width: int) -> set[tuple[str, ...]]:
    return {tokens[start : start + width] for start in range(len(tokens) - width + 1)}


def audit_leakage(
    record: Mapping[str, Any],
    references: Mapping[str, tuple[str, ...]],
    *,
    ngram_size: int = 3,
) -> list[dict[str, Any]]:
    """Compare one decoded JSONL row with named answer/context fingerprints.

    An exact match is a contiguous occurrence of the whole reference. Overlap is the
    fraction of unique reference n-grams found in a field. Short references use
    their full token length. Only fields with positive overlap are returned.
    """
    if ngram_size < 1:
        raise ValueError("ngram_size must be positive")

    fields = [(None, "query", record.get("query"))]
    for index, result in enumerate(record.get("results", [])):
        fields.extend((index, field, result.get(field)) for field in ("url", "title", "snippet"))

    findings = []
    for index, field, value in fields:
        if not isinstance(value, str):
            continue
        tokens = fingerprint(unquote(value) if field == "url" else value)
        phrase = f" {' '.join(tokens)} "
        for label, reference in references.items():
            if not reference:
                continue
            width = min(ngram_size, len(reference))
            reference_ngrams = _ngrams(reference, width)
            shared = reference_ngrams & _ngrams(tokens, width)
            if shared:
                findings.append(
                    {
                        "reference": label,
                        "field": field,
                        "result_index": index,
                        "exact_match": f" {' '.join(reference)} " in phrase,
                        "overlap": len(shared) / len(reference_ngrams),
                    }
                )
    return findings
