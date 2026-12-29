"""Conservative structural verification for speculative direct answers."""

import inspect
import json
import logging
import math
import os
import re
from contextlib import nullcontext
from operator import eq, ge, le

import httpx

from src.api.routes.worker_fast_routing import (
    is_fast_worker_feature_ready,
    mark_worker_fast_unhealthy,
)
from src.features import features
from src.routing.uncertainty_gate import summarize_completion_probabilities
from src.solo_isolation import get_strict_solo_role

log = logging.getLogger(__name__)
_EXCLUDED = re.compile(
    r"\b(?:debug\w*|stack traces?|tracebacks?|bugs?|fix\w*|diffs?|patch(?:es)?|"
    r"source code|code snippets?|implement\w*|programming|(?:python|javascript|bash)\s+(?:code|script)|"
    r"(?:write|generate|provide|return|create)\s+(?:\w+\s+){0,3}(?:code|program|script|function|algorithm)|"
    r"algorithms?|standard (?:input|output)|stdin|stdout|time limit|memory limit|"
    r"(?:input|output) (?:limits?|constraints?|format)|identify|name the|list the|summariz\w*|"
    r"prove|proofs?|derive|derivations?|theorems?|equations?|calculate|solve|"
    r"(?:what|who|where|when|why|which|how)\s+(?:is|are|was|were|did|does|do|many|much|"
    r"can|could|has|have|had|will|would|should)\b|"
    r"(?:look|search) up|lookups?|research|fact(?:s|ual)?|(?:capital|population) of|"
    r"JSON arrays?|images?|photos?|screenshots?|pictures?|diagrams?|vision)\b|"
    r"\bA\)\s*.+?\bB\)|\\\[|\$[^$\n]+\$|\w\s*=\s*[\w(]",
    re.I | re.S,
)
_QUOTED = r""""([^"\n]+)"|'([^'\n]+)'|`([^`\n]+)`|“([^”\n]+)”|‘([^’\n]+)’"""
_COUNT = re.compile(
    r"\b(?:(at least|at most|no more than|exactly)|write|return|output|give|use|provide|produce|in|with)"
    r"\s+([0-9]{1,5})\s+(words?|sentences?|paragraphs?|bullet(?: points?)?)(?![\w-])",
    re.I,
)
_COMPARE = {"at least": ge, "at most": le, "no more than": le}
_JSON = re.compile(
    r"\b(?:return|respond(?: in| with)?|output|produce|provide|use|give|write|create|as|be)"
    r"\s+(?:only\s+)?(?:an?\s+)?(?:valid\s+)?JSON\b(?!\s+array\b)",
    re.I,
)
_KEY = r"""(?:"[^"\n]+"|'[^'\n]+'|`[^`\n]+`|[A-Za-z_][\w-]*)"""
_KEYS = re.compile(
    rf"\b(?:required keys?(?:\s+(?:are|is))?|(?:with(?: the)?|include(?: the)?)\s+keys?)"
    rf"\s*:?\s+({_KEY}(?:\s*(?:,\s*(?:and\s+)?|\band\s+){_KEY})*)",
    re.I,
)
_TERM = re.compile(
    r"\b(?:(must include|include|end with|append|must contain|contain)|"
    r"(without using|do not use|must not use|never use))\s+"
    r"(?:(?:the\s+)?(word|letter|phrase|postscript|tag)\s+)?"
    rf"(?:{_QUOTED}|(<[A-Za-z_][\w.-]*>|[\w-]+))",
    re.I,
)
_TAG = re.compile(r"<([A-Za-z_][\w.-]*)>\s*(?:\.{3}|…)\s*</\1>")
_BULLET = re.compile(r"^\s*[-*+•]\s+\S")
_WORD = re.compile(r"\b\w+(?:['’-]\w+)*\b")
_TRUNCATED = {"length", "context_limit", "context_overflow"}
_UNSUPPORTED_FIELDS = (
    "force_role image_path image_base64 files context output_schema "
    "stop_sequences server_urls thinking_budget"
).split()
_TRANSPORT_ERRORS = {"timeout", "read_timeout", "http_error", "request_error", "server_error"}


def _is_eligible_for_tier0(prompt: str, context: str) -> bool:
    return "?" not in prompt and not _EXCLUDED.search(f"{prompt}\n{context}")


def parse_verifiable_constraints(prompt: str, context: str = "") -> list[dict]:
    """Recognize explicitly requested constraints in the task text."""
    if len(prompt) + len(context) > 12000 or "```" in prompt or "```" in context:
        return []
    if not _is_eligible_for_tier0(prompt, context):
        return []

    constraints = []
    instructions = re.sub(_QUOTED, '""', prompt)
    if _JSON.search(instructions):
        constraints.append({"type": "json_object"})
        if keys := _KEYS.search(prompt):
            required = re.findall(rf"(?<!\w)(?!and\b){_KEY}", keys[1], re.I)
            constraints.append({"type": "json_keys", "keys": [k.strip("\"'`") for k in required]})
    for match in _COUNT.finditer(instructions):
        mode, value, unit = match.groups()
        kind = unit.lower().split()[0].rstrip("s") + "_count"
        constraints.append(dict(type=kind, count=int(value), mode=(mode or "").lower()))
    for case in re.findall(
        r"\b(?:all[- ]|in |only |use )((?:upper|lower)case)\b", instructions, re.I
    ):
        constraints.append({"type": f"all_{case.lower()}"})
    for match in _TERM.finditer(prompt):
        include, exclude, unit, *terms = match.groups()
        if terms[-1] and not unit:
            continue
        value = next(term for term in terms if term is not None)
        unit = (unit or "").lower()
        kind = "must_exclude" if exclude else "must_include"
        suffix = (include or "").lower() in {"end with", "append"} or unit == "postscript"
        constraints.append(dict(type=kind, value=value, whole=unit == "word", suffix=suffix))
    tags = _TAG.findall(prompt) if constraints else []
    return constraints + [{"type": "xml_tag", "tag": tag} for tag in tags]


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def verify_tier0_output(
    output: str,
    constraints: list[dict],
    *,
    confidence: float | None = None,
    min_confidence: float = 0.88,
    completion_reason: str | None = None,
) -> tuple[bool, str]:
    text = output.strip()
    if not text or text.startswith("[ERROR") or len(text) > 12000:
        return False, "invalid_output"
    if completion_reason in _TRUNCATED:
        return False, "truncated"
    if confidence is not None and (
        not math.isfinite(confidence) or not min_confidence <= confidence <= 1
    ):
        return False, "low_confidence"
    if not any(c["type"] != "xml_tag" for c in constraints):
        return False, "no_structural_constraints"

    body = text
    tags = {c["tag"] for c in constraints if c["type"] == "xml_tag"}
    if tags:
        tag = re.escape(next(iter(tags)))
        match = re.fullmatch(rf"<{tag}>(.*?)</{tag}>", text, re.S)
        if (
            len(tags) != 1
            or not match
            or not match[1].strip()
            or re.search(rf"</?{tag}>", match[1])
        ):
            return False, "xml_tag"
        body = match[1].strip()
    obj = None
    for constraint in constraints:
        kind = constraint["type"]
        if kind in {"json_object", "json_keys"}:
            if obj is None:
                try:
                    obj = json.loads(body, parse_constant=_invalid_constant)
                except (ValueError, RecursionError):
                    return False, kind
            passed = isinstance(obj, dict) and all(key in obj for key in constraint.get("keys", ()))
        elif kind.endswith("_count"):
            if kind == "word_count":
                actual = len(_WORD.findall(body))
            elif kind == "sentence_count":
                if not re.fullmatch(r"(?:[^\s.!?][^.!?]*+[.!?]++(?:\s++|$))+", body):
                    return False, kind
                actual = len(re.findall(r"[.!?]+", body))
            elif kind == "paragraph_count":
                actual = len(re.split(r"\n[^\S\n]*\n+", body))
            elif kind == "bullet_count":
                actual = sum(bool(_BULLET.match(line)) for line in body.splitlines())
            else:
                return False, kind
            compare = _COMPARE.get(constraint["mode"], eq)
            passed = compare(actual, constraint["count"])
        elif kind in {"all_uppercase", "all_lowercase"}:
            passed = body.isupper() if kind == "all_uppercase" else body.islower()
        elif kind in {"must_include", "must_exclude"}:
            pattern = re.escape(constraint["value"])
            if constraint["whole"]:
                pattern = rf"(?<!\w){pattern}(?!\w)"
            if kind == "must_include" and constraint["suffix"]:
                pattern += r"\Z"
            found = bool(re.search(pattern, body if kind == "must_include" else text, re.I))
            passed = found if kind == "must_include" else not found
        else:
            passed = kind == "xml_tag"
        if not passed:
            return False, kind
    return True, "all_constraints_verified"


def try_worker_fast_tier0(
    request, primitives, routing_strategy, *, max_tokens: int = 1024
) -> dict | None:
    try:
        if (
            os.getenv("ORCHESTRATOR_WORKER_FAST_TIER0_VERIFY") == "0"
            or get_strict_solo_role() is not None
            or any(getattr(request, name, None) for name in _UNSUPPORTED_FIELDS)
            or not features().worker_fast_tier0_verify
        ):
            return None
        constraints = parse_verifiable_constraints(request.prompt, request.context or "")
        if not constraints or not is_fast_worker_feature_ready("worker_fast_routing"):
            return None

        call = primitives.llm_call
        parameters = inspect.signature(call).parameters
        kwargs = {"role": "worker_fast", "n_tokens": min(max_tokens, 1024)}
        if "n_probs" in parameters or any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
            kwargs["n_probs"] = 2
        # Keep draft chunks out of the client response until acceptance.
        sink = getattr(primitives, "chunk_sink", None)
        with sink(None) if callable(sink) else nullcontext():
            try:
                output = call(request.prompt, **kwargs)
            except (ConnectionError, TimeoutError, httpx.HTTPError):
                mark_worker_fast_unhealthy()
                raise
        read_meta = getattr(primitives, "get_last_inference_meta", None)
        meta = read_meta() if read_meta else None
        meta = meta if isinstance(meta, dict) else {}
        reason = meta.get("completion_reason")
        error_response = isinstance(output, str) and output.lstrip().startswith("[ERROR")
        if reason in _TRANSPORT_ERRORS or error_response:
            mark_worker_fast_unhealthy()
            log.debug("worker_fast Tier-0 transport or error response: %s", reason)
            return None
        if meta.get("role", "worker_fast") != "worker_fast" or meta.get("usage_censored"):
            log.debug("worker_fast Tier-0 rejected redirected or incomplete inference")
            return None
        confidence = meta.get("confidence")
        if confidence is None and (rows := meta.get("completion_probabilities")):
            mean = summarize_completion_probabilities(rows, tail_window=len(rows)).mean_logprob
            confidence = math.exp(mean) if mean is not None else None
        json_only = all(c["type"] in {"json_object", "json_keys", "xml_tag"} for c in constraints)
        passed, reason = verify_tier0_output(
            output,
            constraints,
            confidence=confidence,
            min_confidence=0.88 if json_only else 0.60,
            completion_reason=reason,
        )
        if passed:
            return {
                "answer": output,
                "role": "worker_fast",
                "routing_strategy": f"{routing_strategy}:worker_fast_tier0_verified",
                "constraints_verified": len(constraints),
                "confidence": confidence,
            }
        log.debug("worker_fast Tier-0 rejected output: %s", reason)
    except Exception:
        log.debug("worker_fast Tier-0 failed open", exc_info=True)
    return None


def _dm_fast_worker_min_confidence() -> float:
    try:
        value = float(os.environ.get("ORCHESTRATOR_DM_FAST_WORKER_MIN_CONFIDENCE", "0.60"))
    except ValueError:
        return 0.60
    return value if math.isfinite(value) else 0.60


def dm_fast_worker_confidence(meta: dict) -> float | None:
    """Token confidence from meta['confidence'] or exp(mean_logprob) of completion_probabilities."""
    confidence = meta.get("confidence")
    if confidence is None and (rows := meta.get("completion_probabilities")):
        mean = summarize_completion_probabilities(rows, tail_window=len(rows)).mean_logprob
        confidence = math.exp(mean) if mean is not None else None
    try:
        return float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        return None


def verify_dm_fast_worker_draft(
    prompt: str,
    context: str,
    draft: str,
    meta: dict | None,
    *,
    min_confidence: float | None = None,
) -> tuple[bool, str]:
    """Post-generation check of a DM-gated worker_fast draft. Returns (accepted, reason)."""
    meta = meta if isinstance(meta, dict) else {}
    if min_confidence is None:
        min_confidence = _dm_fast_worker_min_confidence()
    if not isinstance(draft, str) or not draft.strip():
        return False, "empty_draft"
    if draft.lstrip().startswith("[ERROR"):
        return False, "error_response"
    reason = meta.get("completion_reason")
    if reason in _TRANSPORT_ERRORS:
        return False, f"transport_error:{reason}"
    if reason in _TRUNCATED:
        return False, f"truncated:{reason}"
    if meta.get("role", "worker_fast") != "worker_fast":
        return False, "redirected_role"
    if meta.get("usage_censored"):
        return False, "usage_censored"
    confidence = dm_fast_worker_confidence(meta)
    if confidence is not None and math.isfinite(confidence) and confidence < min_confidence:
        return False, f"low_confidence:{confidence:.3f}"
    task = f"{prompt}\n{context or ''}"
    if "<answer>" in task and "</answer>" in task and not ("<answer>" in draft and "</answer>" in draft):
        return False, "missing_answer_tags"
    if "####" in task and "####" not in draft:
        return False, "missing_hash_marker"
    constraints = parse_verifiable_constraints(prompt, context or "")
    if constraints:
        ok, why = verify_tier0_output(
            draft,
            constraints,
            confidence=confidence,
            min_confidence=min_confidence,
            completion_reason=reason,
        )
        if not ok:
            return False, f"tier0:{why}"
    return True, "ok"
