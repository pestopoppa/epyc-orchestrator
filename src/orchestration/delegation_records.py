"""RI-25a: Replayable delegation record capture for zero-inference fold replay.

Default OFF behind ``features().ri25_delegation_record_capture``
(``ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE`` /
``ORCHESTRATOR_FEATURE_RI25_DELEGATION_RECORD_CAPTURE``). When OFF, every public
entry point returns ``None`` immediately with zero filesystem, state, or
artifact side effects so ``delegate()`` remains byte-identical to legacy.

When ON, persists one structured JSONL record (schema
``epyc.ri25.delegation_record.v1``) per ``delegate()`` invocation — capturing
caller/target roles, ``delegate:<role>`` strategy, pre-truncation vs delivered
worker input around the 4,000-character hand-off cap, delegated answer,
outcome/error, and caller follow-up / re-ask linkage across turns within the
same REPL session — for offline consumption by
``scripts/analysis/ri25_delegation_replay.py``.

All persistence failures are logged at DEBUG and swallowed so telemetry can
never disrupt delegation or REPL execution.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DELEGATION_RECORD_SCHEMA = "epyc.ri25.delegation_record.v1"
HANDOFF_CONTEXT_CAP_CHARS = 4000
RECORDS_PATH_ENV = "ORCHESTRATOR_RI25_DELEGATION_RECORDS_PATH"
DEFAULT_RECORDS_REL_PATH = Path("logs") / "delegation_records" / "delegation_records.jsonl"

_WRITE_LOCK = threading.Lock()
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "your",
        "have",
        "been",
        "will",
        "are",
        "was",
        "were",
        "not",
        "but",
        "can",
        "all",
        "any",
        "our",
        "out",
        "you",
        "has",
        "had",
        "its",
        "use",
        "please",
        "task",
        "about",
        "also",
        "just",
        "only",
        "then",
        "than",
        "them",
        "they",
        "what",
        "when",
        "where",
        "which",
    }
)
_REASK_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reask", re.compile(r"\bre-?ask(?:ed|ing)?\b")),
    ("recheck", re.compile(r"\bre-?check(?:ed|ing)?\b")),
    ("double_check", re.compile(r"\bdouble[- ]check(?:ed|ing)?\b")),
    ("verify", re.compile(r"\bverif(?:y|ied|ying)\b")),
    ("confirm", re.compile(r"\bconfirm(?:ed|ing)?\b")),
    ("clarify", re.compile(r"\bclarif(?:y|ied|ying|ication)\b")),
    ("retry", re.compile(r"\bretr(?:y|ied|ying)\b")),
    ("try_again", re.compile(r"\btry again\b")),
    ("again", re.compile(r"\bagain\b")),
    ("wrong", re.compile(r"\bwrong\b")),
    ("incorrect", re.compile(r"\bincorrect\b")),
    ("fix", re.compile(r"\bfix(?:ed|ing)?\b")),
    ("correct_prior", re.compile(r"\bcorrect (?:the|your|that|this|previous|prior)\b")),
    ("are_you_sure", re.compile(r"\bare you sure\b")),
    ("follow_up", re.compile(r"\bfollow[- ]?up\b")),
    ("previous_answer", re.compile(r"\b(?:previous|prior|earlier) (?:answer|response|result|output)\b")),
    ("revise", re.compile(r"\brevis(?:e|ed|ing)\b")),
    ("redo", re.compile(r"\bre-?do(?:ne|ing)?\b")),
    ("elaborate", re.compile(r"\belaborat(?:e|ed|ing)\b")),
    ("incomplete", re.compile(r"\bincomplete\b")),
    ("missing", re.compile(r"\bmissing\b")),
)


@dataclass(frozen=True)
class _PriorCallSummary:
    """Compact summary of a prior delegation call in the same REPL session."""

    record_id: str
    target_role: str
    brief: str
    brief_tokens: frozenset[str]
    answer_text: str
    answer_tokens: frozenset[str]
    turn_index: int
    outcome: str
    schema_valid: bool | None
    parallel_group_id: str | None


class DelegationSessionTracker:
    """Thread-safe per-session linkage tracker for RI-25a delegation capture."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call_seq: int = 0
        self._prior_calls: list[_PriorCallSummary] = []

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    @property
    def has_prior_calls(self) -> bool:
        with self._lock:
            return bool(self._prior_calls)

    def _allocate_and_link_locked(
        self,
        *,
        target_role: str,
        brief: str,
        reason: str,
        turn_index: int,
        parallel_group_id: str | None,
    ) -> tuple[int, str | None, str | None, dict[str, Any] | None]:
        self._call_seq += 1
        call_seq = self._call_seq

        # Exclude concurrent siblings from the same parallel_group_id so parallel
        # work items never look like sequential follow-ups or re-asks of each other.
        eligible_priors = [
            prior
            for prior in self._prior_calls
            if parallel_group_id is None or prior.parallel_group_id != parallel_group_id
        ]
        if not eligible_priors:
            return call_seq, None, None, None

        parent_prior = eligible_priors[-1]
        parent_call_id = parent_prior.record_id

        same_role_prior: _PriorCallSummary | None = None
        for prior in reversed(eligible_priors):
            if prior.target_role == target_role:
                same_role_prior = prior
                break
        previous_call_id_for_role = same_role_prior.record_id if same_role_prior is not None else None

        brief_tokens = _tokenize(brief)
        cues = _find_reask_cues(brief, reason)

        if same_role_prior is not None:
            jaccard = _token_jaccard(brief_tokens, same_role_prior.brief_tokens)
            refs_answer = _references_prior_answer(
                brief, brief_tokens, same_role_prior.answer_text, same_role_prior.answer_tokens
            )
            prior_failed = same_role_prior.outcome != "ok" or same_role_prior.schema_valid is False
            signals: list[str] = []
            if prior_failed:
                signals.append("prior_call_failed")
            if refs_answer:
                signals.append("references_prior_answer")
            if cues:
                signals.append("reask_cue_in_brief_or_reason")
            if jaccard >= 0.25:
                signals.append("brief_topic_overlap")
            is_reask = bool(signals)
            kind = "reask_same_role" if is_reask else "repeat_same_role"
            followup_event: dict[str, Any] = {
                "kind": kind,
                "linked_record_id": same_role_prior.record_id,
                "linked_target_role": same_role_prior.target_role,
                "linked_turn_index": same_role_prior.turn_index,
                "turn_delta": int(turn_index) - same_role_prior.turn_index,
                "is_reask": is_reask,
                "reask_signals": signals,
                "reask_cues": cues,
                "brief_token_jaccard": round(jaccard, 6),
                "references_prior_answer": refs_answer,
                "prior_outcome": same_role_prior.outcome,
            }
            return call_seq, parent_call_id, previous_call_id_for_role, followup_event

        # Cross-role subsequent delegation in the same session: link to the most
        # relevant prior call (preferring one that matches as a cross-role re-ask,
        # otherwise the immediate parent call).
        best_prior = parent_prior
        best_jaccard = _token_jaccard(brief_tokens, parent_prior.brief_tokens)
        best_refs = _references_prior_answer(
            brief, brief_tokens, parent_prior.answer_text, parent_prior.answer_tokens
        )
        for prior in reversed(eligible_priors[:-1]):
            cand_j = _token_jaccard(brief_tokens, prior.brief_tokens)
            cand_refs = _references_prior_answer(
                brief, brief_tokens, prior.answer_text, prior.answer_tokens
            )
            if (cand_refs and not best_refs) or (cand_refs == best_refs and cand_j > best_jaccard):
                best_prior = prior
                best_jaccard = cand_j
                best_refs = cand_refs

        prior_failed = best_prior.outcome != "ok" or best_prior.schema_valid is False
        signals = []
        if prior_failed and (best_jaccard >= 0.25 or bool(cues)):
            signals.append("prior_call_failed")
        if best_refs and cues:
            signals.append("references_prior_answer")
        if cues and (prior_failed or best_refs or best_jaccard >= 0.25):
            signals.append("reask_cue_in_brief_or_reason")
        if best_jaccard >= 0.50:
            signals.append("high_cross_role_brief_overlap")
        is_reask = bool(signals)
        kind = "reask_cross_role" if is_reask else "chain_next_role"
        followup_event = {
            "kind": kind,
            "linked_record_id": best_prior.record_id,
            "linked_target_role": best_prior.target_role,
            "linked_turn_index": best_prior.turn_index,
            "turn_delta": int(turn_index) - best_prior.turn_index,
            "is_reask": is_reask,
            "reask_signals": signals,
            "reask_cues": cues,
            "brief_token_jaccard": round(best_jaccard, 6),
            "references_prior_answer": best_refs,
            "prior_outcome": best_prior.outcome,
        }
        return call_seq, parent_call_id, previous_call_id_for_role, followup_event

    def _commit_locked(self, summary: _PriorCallSummary) -> None:
        self._prior_calls.append(summary)

    def _latest_prior_locked(self) -> _PriorCallSummary | None:
        return self._prior_calls[-1] if self._prior_calls else None


def delegation_record_capture_enabled() -> bool:
    """Return True iff the ``ri25_delegation_record_capture`` feature flag is ON."""
    from src.features import features

    return bool(getattr(features(), "ri25_delegation_record_capture", False))


def delegation_records_path() -> Path:
    """Resolve the JSONL destination path for RI-25a delegation records."""
    override = os.environ.get(RECORDS_PATH_ENV, "").strip()
    if override:
        return Path(override)
    try:
        from src.config import get_config

        return Path(get_config().paths.project_root) / DEFAULT_RECORDS_REL_PATH
    except Exception:
        return Path(__file__).resolve().parents[2] / DEFAULT_RECORDS_REL_PATH


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _tokenize(text: str) -> frozenset[str]:
    if not text:
        return frozenset()
    return frozenset(
        tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2 and tok not in _STOP_WORDS
    )


def _token_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


def _find_reask_cues(brief: str, reason: str) -> list[str]:
    combined = f"{brief or ''} {reason or ''}".lower()
    if not combined.strip():
        return []
    return [name for name, pat in _REASK_CUE_PATTERNS if pat.search(combined)]


def _references_prior_answer(
    brief: str,
    brief_tokens: frozenset[str],
    prior_answer: str,
    prior_answer_tokens: frozenset[str],
) -> bool:
    ans_stripped = (prior_answer or "").strip()
    brief_lower = (brief or "").lower()
    if not ans_stripped or not brief_lower:
        return False
    ans_lower = ans_stripped.lower()
    if len(ans_lower) >= 8 and ans_lower in brief_lower:
        return True
    first_line = ans_lower.splitlines()[0].strip()
    if len(first_line) >= 16 and first_line[:64] in brief_lower:
        return True
    if brief_tokens and prior_answer_tokens:
        shared = len(brief_tokens & prior_answer_tokens)
        denom = min(len(brief_tokens), len(prior_answer_tokens))
        if shared >= 3 and denom > 0 and (shared / denom) >= 0.4:
            return True
    return False


def _inspect_model_id(llm_primitives: Any, target_role: str) -> str | None:
    """Best-effort read-only lookup of target_role's configured model identifier."""
    if llm_primitives is None:
        return None
    try:
        registry = getattr(llm_primitives, "registry", None)
        if registry is None:
            return None
        get_role_cfg = getattr(registry, "get_role_config", None)
        if callable(get_role_cfg):
            role_cfg = get_role_cfg(target_role)
            if role_cfg is not None:
                model_obj = getattr(role_cfg, "model", None)
                if isinstance(model_obj, str) and model_obj.strip():
                    return model_obj.strip()
                if model_obj is not None:
                    for attr in ("name", "model_name", "path"):
                        candidate = getattr(model_obj, attr, None)
                        if isinstance(candidate, str) and candidate.strip():
                            return candidate.strip()
        get_model_name = getattr(registry, "get_model_name", None)
        if callable(get_model_name):
            name = get_model_name(target_role)
            if isinstance(name, str) and name.strip():
                return name.strip()
    except Exception:
        return None
    return None


def _get_or_create_tracker(repl: Any) -> DelegationSessionTracker:
    tracker = getattr(repl, "_ri25_delegation_tracker", None)
    if isinstance(tracker, DelegationSessionTracker):
        return tracker
    state_lock = getattr(repl, "_state_lock", None)
    if state_lock is not None:
        with state_lock:
            tracker = getattr(repl, "_ri25_delegation_tracker", None)
            if not isinstance(tracker, DelegationSessionTracker):
                tracker = DelegationSessionTracker()
                setattr(repl, "_ri25_delegation_tracker", tracker)
            return tracker
    tracker = DelegationSessionTracker()
    setattr(repl, "_ri25_delegation_tracker", tracker)
    return tracker


def _append_record(record: dict[str, Any], path: Path | None = None) -> Path:
    dest = path or delegation_records_path()
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with _WRITE_LOCK:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
    return dest


def new_parallel_group_id() -> str:
    """Create a unique group identifier linking parallel delegate() work items."""
    return f"pgrp_{uuid.uuid4().hex[:12]}"


def record_delegation_call(
    *,
    repl: Any,
    target_role: str,
    target_role_raw: str | None = None,
    brief: str,
    reason: str = "",
    persona: str = "",
    raw_context: str = "",
    handoff_cap_chars: int = HANDOFF_CONTEXT_CAP_CHARS,
    input_full_text: str,
    input_delivered_text: str,
    answer_text: str,
    outcome: str,
    error: str | None = None,
    elapsed_sec: float = 0.0,
    parallel: bool = False,
    parallel_group_id: str | None = None,
    parallel_item_index: int | None = None,
    schema_validation: bool = False,
    schema_valid: bool | None = None,
    schema_attempts: int | None = None,
    schema_retry_count: int | None = None,
) -> dict[str, Any] | None:
    """Persist one replayable delegation record when RI-25a capture is enabled.

    Returns the written record dict, or ``None`` when the flag is OFF or on
    unexpected telemetry failure. Never raises into ``delegate()``.
    """
    if not delegation_record_capture_enabled():
        return None
    try:
        tracker = _get_or_create_tracker(repl)
        session_id = str(
            getattr(repl, "_session_id", "") or getattr(repl, "task_id", "") or "unknown"
        )
        task_id = str(getattr(repl, "task_id", "") or session_id)
        turn_index = int(getattr(repl, "_execution_count", 0) or 0)
        caller_role = str(getattr(repl, "role", "") or "unknown")
        model_id = _inspect_model_id(getattr(repl, "llm_primitives", None), target_role)

        ctx_str = raw_context if isinstance(raw_context, str) else ""
        cap = max(1, int(handoff_cap_chars))
        context_full_chars = len(ctx_str)
        delivered_context = ctx_str[:cap]
        context_delivered_chars = len(delivered_context)
        handoff_truncated = context_full_chars > cap
        handoff_cap_utilization = round(context_delivered_chars / cap, 6)
        context_retained_fraction = (
            round(context_delivered_chars / context_full_chars, 6)
            if context_full_chars > 0
            else None
        )

        brief_str = brief if isinstance(brief, str) else str(brief)
        full_in_str = input_full_text if isinstance(input_full_text, str) else str(input_full_text)
        deliv_in_str = (
            input_delivered_text
            if isinstance(input_delivered_text, str)
            else str(input_delivered_text)
        )
        ans_str = answer_text if isinstance(answer_text, str) else str(answer_text)
        record_id = f"del_{uuid.uuid4().hex[:16]}"

        with tracker.lock:
            call_seq, parent_call_id, prev_role_call_id, followup_event = (
                tracker._allocate_and_link_locked(
                    target_role=target_role,
                    brief=brief_str,
                    reason=str(reason or ""),
                    turn_index=turn_index,
                    parallel_group_id=parallel_group_id,
                )
            )
            record: dict[str, Any] = {
                "schema": DELEGATION_RECORD_SCHEMA,
                "record_type": "delegation_call",
                "record_id": record_id,
                "timestamp_utc": _utc_now_iso(),
                "session_id": session_id,
                "task_id": task_id,
                "turn_index": turn_index,
                "call_seq_in_session": call_seq,
                "caller_role": caller_role,
                "target_role": target_role,
                "target_role_raw": target_role_raw if target_role_raw is not None else target_role,
                "strategy": f"delegate:{target_role}",
                "model_id": model_id,
                "reason": str(reason or ""),
                "persona": str(persona or ""),
                "parallel": bool(parallel),
                "parallel_group_id": parallel_group_id,
                "parallel_item_index": parallel_item_index,
                "handoff_cap_chars": cap,
                "context_full_chars": context_full_chars,
                "context_delivered_chars": context_delivered_chars,
                "handoff_truncated": handoff_truncated,
                "handoff_cap_utilization": handoff_cap_utilization,
                "context_retained_fraction": context_retained_fraction,
                "context_full_sha256": _sha256_text(ctx_str),
                "context_delivered_sha256": _sha256_text(delivered_context),
                "brief_text": brief_str,
                "brief_chars": len(brief_str),
                "brief_sha256": _sha256_text(brief_str),
                "input_full_chars": len(full_in_str),
                "input_delivered_chars": len(deliv_in_str),
                "input_full_sha256": _sha256_text(full_in_str),
                "input_delivered_sha256": _sha256_text(deliv_in_str),
                "input_text": deliv_in_str,
                "answer_text": ans_str,
                "answer_chars": len(ans_str),
                "answer_sha256": _sha256_text(ans_str),
                "outcome": str(outcome),
                "error": str(error) if error is not None else None,
                "elapsed_sec": round(float(elapsed_sec), 6),
                "schema_validation": bool(schema_validation),
                "schema_valid": schema_valid,
                "schema_attempts": schema_attempts,
                "schema_retry_count": schema_retry_count,
                "parent_call_id": parent_call_id,
                "previous_call_id_for_role": prev_role_call_id,
                "caller_followup_event": followup_event,
            }
            _append_record(record)
            tracker._commit_locked(
                _PriorCallSummary(
                    record_id=record_id,
                    target_role=target_role,
                    brief=brief_str,
                    brief_tokens=_tokenize(brief_str),
                    answer_text=ans_str,
                    answer_tokens=_tokenize(ans_str),
                    turn_index=turn_index,
                    outcome=str(outcome),
                    schema_valid=schema_valid,
                    parallel_group_id=parallel_group_id,
                )
            )
            return record
    except Exception:
        logger.debug("RI-25a delegation record capture failed", exc_info=True)
        return None


def record_caller_followup(
    *,
    repl: Any,
    kind: str,
    is_reask: bool,
    detail_text: str = "",
    escalation_target: str | None = None,
) -> dict[str, Any] | None:
    """Persist a non-delegate caller follow-up event (e.g. escalate/FINAL) linked to the prior delegation.

    Emits nothing when the flag is OFF or when the session has recorded no prior
    delegation calls. Never raises into REPL execution.
    """
    if not delegation_record_capture_enabled():
        return None
    try:
        tracker = getattr(repl, "_ri25_delegation_tracker", None)
        if not isinstance(tracker, DelegationSessionTracker):
            return None
        session_id = str(
            getattr(repl, "_session_id", "") or getattr(repl, "task_id", "") or "unknown"
        )
        task_id = str(getattr(repl, "task_id", "") or session_id)
        turn_index = int(getattr(repl, "_execution_count", 0) or 0)
        caller_role = str(getattr(repl, "role", "") or "unknown")
        text_str = detail_text if isinstance(detail_text, str) else str(detail_text)
        text_tokens = _tokenize(text_str)

        with tracker.lock:
            prior = tracker._latest_prior_locked()
            if prior is None:
                return None
            refs_answer = _references_prior_answer(
                text_str, text_tokens, prior.answer_text, prior.answer_tokens
            )
            cues = _find_reask_cues(text_str, "")
            signals: list[str] = []
            if is_reask:
                signals.append(kind)
            if refs_answer:
                signals.append("references_prior_answer")
            if cues:
                signals.append("reask_cue_in_followup")
            record_id = f"fup_{uuid.uuid4().hex[:16]}"
            record: dict[str, Any] = {
                "schema": DELEGATION_RECORD_SCHEMA,
                "record_type": "caller_followup",
                "record_id": record_id,
                "timestamp_utc": _utc_now_iso(),
                "session_id": session_id,
                "task_id": task_id,
                "turn_index": turn_index,
                "caller_role": caller_role,
                "parent_call_id": prior.record_id,
                "previous_call_id_for_role": prior.record_id,
                "escalation_target": escalation_target,
                "followup_text_chars": len(text_str),
                "followup_text_sha256": _sha256_text(text_str),
                "caller_followup_event": {
                    "kind": kind,
                    "linked_record_id": prior.record_id,
                    "linked_target_role": prior.target_role,
                    "linked_turn_index": prior.turn_index,
                    "turn_delta": turn_index - prior.turn_index,
                    "is_reask": bool(is_reask),
                    "reask_signals": signals,
                    "reask_cues": cues,
                    "references_prior_answer": refs_answer,
                    "prior_outcome": prior.outcome,
                },
            }
            _append_record(record)
            return record
    except Exception:
        logger.debug("RI-25a caller follow-up capture failed", exc_info=True)
        return None
