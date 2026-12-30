"""Shared safe-adoption predicate for upgrade/escalation answers (MCM Lever #7)."""

from __future__ import annotations

_SENTINEL_PREFIXES = (
    "[ERROR",
    "[Max turns",
    "[Delegation timeout",
    "[Inference failed",
    "[Backend error",
)


def is_adoptable_answer(answer: str | None, *, allow_short: bool = True) -> bool:
    """False for None/blank or in-band orchestrator error sentinels."""
    if not isinstance(answer, str):
        return False
    text = answer.strip()
    if not text:
        return False
    if text.startswith(_SENTINEL_PREFIXES):
        return False
    if not allow_short and len(text) < 2:
        return False
    return True


def adopt_upgrade(
    prior_answer: str,
    prior_producer: str,
    candidate_answer: str | None,
    candidate_producer: str,
) -> tuple[str, str, bool]:
    """Adopt candidate only if adoptable; otherwise keep the prior answer."""
    if is_adoptable_answer(candidate_answer):
        return str(candidate_answer).strip(), candidate_producer, True
    return prior_answer, prior_producer, False
