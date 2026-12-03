"""MHS-8 — strict "only screened effects apply" gate for code mutations.

The legacy apply path refuses ``UNSAFE`` explicitly and ``UNKNOWN`` only indirectly (through the
default risk gate of 1.0). This module states the rule as an ALLOWLIST instead of a denylist: a
mutation may apply only when every one of the following holds, and anything else fails closed.

1. ``syntax_valid is True`` and ``safety_valid is True`` (truthy look-alikes are not accepted);
2. its ``effect`` is an exact member of the closed MHS-1 vocabulary (an enum member or its exact
   value string; aliases, unrecognised strings and non-strings are refused, never normalized into
   a benign effect);
3. that effect is in the approved set (default: the four effects the static screen can assign,
   ``INERT``/``CONSTRAIN``/``EXPAND``/``REPLACE``); ``UNKNOWN`` and ``UNSAFE`` can never be
   approved, even if a caller lists them;
4. the MHS-4 risk gate admits the effect;
5. its ``screen_stamp`` matches a recomputed digest of exactly what the screen judged (target,
   type, both contents, effect, verdict), so a hand-built or post-screen-edited mutation is refused.

Pure and import-safe: standard library plus ``mutation_guards`` only. The stamp formula is
byte-identical to ``species.prompt_forge.code_mutation_screen_stamp`` (parity is pinned by test).
The mutation object is duck-typed; any exception while reading it is a refusal, not a pass.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from src.autopilot_core.mutation_guards import MutationEffect, mutation_risk_gate_reason

# Effects the static screen can assign to a passing mutation. UNKNOWN/UNSAFE are excluded forever.
SCREENABLE_EFFECTS: frozenset[MutationEffect] = frozenset(
    {
        MutationEffect.INERT,
        MutationEffect.CONSTRAIN,
        MutationEffect.EXPAND,
        MutationEffect.REPLACE,
    }
)
NEVER_APPROVABLE_EFFECTS: frozenset[MutationEffect] = frozenset(
    {MutationEffect.UNKNOWN, MutationEffect.UNSAFE}
)
DEFAULT_APPROVED_EFFECTS: frozenset[MutationEffect] = SCREENABLE_EFFECTS

_STAMP_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_EXACT_EFFECTS: dict[str, MutationEffect] = {member.value: member for member in MutationEffect}

# Stable rejection reasons (journal/telemetry keys).
REASON_OK = "ok"
REASON_MISSING = "mutation_missing"
REASON_GATE_ERROR = "gate_error"
REASON_SYNTAX = "syntax_invalid"
REASON_SAFETY = "safety_invalid"
REASON_EFFECT_UNRECOGNIZED = "effect_unrecognized"
REASON_EFFECT_UNSAFE = "effect_unsafe"
REASON_EFFECT_UNKNOWN = "effect_unknown"
REASON_EFFECT_NOT_APPROVED = "effect_not_approved"
REASON_UNSCREENED = "unscreened_mutation"
REASON_STAMP_MALFORMED = "screen_stamp_malformed"
REASON_STAMP_MISMATCH = "screen_stamp_mismatch"


class UnscreenedMutationError(PermissionError):
    """Raised by :func:`require_screened_apply` when the gate refuses a mutation."""

    def __init__(self, decision: ApplyGateDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


@dataclass(frozen=True)
class ApplyGateDecision:
    """Outcome of the MHS-8 gate. ``allowed`` is True only on the single all-checks-pass path."""

    allowed: bool
    reason: str
    effect: MutationEffect = MutationEffect.UNKNOWN

    def as_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "reason": self.reason, "effect": self.effect.value}


def _refuse(reason: str, effect: MutationEffect = MutationEffect.UNKNOWN) -> ApplyGateDecision:
    return ApplyGateDecision(allowed=False, reason=reason, effect=effect)


def strict_effect(raw: Any) -> MutationEffect | None:
    """Exact-member lookup. Returns None for anything not literally in the closed vocabulary."""
    if isinstance(raw, MutationEffect):
        return raw
    if type(raw) is str:
        return _EXACT_EFFECTS.get(raw)
    return None


def approved_effects(effects: Iterable[Any] | None = None) -> frozenset[MutationEffect]:
    """Sanitize a caller-supplied approval set: exact members only, never UNKNOWN/UNSAFE."""
    if effects is None:
        return DEFAULT_APPROVED_EFFECTS
    if isinstance(effects, (str, bytes)):
        effects = (effects,)
    approved: set[MutationEffect] = set()
    for raw in effects:
        member = strict_effect(raw)
        if member is not None and member not in NEVER_APPROVABLE_EFFECTS:
            approved.add(member)
    return frozenset(approved)


def compute_screen_stamp(
    file: str,
    mutation_type: str,
    original_content: str,
    mutated_content: str,
    effect: Any,
    syntax_valid: bool,
    safety_valid: bool,
) -> str:
    """Digest of exactly what the static screen judged (same formula as prompt_forge)."""
    payload = json.dumps(
        [
            file,
            mutation_type,
            original_content,
            mutated_content,
            MutationEffect.normalize(effect).value,
            bool(syntax_valid),
            bool(safety_valid),
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def screen_stamp_for(mutation: Any) -> str:
    """Recompute the stamp a duck-typed ``CodeMutation`` should carry."""
    return compute_screen_stamp(
        mutation.file,
        mutation.mutation_type,
        mutation.original_content,
        mutation.mutated_content,
        mutation.effect,
        mutation.syntax_valid,
        mutation.safety_valid,
    )


def _evaluate(
    mutation: Any,
    allowed: frozenset[MutationEffect],
    risk_gate: float | None,
) -> ApplyGateDecision:
    if mutation is None:
        return _refuse(REASON_MISSING)
    if getattr(mutation, "syntax_valid", False) is not True:
        return _refuse(REASON_SYNTAX)
    if getattr(mutation, "safety_valid", False) is not True:
        return _refuse(REASON_SAFETY)

    effect = strict_effect(getattr(mutation, "effect", None))
    if effect is None:
        return _refuse(REASON_EFFECT_UNRECOGNIZED)
    if effect is MutationEffect.UNSAFE:
        return _refuse(REASON_EFFECT_UNSAFE, effect)
    if effect is MutationEffect.UNKNOWN:
        return _refuse(REASON_EFFECT_UNKNOWN, effect)
    if effect not in allowed:
        return _refuse(REASON_EFFECT_NOT_APPROVED, effect)

    gate_reason = mutation_risk_gate_reason(effect, risk_gate)
    if gate_reason is not None:
        return _refuse(gate_reason, effect)

    stamp = getattr(mutation, "screen_stamp", "")
    if not isinstance(stamp, str) or not stamp:
        return _refuse(REASON_UNSCREENED, effect)
    if not _STAMP_RE.match(stamp):
        return _refuse(REASON_STAMP_MALFORMED, effect)
    if not hmac.compare_digest(stamp, screen_stamp_for(mutation)):
        return _refuse(REASON_STAMP_MISMATCH, effect)
    return ApplyGateDecision(allowed=True, reason=REASON_OK, effect=effect)


def screened_apply_gate(
    mutation: Any,
    *,
    allowed_effects: Iterable[Any] | None = None,
    risk_gate: float | None = None,
) -> ApplyGateDecision:
    """Decide whether ``mutation`` may apply. Never raises; every error path refuses."""
    try:
        allowed = approved_effects(allowed_effects)
        return _evaluate(mutation, allowed, risk_gate)
    except Exception as exc:  # noqa: BLE001 - fail closed on any malformed input
        return _refuse(f"{REASON_GATE_ERROR}:{type(exc).__name__}")


def require_screened_apply(
    mutation: Any,
    *,
    allowed_effects: Iterable[Any] | None = None,
    risk_gate: float | None = None,
) -> ApplyGateDecision:
    """Like :func:`screened_apply_gate` but raises :class:`UnscreenedMutationError` on refusal."""
    decision = screened_apply_gate(mutation, allowed_effects=allowed_effects, risk_gate=risk_gate)
    if not decision.allowed:
        raise UnscreenedMutationError(decision)
    return decision


__all__ = [
    "DEFAULT_APPROVED_EFFECTS",
    "NEVER_APPROVABLE_EFFECTS",
    "SCREENABLE_EFFECTS",
    "ApplyGateDecision",
    "UnscreenedMutationError",
    "approved_effects",
    "compute_screen_stamp",
    "require_screened_apply",
    "screen_stamp_for",
    "screened_apply_gate",
    "strict_effect",
]
