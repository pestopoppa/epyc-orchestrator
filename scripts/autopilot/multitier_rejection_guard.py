"""Durable, code/stack-scoped attribution of binding multitier rejections."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from src.autopilot_core.action_identity import canonical_action

REJECTIONS_KEY = "multitier_rejected_candidates"
MAX_REJECTIONS = 64
_OBSERVATIONAL = {"seed_batch", "deep_eval", "rollback", "distill_knowledge"}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def canonical_action_signature(action: Any) -> str | None:
    """Keep behavioral fields; ignore narrative and restore bookkeeping."""
    if not isinstance(action, dict) or not action.get("type"):
        return None
    if action["type"] in _OBSERVATIONAL:
        return None
    basis = canonical_action(action)
    if action["type"] == "structural_experiment":
        basis = {"type": action["type"], "flags": action.get("flags", {})}
    return _json(basis)


def current_code_epoch() -> str:
    """HEAD plus stable infra components, excluding candidate dirty-tree changes.

    Candidate mutations and their rollback must not manufacture a new epoch.
    AP-55 component digests exclude server PIDs and observation timestamps.
    """
    from src.autopilot_core.infra_fingerprint import collect_infra_fingerprint

    fingerprint = collect_infra_fingerprint()
    components = fingerprint.get("components") or {}
    head = (components.get("orchestrator") or {}).get("commit", "unavailable")
    stack = {
        k: v for k, v in (fingerprint.get("component_digests") or {}).items() if k != "orchestrator"
    }
    return hashlib.sha256(_json([head, stack]).encode()).hexdigest()[:24]


def record_multitier_rejection(
    state: dict[str, Any],
    pending: Mapping[str, Any],
    *,
    trial_id: int,
    failed_tier: Any,
    reason: str,
    code_epoch: str,
) -> None:
    """Upsert a terminal rejection, retaining the last 64 distinct identities."""
    action_sig = canonical_action_signature(pending.get("candidate_action"))
    candidate_fp = pending.get("candidate") or pending.get("candidate_fp")
    if not action_sig and not candidate_fp:
        return
    records = [
        row
        for row in state.get(REJECTIONS_KEY, [])
        if isinstance(row, dict)
        and not (
            row.get("code_epoch") == code_epoch
            and (
                (action_sig and row.get("action_sig") == action_sig)
                or (candidate_fp and row.get("candidate_fp") == candidate_fp)
            )
        )
    ]
    records.append(
        dict(
            candidate_fp=candidate_fp,
            action_sig=action_sig,
            code_epoch=code_epoch,
            trial_id=trial_id,
            failed_tier=failed_tier,
            reason=str(reason),
        )
    )
    state[REJECTIONS_KEY] = records[-MAX_REJECTIONS:]


def _match(state: Mapping[str, Any], key: str, value: Any, epoch: str) -> tuple[bool, str | None]:
    if value:
        for row in reversed(state.get(REJECTIONS_KEY, [])):
            if isinstance(row, dict) and row.get("code_epoch") == epoch and row.get(key) == value:
                return True, (
                    f"multitier rejection T{row.get('failed_tier')} at trial "
                    f"{row.get('trial_id')}: {row.get('reason')}; choose a different mutation"
                )
    return False, None


def is_multitier_rejected_action(
    state: Mapping[str, Any], action: Any, *, code_epoch: str
) -> tuple[bool, str | None]:
    return _match(state, "action_sig", canonical_action_signature(action), code_epoch)


def is_multitier_rejected_candidate(
    state: Mapping[str, Any], candidate_fp: str, *, code_epoch: str
) -> tuple[bool, str | None]:
    return _match(state, "candidate_fp", candidate_fp, code_epoch)


def rejection_reason(
    state: Mapping[str, Any], action: Any = None, *, candidate_fp: str | None = None
) -> str | None:
    """Runtime seam shared by planner, eligibility, and forced queue dispatch."""
    if not state.get(REJECTIONS_KEY):
        return None
    epoch = current_code_epoch()
    return (
        is_multitier_rejected_action(state, action, code_epoch=epoch)[1]
        or is_multitier_rejected_candidate(state, candidate_fp, code_epoch=epoch)[1]
    )


def format_multitier_rejections_for_planner(state: Mapping[str, Any], *, code_epoch: str) -> str:
    rows = [
        row
        for row in state.get(REJECTIONS_KEY, [])
        if isinstance(row, dict) and row.get("code_epoch") == code_epoch
    ]
    if not rows:
        return ""
    lines = ["### Multitier Rejections — choose a different lever in this code/stack epoch"]
    for row in rows[-5:]:
        identity = row.get("action_sig") or row.get("candidate_fp")
        line = f"- {identity}: T{row.get('failed_tier')} trial {row.get('trial_id')}: {row.get('reason')}"
        lines.append(" ".join(line.split())[:300])
    return "\n".join(lines)
