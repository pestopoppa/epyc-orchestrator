"""Wave BH-A: role-scoped selective replay for screening (pure, fail-closed).

Only ever used for screening (tier < 2, never promotion). Any ambiguity returns
None / eligible=False so the caller runs a FULL eval.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

MIN_UNTOUCHED = 10
_PROMPT_TYPES = frozenset({"prompt_mutation", "gepa", "gepa_optimize", "prompt_forge"})
_NUMERIC_TYPES = frozenset({"numeric_trial"})
# Exact fail-closed allowlists verified against orchestration/prompts/ and live E23 journal.
_PROMPT_FILE_ROLES: dict[str, frozenset[str]] = {
    "architect_general.md": frozenset({"architect_general"}),
    "architect_investigate.md": frozenset({"architect_general"}),
    "architect_synthesis.md": frozenset({"architect_general"}),
    "coder_escalation.md": frozenset({"coder_escalation"}),
    "coder_primary.md": frozenset({"coder_escalation"}),
    "frontdoor.md": frozenset({"frontdoor"}),
    "ingest_long_context.md": frozenset({"ingest_long_context", "frontdoor"}),
    "worker_general.md": frozenset({"worker_general", "frontdoor"}),
    "worker_math.md": frozenset({"worker_math", "frontdoor"}),
    "worker_explore.md": frozenset({"worker_explore", "frontdoor"}),
    "worker_vision.md": frozenset({"worker_vision"}),
}
_NUMERIC_SURFACE_ROLES: dict[str, frozenset[str]] = {
    "delegation.ds41f_architect_effort": frozenset({"architect_general"}),
    "delegation.ds41f_max_unclosed_think_chars": frozenset({"architect_general"}),
    # Architect may delegate to coder_escalation, so include both (still skips frontdoor).
    "delegation.coder_reasoning_budget": frozenset({"coder_escalation", "architect_general"}),
}


def target_roles_for_action(action: Any) -> frozenset[str] | None:
    """Exact canonical role set the action touches, or None (= full eval, fail-closed)."""
    if not isinstance(action, Mapping):
        return None
    typ = str(action.get("type") or action.get("action") or "").lower()
    if typ in _PROMPT_TYPES:
        raw = str(action.get("file") or action.get("target_file") or "").strip()
        if not raw:
            return None
        base = raw.replace("\\", "/").rsplit("/", 1)[-1].lower()
        return _PROMPT_FILE_ROLES.get(base)
    if typ in _NUMERIC_TYPES:
        surface = str(action.get("surface") or "").strip().lower()
        roles = _NUMERIC_SURFACE_ROLES.get(surface)
        if roles is None:
            return None
        params = action.get("params")
        if isinstance(params, Mapping):
            for k in params:
                kl = str(k).lower()
                if any(tok in kl for tok in ("rout", "classif", "escalat", "dispatch", "global")):
                    return None
        return roles
    return None


def _qid(row: Mapping[str, Any]) -> str:
    return str(row.get("qid") or row.get("question_id") or row.get("id") or "")


def _role(row: Mapping[str, Any]) -> str:
    # Live journal rows record the canonical routed role under `route`.
    return str(row.get("route") or row.get("routed_role") or row.get("role") or "")


def _trajectory(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read journal evidence from the row or details, rejecting conflicting records.

    Legacy route-only records are supported. A recorded multi-step trajectory
    needs both hashes, and tool use needs role and observation evidence.
    """
    route = _role(row)
    if not route:
        return None
    role_keys = ("descendant_roles", "delegated_roles", "tool_roles", "role_history")
    hash_keys = ("fork_state_hash", "message_prefix_hash")
    evidence: dict[str, Any] = {}
    details = row.get("details")
    for source in (row, details if isinstance(details, Mapping) else {}):
        for key in (*role_keys, *hash_keys, "tools_used", "tool_observations"):
            if key not in source:
                continue
            value = source[key]
            if key in role_keys:
                containers = (
                    (list, tuple) if key == "role_history" else (list, tuple, set, frozenset)
                )
                if not isinstance(value, containers) or any(
                    not isinstance(role, str) or not role.strip() for role in value
                ):
                    return None
                value = tuple(value) if key == "role_history" else tuple(sorted(set(value)))
            elif key in hash_keys:
                if not isinstance(value, str) or not value.strip():
                    return None
            elif key == "tools_used":
                if type(value) is not int or value < 0:
                    return None
            else:
                if not isinstance(value, (list, tuple)):
                    return None
                try:
                    value = tuple(
                        json.dumps(item, sort_keys=True, allow_nan=False) for item in value
                    )
                except (TypeError, ValueError, RecursionError):
                    return None
            if key in evidence and evidence[key] != value:
                return None
            evidence[key] = value

    history = evidence.get("role_history", ())
    descendants = (
        set(evidence.get("descendant_roles", ()))
        | set(evidence.get("delegated_roles", ()))
        | (set(history) - {route})
    )
    tool_roles = evidence.get("tool_roles", ())
    observations = evidence.get("tool_observations", ())
    tools_used = evidence.get("tools_used", len(observations))
    if (tools_used or tool_roles or observations) and (
        not tool_roles or not observations or tools_used != len(observations)
    ):
        return None
    fork_state, prefix = (evidence.get(key) for key in hash_keys)
    if (descendants or len(history) > 1 or tools_used or fork_state or prefix) and not (
        fork_state and prefix
    ):
        return None
    return {
        "route": route,
        "descendant_roles": tuple(sorted(descendants)),
        "role_history": history if history != (route,) else (),
        "tool_roles": tool_roles,
        "tool_observations": observations,
        "fork_state_hash": fork_state,
        "message_prefix_hash": prefix,
    }


def _errored(row: Mapping[str, Any]) -> bool:
    disp = str(row.get("disposition") or "")
    return bool(
        row.get("error")
        or row.get("errored")
        or row.get("failure_provenance")
        or (disp and disp not in ("scored", "task_failed"))
    )


def _correct(row: Mapping[str, Any]) -> Any:
    v = row.get("correct")
    return row.get("score") if v is None else v


def _is_audit(row: Mapping[str, Any]) -> bool:
    part = str(row.get("partition") or row.get("eval_partition") or "core")
    suite = str(row.get("suite") or "")
    return bool(
        part != "core"
        or suite.startswith("sentinel_")
        or row.get("tool_sentinel")
        or row.get("audit")
        or row.get("audit_partition")
    )


def _fail(reason: str) -> dict[str, Any]:
    return {
        "eligible": False,
        "reason": reason,
        "replay_qids": [],
        "reused_qids": [],
        "canary_qids": [],
        "affected_qids": [],
        "expected_savings_frac": 0.0,
    }


def plan_selective_replay(
    questions: Iterable[Mapping[str, Any] | str],
    baseline_rows: Iterable[Mapping[str, Any]],
    target_roles: Iterable[str] | None,
    *,
    baseline_fingerprint: Mapping[str, Any] | None,
    candidate_fingerprint: Mapping[str, Any] | None,
    comparable: bool | None = None,
    canary_n: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    roles = frozenset(str(r) for r in (target_roles or ()))
    if not roles:
        return _fail("no_target_roles")
    if not baseline_fingerprint or not candidate_fingerprint:
        return _fail("missing_or_incompatible_fingerprint")
    if comparable is None:
        try:
            from src.autopilot_core.infra_fingerprint import (
                COMPARABLE,
                compare_infra_fingerprints,
            )

            cmp = compare_infra_fingerprints(candidate_fingerprint, baseline_fingerprint)
            comparable = cmp.get("status") == COMPARABLE
        except Exception:
            comparable = False
    if comparable is not True:
        return _fail("missing_or_incompatible_fingerprint")
    base = {_qid(r): r for r in baseline_rows if _qid(r)}
    qids = sorted({(_qid(q) if isinstance(q, Mapping) else str(q)) for q in questions} - {""})
    if not qids:
        return _fail("insufficient_savings")
    affected: list[str] = []
    untouched: list[str] = []
    trajectories: dict[str, dict[str, Any]] = {}
    for q in qids:
        b = base.get(q)
        if b is None or _errored(b) or _is_audit(b) or _correct(b) is None:
            affected.append(q)
            continue
        trajectory = _trajectory(b)
        if trajectory is None or roles.intersection(
            (trajectory["route"], *trajectory["descendant_roles"], *trajectory["tool_roles"])
        ):
            affected.append(q)
        else:
            untouched.append(q)
            trajectories[q] = trajectory
    if len(untouched) < MIN_UNTOUCHED or len(untouched) <= canary_n:
        return _fail("insufficient_savings")
    canary = sorted(random.Random(seed).sample(untouched, max(1, int(canary_n))))
    cset = set(canary)
    reused = [q for q in untouched if q not in cset]
    return {
        "eligible": True,
        "reason": "ok",
        "replay_qids": affected + canary,
        "affected_qids": affected,
        "canary_qids": canary,
        "reused_qids": reused,
        "untouched_qids": untouched,
        "expected_savings_frac": len(reused) / len(qids),
        "baseline_trajectories": trajectories,
    }


def merge_selective_replay_results(
    replayed_rows: Iterable[Mapping[str, Any]],
    baseline_rows: Iterable[Mapping[str, Any]],
    reused_qids: Sequence[str],
    canary_qids: Sequence[str],
) -> dict[str, Any]:
    """canary_ok=False => caller MUST re-run reused_qids (full eval)."""
    rep = {_qid(r): r for r in replayed_rows if _qid(r)}
    base = {_qid(r): r for r in baseline_rows if _qid(r)}
    diverged: list[str] = []
    for q in canary_qids:
        r, b = rep.get(q), base.get(q)
        baseline_trajectory = _trajectory(b) if b is not None else None
        if (
            r is None
            or b is None
            or _correct(r) != _correct(b)
            or _errored(r) != _errored(b)
            or baseline_trajectory is None
            or _trajectory(r) != baseline_trajectory
        ):
            diverged.append(q)
    if diverged:
        return {
            "canary_ok": False,
            "diverged_qids": diverged,
            "merged": [],
            "rerun_qids": list(reused_qids),
        }
    if any(q not in base or _trajectory(base[q]) is None for q in reused_qids):
        return {
            "canary_ok": False,
            "diverged_qids": [],
            "merged": [],
            "rerun_qids": list(reused_qids),
        }
    merged = [dict(r) for r in rep.values()]
    merged += [{**base[q], "selective_reused": True} for q in reused_qids]
    return {"canary_ok": True, "diverged_qids": [], "merged": merged, "rerun_qids": []}
