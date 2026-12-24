"""Autopilot action handlers and dispatcher.

Extracted from autopilot.py during the 2026-05-22 Tranche-5 refactor. Each
action type from the controller's response maps to one `_action_<type>`
handler; `dispatch_action()` is the public facade that:
  1. validates single-variable scope (AP-9)
  2. routes to the matching handler

Behavior is preserved verbatim — no semantic changes to any action. The
handler signatures pack the autopilot's many species/state objects into an
`_ActionContext` bundle so each handler stays readable.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable, Iterable

from config_applicator import apply_params
from controller_io import (  # noqa: F401
    _ACTION_SCHEMAS,
    _unwrap_planner_scalar_params,
    suppressed_numeric_surfaces,
    validate_single_variable,
)
import harness_layers
from multitier_state import MultitierState
import rejected_mutation_ledger
from mutation_author_capture import author_capture_kwargs
from nonscalar_unlock import prompt_replay_detail
from safety_gate import EvalResult, SafetyGate
from species.prompt_forge import diversity_coverage_penalty
from src.autopilot_core.tier_specs import (
    UnmeasuredObjectiveError,
    objectives_from,
    seq_task_rate_qph_from,
)
from src.routing.effort_controller import VALID_ROUTING_EFFORTS

# Keep planner JSON and dispatch validation aligned with the deep-eval handler.
_ACTION_SCHEMAS["deep_eval"]["allowed"].add("routing_effort")

ORCH_ROOT = Path(__file__).resolve().parents[2]

# Operator decision 2026-09-16: a prompt / code / GEPA mutation is identified by the sha256
# of the file content actually SERVED. Handlers hash the served file(s) right after the
# mutation is written and immediately before the eval runs, and leave the record here; the
# trial loop pops it into ``eval_details.served_content``. It is never written onto the
# action, so a forced re-run (which copies the stored action) cannot inherit a stale sha,
# and action fingerprints / repeat detection are unchanged.
SERVED_CONTENT_STATE_KEY = "_trial_served_content"
# MHS-15: warn-only prompt-interference findings for the trial's mutation; the trial loop
# pops it into ``eval_details.prompt_interference_warnings``.
PROMPT_LINT_STATE_KEY = "_trial_prompt_interference_warnings"


def served_content_record(
    paths: Iterable[Path], *, root: Path | None = None
) -> dict[str, Any] | None:
    """``{"files": {path: sha256}}`` for the files as they are on disk now, or None."""
    import hashlib

    root = ORCH_ROOT if root is None else root

    files: dict[str, str] = {}
    for path in paths:
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            log.warning("served-content hash failed for %s: %s", path, exc)
            return None
        try:
            key = str(path.resolve().relative_to(Path(root).resolve()))
        except ValueError:
            key = str(path.resolve())
        files[key] = hashlib.sha256(data).hexdigest()
    if not files:
        return None
    return {"files": dict(sorted(files.items()))}


def _record_served_content(
    ctx: "_ActionContext",
    paths: Iterable[Path],
    *,
    restore: dict[str, Any] | None = None,
) -> None:
    """Leave the served-file record for the loop; ``restore`` is the multitier preimage.

    ``restore`` = ``{"kind": "prompt"|"code", "file": ..., "preimage": original text,
    "preimage_sha256": ...}``. It stays in loop state and the pending multitier record only;
    the journal row keeps the served shas alone.
    """
    record = served_content_record(paths)
    if record is None:
        ctx.state.pop(SERVED_CONTENT_STATE_KEY, None)
        return
    record["captured_at"] = datetime.now(timezone.utc).isoformat()
    if restore is not None:
        record["restore"] = restore
    ctx.state[SERVED_CONTENT_STATE_KEY] = record


def _mutation_restore(kind: str, mutation: Any) -> dict[str, Any] | None:
    import hashlib

    original = getattr(mutation, "original_content", None)
    if not isinstance(original, str):
        return None
    return {
        "kind": kind,
        "file": str(getattr(mutation, "file", "") or ""),
        "new_file": bool(getattr(mutation, "mutation_type", "") == "new_file" and not original),
        "preimage": original,
        "preimage_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
    }


MULTITIER_ROLLBACK_MAX_FAILURES = max(
    1, int(os.environ.get("AUTOPILOT_MULTITIER_ROLLBACK_MAX_FAILURES", "3") or 3)
)
ROLLBACK_EXTERNAL_CHANGE_ALARM_KEY = "autopilot-multitier-rollback-external-change"
ROLLBACK_STALLED_ALARM_KEY = "autopilot-multitier-rollback-stalled"


def _mutation_target_path(ctx: "_ActionContext", restore: dict[str, Any]) -> Path:
    target = str(restore.get("file") or "")
    if restore.get("kind") == "prompt":
        return Path(ctx.forge._resolve_prompt_path(target))
    return ORCH_ROOT / target


def _file_sha(path: Path) -> str | None:
    import hashlib

    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _mutation_served_sha(ctx: "_ActionContext", restore: dict[str, Any], served: Any) -> str | None:
    """The sha the candidate served for its target file (from the staged identity)."""
    files = (served or {}).get("files") if isinstance(served, dict) else None
    if not isinstance(files, dict):
        return None
    path = _mutation_target_path(ctx, restore).resolve()
    for rel, sha in files.items():
        if (ORCH_ROOT / rel).resolve() == path:
            return str(sha)
    return None


def _restore_mutation_preimage(
    ctx: "_ActionContext", restore: Any, served: Any = None
) -> dict[str, Any]:
    """Multitier rollback of a rejected mutation candidate: write the preimage back.

    Writes ONLY when the file still holds exactly the content the candidate served. If the
    file changed since staging (an operator edit, a pull, a merge), the change is not the
    candidate's to undo: nothing is written and ``status = "external_change"`` is returned
    (gate-frontier review fix 2). The final on-disk state is attested separately by
    :func:`_attest_mutation_restore`, after the checkpoint restore (fix 1).
    """
    if not isinstance(restore, dict) or not isinstance(restore.get("preimage"), str):
        return {"status": "error", "error": "mutation candidate lacks a restore preimage"}
    kind = restore.get("kind")
    target = str(restore.get("file") or "")
    if kind not in {"prompt", "code"}:
        return {"status": "error", "error": f"unknown mutation restore kind: {kind}"}
    try:
        path = _mutation_target_path(ctx, restore)
        expected = _mutation_served_sha(ctx, restore, served)
        current = _file_sha(path)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": f"mutation restore precheck failed: {exc}"}
    if expected is None:
        return {"status": "error", "error": f"no staged served sha for {target}"}
    if current != expected:
        return {
            "status": "external_change",
            "file": target,
            "served_sha256": expected,
            "current_sha256": current,
            "error": (
                f"{target} changed since the candidate was staged (served {expected[:12]}, "
                f"now {(current or 'missing')[:12]}); preimage NOT written"
            ),
        }
    try:
        if kind == "prompt":
            from species.prompt_forge import PromptMutation

            ctx.forge.revert_mutation(
                PromptMutation(
                    file=target,
                    mutation_type="multitier_rollback",
                    description="multitier rollback of a rejected mutation candidate",
                    original_content=restore["preimage"],
                )
            )
        else:
            from species.prompt_forge import CodeMutation

            new_file = bool(restore.get("new_file"))
            ctx.forge.revert_code_mutation(
                CodeMutation(
                    file=target,
                    mutation_type="new_file" if new_file else "multitier_rollback",
                    description="multitier rollback of a rejected mutation candidate",
                    original_content=restore["preimage"],
                )
            )
    except Exception as exc:  # noqa: BLE001 - reported as a rollback failure
        return {"status": "error", "error": f"mutation restore failed: {exc}"}
    return _attest_mutation_restore(ctx, restore)


def _attest_mutation_restore(ctx: "_ActionContext", restore: dict[str, Any]) -> dict[str, Any]:
    """The on-disk state of the candidate's file equals its preimage (or is absent)."""
    target = str(restore.get("file") or "")
    try:
        path = _mutation_target_path(ctx, restore)
        current = _file_sha(path)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": f"mutation restore attestation failed: {exc}"}
    if restore.get("new_file"):
        if current is not None:
            return {"status": "error", "error": f"new_file {target} still present"}
        return {"status": "ok", "file": target, "removed": True}
    if current != restore.get("preimage_sha256"):
        return {
            "status": "error",
            "error": f"mutation restore attestation failed for {target}: sha {current}",
        }
    return {"status": "ok", "file": target, "sha256": current}


def _public_pending_copy(pending: dict[str, Any]) -> dict[str, Any]:
    """A pending-candidate snapshot without the preimage text (fix 4)."""
    copy_ = dict(pending)
    copy_.pop("candidate_restore", None)
    return copy_


def _raise_rollback_alarm(key: str, severity: str, message: str, evidence: dict[str, Any]) -> None:
    try:
        from eval_leakage_monitor import AlarmChannelClient

        AlarmChannelClient().raise_alarm(message, evidence, key=key, severity=severity)
    except Exception as exc:  # noqa: BLE001 - an alarm must never break the rollback path
        log.error("multitier rollback alarm %s could not be raised: %s", key, exc)


def _served_prompt_path(ctx: "_ActionContext", filename: str) -> Path | None:
    try:
        return ctx.forge._resolve_prompt_path(filename)
    except Exception:  # noqa: BLE001 - identity is optional evidence, never a failure
        return None

SEQ_PROMOTION_RECENT_QID_TRIALS = int(
    os.environ.get("AUTOPILOT_SEQ_PROMOTION_RECENT_QID_TRIALS", "100")
)
SEQ_PROMOTION_RECENT_QID_DAYS = int(os.environ.get("AUTOPILOT_SEQ_PROMOTION_RECENT_QID_DAYS", "60"))


def _apply_params(*args, **kwargs):
    """Apply numeric parameters via config_applicator.apply_params.

    B5-04: Direct import replaces the historical module-registry lookup across
    ('scripts.autopilot.autopilot', 'autopilot', '__main__'). Tests should
    patch ``actions.apply_params`` or ``actions._apply_params``.
    """
    return apply_params(*args, **kwargs)


def _capture_param_preimage(params: dict[str, Any]) -> dict[str, Any]:
    """Lazy import keeps action-module test monkeypatching and load order intact."""
    try:
        from config_applicator import capture_reversible_param_preimage
    except ImportError:  # pragma: no cover - package-path invocation
        from scripts.autopilot.config_applicator import capture_reversible_param_preimage

    return capture_reversible_param_preimage(params)


def _restore_param_preimage(preimage: dict[str, Any]) -> dict[str, Any]:
    try:
        from config_applicator import restore_reversible_param_preimage
    except ImportError:  # pragma: no cover - package-path invocation
        from scripts.autopilot.config_applicator import restore_reversible_param_preimage

    return restore_reversible_param_preimage(preimage)


try:
    from autopilot_settings import AutopilotSettings, truthy as _truthy
except ImportError:  # pragma: no cover - package-path invocation
    from scripts.autopilot.autopilot_settings import AutopilotSettings, truthy as _truthy


def _multitier_runtime_enabled(settings: AutopilotSettings | None = None) -> bool:
    if settings is not None:
        return bool(settings.multitier_promotion)
    return _truthy(os.environ.get("AUTOPILOT_MULTITIER_PROMOTION", "0"))


def _normalize_numeric_trial_params(
    surface: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Accept controller-friendly short param names for a numeric surface.

    NumericSwarm's internal/applicator names are fully qualified
    (``kv.keep_ratio``), but the controller often emits the user-facing knob
    name from the action schema (``keep_ratio``). Normalize when the short name
    is unambiguous within the selected surface and leave unknown keys untouched
    so the applicator can report an actionable error.
    """
    if not params:
        return {}
    try:
        from species.numeric_swarm import SURFACES
    except Exception:
        log.debug("Could not import NumericSwarm surfaces for param normalization", exc_info=True)
        return dict(params)

    specs = SURFACES.get(surface, [])
    full_names = {spec.name for spec in specs}
    short_to_full: dict[str, str] = {}
    for spec in specs:
        if "." not in spec.name:
            continue
        short = spec.name.split(".", 1)[1]
        if short in short_to_full:
            short_to_full.pop(short, None)
        else:
            short_to_full[short] = spec.name

    normalized: dict[str, Any] = {}
    for key, value in params.items():
        key_s = str(key)
        if key_s in full_names:
            normalized[key_s] = value
        elif key_s in short_to_full:
            normalized[short_to_full[key_s]] = value
        else:
            normalized[key_s] = value
    return normalized


def _numeric_apply_error_skip(
    *,
    surface: str,
    params: dict[str, Any],
    apply_result: dict[str, Any],
) -> SkipOutcome:
    errors = apply_result.get("errors") or []
    if isinstance(errors, str):
        errors = [errors]
    reason = "; ".join(str(error) for error in errors) or str(apply_result)
    unknown = apply_result.get("unknown_params") or []
    status = "invalid" if unknown or "unknown_params:" in reason else "skipped"
    infra = _numeric_apply_error_is_infra(reason, apply_result)
    return SkipOutcome(
        status,
        (
            f"numeric_trial params failed to apply for surface {surface}: {reason}; "
            f"params={dict(params)}"
        ),
        "numeric_trial",
        bug_corrupted_by="env_restart_apply_failure" if infra else "",
        bug_corrupted_reason=(
            "numeric_trial params were not applied because API/env restart failed" if infra else ""
        ),
    )


def _numeric_apply_error_is_infra(reason: str, apply_result: dict[str, Any]) -> bool:
    """True when params failed because orchestration reload infrastructure failed."""
    if apply_result.get("unknown_params") or "unknown_params:" in reason:
        return False
    return "env_restart:" in reason


def _numeric_apply_no_changes(apply_result: dict[str, Any]) -> bool:
    if apply_result.get("status") == "error":
        return False
    if apply_result.get("status") == "no_changes":
        return True
    nested_results = [
        apply_result.get("hot_swap_result"),
        apply_result.get("env_result"),
        apply_result.get("kv_compact_result"),
    ]
    present = [result for result in nested_results if isinstance(result, dict)]
    return bool(present) and all(result.get("status") == "no_changes" for result in present)


def _numeric_no_change_skip(
    *,
    surface: str,
    params: dict[str, Any],
) -> SkipOutcome:
    return SkipOutcome(
        "skipped",
        (
            f"numeric_trial params produced no live config changes for surface "
            f"{surface}; params={dict(params)}"
        ),
        "numeric_trial",
    )


if TYPE_CHECKING:
    from experiment_journal import ExperimentJournal
    from pareto_archive import ParetoArchive
    from eval_tower import EvalTower
    from species import (
        Seeder,
        NumericSwarm,
        PromptForge,
        StructuralLab,
        EvolutionManager,
    )
    from orchestration.repl_memory.strategy_store import StrategyStore

log = logging.getLogger("autopilot")
_SKILL_EFFICACY_GATE_ENV = "AUTOPILOT_SKILL_EFFICACY_GATE"
_BSV2_ACCEPT_GATE_ENV = "AUTOPILOT_BSV2_ACCEPT_GATE"
#: R1-R5 accept-rigor sub-flag (AP-BSV2-RIGOR-GATE-CODE, default off); needs the gate flag too.
_BSV2_ACCEPT_RIGOR_ENV = "AUTOPILOT_BSV2_ACCEPT_RIGOR"
_BSV2_MIN_SHARED_QIDS_ENV = "AUTOPILOT_BSV2_MIN_SHARED_QIDS"
_BSV2_MAX_ACCURACY_REGRESSION_ENV = "AUTOPILOT_BSV2_MAX_ACCURACY_REGRESSION"
_PLANNER_HINTS_ENABLED = os.environ.get("AUTOPILOT_PLANNER_HINTS", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_MUTATION_DIVERSITY_COVERAGE_STATE_KEY = "_mutation_diversity_coverage"


@dataclass
class SkipOutcome:
    """Structured residue for an action that did NOT execute an eval.

    Returned (in the eval-result slot of the ``(result, species)`` tuple) instead
    of a bare ``None`` so the main loop can treat a non-executing action as a
    first-class trial outcome: journal it, fingerprint it, count it, and feed the
    reason back to the planner / blacklist. Before this existed, the dispatcher's
    ``return None`` path silently dropped the only actionable signal — which let
    the planner re-sample an impossible action forever (the 2026-06 graph_router
    deadlock: 119 identical invalid ``structural_experiment`` dispatches, each
    rejected with "graph_router feature requires specialist_routing feature",
    none of it ever reaching the planner).

    status: "invalid"  — failed pre-execution validation (actionable; e.g. a
                          feature flag whose dependency is not enabled). Eligible
                          for signature blacklisting because the reason is stable.
            "skipped"  — dropped by a dispatcher guard (AP-9 scope, dirty-tree
                          fence, unknown type, handler no-op). Counted + halted on
                          runaway, but NOT auto-blacklisted (the coarse pattern
                          would over-match, e.g. blacklisting all numeric_trials).
    reason:  human/planner-readable explanation (the validator/guard message).
    """

    status: str
    reason: str
    action_type: str = ""
    bug_corrupted_by: str = ""
    bug_corrupted_reason: str = ""
    # AP-LH-DISTILL: harness_layer / trace_replay_precheck annotations for the journal row (None = flags off).
    lh_annotations: dict[str, Any] | None = None


@dataclass
class _ActionContext:
    """Dependency bundle passed to each action handler."""

    seeder: "Seeder"
    swarm: "NumericSwarm"
    forge: "PromptForge"
    lab: "StructuralLab"
    tower: "EvalTower"
    gate: SafetyGate
    archive: "ParetoArchive"
    journal: "ExperimentJournal"
    state: dict[str, Any]
    strategy_store: "StrategyStore | None" = None
    evo: "EvolutionManager | None" = None
    # 2026-05-23 Phase 5 — OrchestratorWatcher for exogenous-restart
    # detection. None = legacy behavior (no retry, no metadata propagation).
    # Phase 6/7 deployments construct one in autopilot.py main() and pass
    # it through dispatch_action → _action_seed_batch → Seeder.run_batch.
    watcher: Any | None = None
    # AP-LH-DISTILL: per-dispatch Life-Harness state (see _lh_prepare); None when both flags are off.
    lh: dict[str, Any] | None = None
    # W3: validated batched restart-class protocol context when capability row declares one.
    restart_protocol: dict[str, Any] | None = None
    # LOOP-82 B1-11: optional typed autopilot settings (when None, falls back to env).
    settings: "AutopilotSettings | None" = None
    # LOOP-78 B3-09: W4 sequential-gate helpers injected by autopilot.py (keys: SEQ_HOOK_NAMES).
    seq_hooks: Mapping[str, Callable[..., Any]] | None = None


# Names of the sequential-gate helpers autopilot.py injects via ``seq_hooks``.
SEQ_HOOK_NAMES = (
    "_seq_inputs_for_trial",
    "_quality_exclude_before_ts_from_state",
    "_seq_speed_cutoff_from_state",
    "_seq_prepare_cached_verdict",
    "_seq_attach_rate_era_witness",
)


# AP-LH-DISTILL action types that carry a harness-layer annotation / replay record.
_LH_SCOPE_ACTIONS = frozenset(
    {"prompt_mutation", "gepa_optimize", "code_mutation", "structural_experiment"}
)


def _lh_prepare(action: dict[str, Any], ctx: _ActionContext) -> dict[str, Any] | None:
    """Life-Harness distillation state for one dispatch. Pure + fail-open: never raises into the loop.

    Builds the diagnosis of the motivating failing traces, the ``harness_layer`` record (taxonomy flag) and the
    ``trace_replay_precheck`` record (replay flag). Only the handler decides to act on the replay record.
    """
    taxonomy = harness_layers.flag_on(harness_layers.LAYER_TAXONOMY_ENV)
    replay = harness_layers.flag_on(harness_layers.TRACE_REPLAY_PRECHECK_ENV)
    if not (taxonomy or replay) or action.get("type") not in _LH_SCOPE_ACTIONS:
        return None
    try:
        traces = harness_layers.motivating_failure_traces(ctx.state)
        diagnosis = harness_layers.diagnose_failure_traces(traces)
        annotations: dict[str, Any] = {}
        if taxonomy:
            annotations["harness_layer"] = harness_layers.build_layer_record(action, diagnosis)
        if replay:
            annotations["trace_replay_precheck"] = harness_layers.replay_precheck(action, traces)
        return {
            "taxonomy": taxonomy,
            "replay": replay,
            "diagnosis": diagnosis,
            "annotations": annotations,
        }
    except Exception as exc:  # noqa: BLE001 - annotation must never block a trial
        log.warning("AP-LH-DISTILL preparation failed (%s); proceeding unannotated", type(exc).__name__)
        return None


def _lh_replay_rejection(ctx: _ActionContext) -> dict[str, Any] | None:
    """The replay record when the pre-check proves the proposal would not have changed any motivating trace."""
    lh = ctx.lh
    if not lh or not lh.get("replay"):
        return None
    record = (lh.get("annotations") or {}).get("trace_replay_precheck")
    return record if harness_layers.replay_rejects(record) else None


def _lh_stamp(outcome: Any, ctx: _ActionContext) -> None:
    """Attach the annotations to the result's journal-bound details (or the skip row). Fail-open."""
    lh = ctx.lh
    if not lh or not lh.get("annotations"):
        return
    try:
        result = outcome[0] if isinstance(outcome, tuple) and outcome else None
        if isinstance(result, SkipOutcome):
            if result.lh_annotations is None:
                result.lh_annotations = json.loads(json.dumps(lh["annotations"]))
            return
        details = getattr(result, "details", None)
        if isinstance(details, dict):
            for key, value in lh["annotations"].items():
                details.setdefault(key, value)
    except Exception as exc:  # noqa: BLE001
        log.debug("AP-LH-DISTILL stamp skipped: %s", exc)


# -----------------------------------------------------------------------------
# Per-action handlers — one per action_type
# -----------------------------------------------------------------------------


def _format_strategy_hint(entry: Any) -> str:
    title = str(getattr(entry, "title", "") or "").strip()
    description = str(getattr(entry, "description", "") or "").strip()
    insight = (
        str(getattr(entry, "generalized_content", "") or "").strip()
        or str(getattr(entry, "insight", "") or "").strip()
    )
    source = getattr(entry, "source_trial_id", "")
    species = str(getattr(entry, "species", "") or "").strip() or "unknown"
    prefix = f"Trial #{source} ({species})"
    if title:
        prefix = f"{prefix} {title}:"
    elif description:
        prefix = f"{prefix} {description}:"
    else:
        prefix = f"{prefix}:"
    return f"- {prefix} {insight}".strip()


def _prompt_forge_convention_guardrails(
    ctx: _ActionContext,
    *,
    limit: int = 8,
) -> str | None:
    """Return PromptForge convention rows that should not depend on RRF rank.

    RRF retrieval is query-specific and can miss broad operator guardrails.
    Convention rows are already journal/quarantine aware through
    ``StrategyStore.retrieve_conventions()``, so use that store-owned selector
    and keep the whole path behind the same startup gate as other planner hints.
    """
    if not _PLANNER_HINTS_ENABLED or ctx.strategy_store is None:
        return None
    if not hasattr(ctx.strategy_store, "retrieve_conventions"):
        log.warning(
            "Skipping PromptForge convention guardrails: StrategyStore lacks retrieve_conventions()"
        )
        return None
    try:
        conventions = ctx.strategy_store.retrieve_conventions(
            species="prompt_forge",
            journal=ctx.journal,
            limit=limit,
        )
    except TypeError:
        log.warning(
            "Skipping PromptForge convention guardrails: StrategyStore "
            "retrieve_conventions() has an incompatible signature"
        )
        return None
    if not conventions:
        return None

    lines = "\n".join(_format_strategy_hint(convention) for convention in conventions)
    return (
        "## PromptForge Convention Guardrails\n"
        f"{lines}\n\n"
        "These are operator-audited constraints from the strategy store. Treat "
        "them as hard guidance for proposal generation; do not reinterpret them "
        "as positive evidence for unrelated mutations."
    )


def _mutation_diversity_coverage_pressure(
    action: dict[str, Any],
    ctx: _ActionContext,
    *,
    k: int = 8,
) -> str | None:
    if ctx.strategy_store is None:
        return None
    if not hasattr(ctx.strategy_store, "retrieve_for_journal"):
        return None

    target = action.get("file", "")
    mutation_type = action.get("mutation", "targeted_fix")
    description = action.get("description", "")
    query = f"{target} {mutation_type} {description}".strip()
    result = diversity_coverage_penalty(
        query,
        ctx.strategy_store,
        journal=ctx.journal,
        k=k,
        species="prompt_forge",
    )
    status = str(result.get("status") or "unknown")
    if status not in {"ok", "sparse"}:
        log.debug(
            "Skipping PromptForge diversity coverage pressure: %s",
            result.get("reason") or status,
        )
        return None

    ctx.state[_MUTATION_DIVERSITY_COVERAGE_STATE_KEY] = result

    density = float(result.get("density") or 0.0)
    negative_log_density = float(result.get("negative_log_density") or 0.0)
    lines = [
        "## Diversity Coverage Pressure (AP-35/AP-36 observe-only)",
        (
            f"- strategy_density: {density:.6f}; "
            f"negative_log_density: {negative_log_density:.3f}; "
            f"nearby_strategy_count: {int(result.get('similar_count') or 0)}"
        ),
        (
            "- Use this as proposal-shaping pressure only: higher "
            "negative_log_density means this mutation target is under-covered "
            "in strategy memory. It is not an acceptance score or quality gate."
        ),
    ]
    if status == "sparse":
        lines.append("- No nearby folded strategy-memory entries were found for this target.")

    matches = result.get("top_matches")
    if isinstance(matches, list) and matches:
        lines.append("- Nearby strategy-memory entries:")
        for match in matches[:3]:
            if not isinstance(match, dict):
                continue
            source = match.get("source_trial_id")
            species = str(match.get("species") or "unknown")
            score = float(match.get("similarity_score") or 0.0)
            summary = str(match.get("description") or match.get("insight") or "").strip()
            if len(summary) > 160:
                summary = f"{summary[:157]}..."
            source_text = f"Trial #{source}" if source not in (None, "") else "strategy"
            lines.append(f"  - {source_text} ({species}) score={score:.6f}: {summary}")

    return "\n".join(lines)


def _discard_mutation_diversity_coverage(ctx: _ActionContext) -> None:
    ctx.state.pop(_MUTATION_DIVERSITY_COVERAGE_STATE_KEY, None)


def _record_mutation_diversity_coverage(
    eval_result: EvalResult,
    ctx: _ActionContext,
    *,
    artifact_kind: str,
    target: str,
    mutation_type: str,
    decision: str,
) -> None:
    coverage = ctx.state.pop(_MUTATION_DIVERSITY_COVERAGE_STATE_KEY, None)
    if not isinstance(coverage, dict):
        return

    payload = {
        "schema_version": "mutation_diversity_coverage.v1",
        "artifact_kind": artifact_kind,
        "target": target,
        "mutation_type": mutation_type,
        "decision": decision,
        "acceptance_effect": "none_observe_only",
        "status": coverage.get("status"),
        "reason": coverage.get("reason"),
        "query_text": coverage.get("query_text"),
        "density": coverage.get("density"),
        "negative_log_density": coverage.get("negative_log_density"),
        "penalty": coverage.get("penalty"),
        "similar_count": coverage.get("similar_count"),
        "top_matches": list(coverage.get("top_matches") or [])[:3],
        "interpretation": coverage.get("interpretation"),
    }
    eval_result.details["mutation_diversity_coverage"] = payload


def _seed_batch_strategy_hints(
    action: dict[str, Any],
    ctx: _ActionContext,
    *,
    k: int = 5,
) -> str | None:
    if not _PLANNER_HINTS_ENABLED or ctx.strategy_store is None:
        return None
    if not hasattr(ctx.strategy_store, "retrieve_for_journal"):
        log.warning(
            "Skipping seed_batch strategy hints: StrategyStore lacks "
            "journal-aware retrieve_for_journal()"
        )
        return None

    suites = action.get("suites") or []
    if isinstance(suites, list):
        suite_text = " ".join(str(suite) for suite in suites)
    else:
        suite_text = str(suites)
    query = f"seed_batch seeder {suite_text} n_questions={action.get('n_questions', '')}"
    try:
        strategies = ctx.strategy_store.retrieve_for_journal(
            query,
            journal=ctx.journal,
            k=k,
            species="seeder",
        )
    except TypeError:
        log.warning(
            "Skipping seed_batch strategy hints: StrategyStore "
            "retrieve_for_journal() does not support species filtering"
        )
        return None
    if not strategies:
        return None
    lines = "\n".join(_format_strategy_hint(strategy) for strategy in strategies)
    return (
        "AutoPilot planner hints for this seed batch:\n"
        f"{lines}\n\n"
        "Use these hints as operator guidance about what to sample, avoid, or "
        "watch for. Do not treat them as answer keys."
    )


def _planner_convention_bindings(
    ctx: _ActionContext,
    *,
    species: str,
) -> set[str]:
    """Return live audited convention bindings for a planner species.

    Operator-seeded convention rows carry explicit ``bind_identifiers`` after
    the identifier audit. Hard guards should use those identifiers only, not
    free-text descriptions, so future/context notes cannot disable live levers.
    """
    if not _PLANNER_HINTS_ENABLED or ctx.strategy_store is None:
        return set()
    if not hasattr(ctx.strategy_store, "retrieve_conventions"):
        log.warning(
            "Skipping %s convention bindings: StrategyStore lacks retrieve_conventions()",
            species,
        )
        return set()
    try:
        conventions = ctx.strategy_store.retrieve_conventions(
            species=species,
            journal=ctx.journal,
        )
    except TypeError:
        log.warning(
            "Skipping %s convention bindings: StrategyStore "
            "retrieve_conventions() has an incompatible signature",
            species,
        )
        return set()

    bindings: set[str] = set()
    for entry in conventions:
        metadata = getattr(entry, "metadata", {}) or {}
        if not isinstance(metadata, dict):
            continue
        if str(metadata.get("bind_status", "")).strip().lower() != "live":
            continue
        raw_identifiers = metadata.get("bind_identifiers", [])
        if not isinstance(raw_identifiers, list):
            continue
        bindings.update(
            str(identifier).strip() for identifier in raw_identifiers if str(identifier).strip()
        )
    return bindings


def _action_seed_batch(action: dict[str, Any], ctx: _ActionContext):
    requested_n = int(action.get("n_questions", 10))
    suites = action.get("suites")

    # 2026-05-22: adaptive batch size — scale requested_n down to what
    # recent batch wall-clock suggests will fit within
    # SEEDING_BATCH_BUDGET_S (default 900s). Without this, the autopilot
    # asks for 10 questions every time and a 240s/question rate gives
    # ~40-min batches that crowd out other trials.
    try:
        from seeding_telemetry import (
            adaptive_batch_size as _adaptive_n,
            record_batch_duration as _record_batch,
        )

        adapted_n, reason = _adaptive_n(requested_n)
        if adapted_n != requested_n:
            log.warning(
                "[adaptive-batch] scaling seed_batch from %d → %d (%s)",
                requested_n,
                adapted_n,
                reason,
            )
        else:
            log.info("[adaptive-batch] keeping seed_batch n=%d (%s)", requested_n, reason)
        n = adapted_n
    except Exception as exc:
        log.warning(
            "[adaptive-batch] telemetry import failed (%s) — using requested n=%d", exc, requested_n
        )
        n = requested_n
        _record_batch = None  # type: ignore[assignment]

    import time as _time

    _batch_start = _time.perf_counter()
    # 2026-05-23 Phase 4: pass the watcher (if ctx supplies one) so the
    # seeder's per-role calls can detect exogenous service reloads. Phase 5
    # wires the watcher into ctx; for now ctx.watcher may be None (backward
    # compatible — Seeder.run_batch's watcher kwarg defaults to None).
    run_kwargs = {
        "n_questions": n,
        "suites": suites,
        "watcher": getattr(ctx, "watcher", None),
    }
    strategy_hints = _seed_batch_strategy_hints(action, ctx)
    if strategy_hints:
        log.info(
            "Seed-batch StrategyStore hints available for planner context; "
            "not injecting them into sampled question prompts."
        )
    seeder_result = ctx.seeder.run_batch(**run_kwargs)
    _batch_elapsed = _time.perf_counter() - _batch_start

    # Record duration so the next batch can adapt
    if _record_batch is not None:
        try:
            _record_batch(n, _batch_elapsed)
            log.info(
                "[adaptive-batch] recorded duration: %dq in %.0fs (%.0fs/q)",
                n,
                _batch_elapsed,
                _batch_elapsed / max(n, 1),
            )
        except Exception:
            pass

    # After seeding, run T0 eval
    eval_result = ctx.tower.hybrid_eval()

    # 2026-05-23 Phase 4 — merge seeding-phase exogenous-restart metadata
    # into the trial-level EvalResult. The seed phase happens BEFORE
    # tower.hybrid_eval; if a reload corrupted the seed phase but the
    # later eval came up clean, the EvalResult would (without this merge)
    # look entirely sound and the trial would not be tagged. Per the
    # handoff Section 5.4: aggregate counters via additive merge,
    # concatenate the per-question id list and marker log.
    if seeder_result is not None:
        eval_result.n_exogenous_recovered += seeder_result.n_exogenous_recovered
        eval_result.n_exogenous_unrecovered += seeder_result.n_exogenous_unrecovered
        eval_result.n_external_restart += seeder_result.n_external_restart
        # Avoid double-counting question ids if the eval phase also tagged
        # the same id (different question pool, but defensive).
        existing_ids = set(eval_result.exogenous_question_ids)
        for qid in seeder_result.exogenous_question_ids:
            if qid not in existing_ids:
                eval_result.exogenous_question_ids.append(qid)
                existing_ids.add(qid)
        eval_result.exogenous_marker_log.extend(seeder_result.exogenous_marker_log)

    return eval_result, "seeder"


def _resolve_restart_protocol_overrides(
    *,
    action: dict[str, Any],
    explicit_params: dict[str, Any],
    capability_row: dict[str, Any],
    role: str,
) -> tuple[dict[str, str], dict[str, Any], list[str]]:
    """Build (env_overrides, registry_overrides, errors) for a batched restart trial."""
    env_overrides = {
        str(k): str(v) for k, v in (action.get("env_overrides") or {}).items()
    }
    registry_overrides = dict(action.get("registry_overrides") or {})
    errors: list[str] = []

    if explicit_params:
        try:
            from config_applicator import (
                _ap3_role_restart_groups,
                normalize_ap3_role_restart_params,
            )
        except ImportError:
            from scripts.autopilot.config_applicator import (
                _ap3_role_restart_groups,
                normalize_ap3_role_restart_params,
            )

        role_restart_params = {
            k: v
            for k, v in explicit_params.items()
            if k.startswith("role_restart.")
        }
        other_params = {
            k: v
            for k, v in explicit_params.items()
            if not k.startswith("role_restart.")
        }
        if role_restart_params:
            normalized = normalize_ap3_role_restart_params(role_restart_params)
            groups, group_errors = _ap3_role_restart_groups(normalized)
            errors.extend(group_errors)
            for grp_role, grp_overrides in groups.items():
                if grp_role != role:
                    errors.append(
                        f"role mismatch: params target {grp_role!r} but restart role is {role!r}"
                    )
                else:
                    registry_overrides.update(grp_overrides)

        kind = str(capability_row.get("kind") or "")
        cap_surface = str(capability_row.get("surface") or "")
        for key, value in other_params.items():
            if kind == "env":
                env_name = cap_surface if cap_surface and not cap_surface.startswith("orchestration/") else str(key)
                env_overrides[env_name] = str(value)
            elif "." in str(key):
                registry_overrides[str(key)] = value
            elif cap_surface and "<role>" in cap_surface and ":" in cap_surface:
                path_part = cap_surface.split(":", 1)[1].replace("<role>", role)
                if "," in path_part:
                    path_part = path_part.split(",", 1)[0]
                registry_overrides[path_part] = value
            else:
                env_overrides[str(key)] = str(value)
    return env_overrides, registry_overrides, errors


def _execute_batched_restart_numeric_trial(
    *,
    action: dict[str, Any],
    ctx: _ActionContext,
    surface: str,
    explicit_params: dict[str, Any],
    restart_proto: dict[str, Any],
) -> tuple[EvalResult | SkipOutcome | None, str]:
    """Run one restart -> N trials -> restore via config_applicator."""
    try:
        from config_applicator import execute_batched_restart_protocol
    except ImportError:
        from scripts.autopilot.config_applicator import execute_batched_restart_protocol

    cap_row = restart_proto["capability_row"]
    role = restart_proto["role"]
    affected_roles = restart_proto["affected_roles"]
    smoke_check = restart_proto["smoke_check"]
    n_trials = restart_proto["n_trials"]
    restore_after_batch = restart_proto["restore_after_batch"]

    env_overrides, registry_overrides, override_errors = _resolve_restart_protocol_overrides(
        action=action,
        explicit_params=explicit_params,
        capability_row=cap_row,
        role=role,
    )
    if override_errors:
        return (
            SkipOutcome("invalid", "; ".join(override_errors), "numeric_trial"),
            "numeric_swarm",
        )

    kwargs: dict[str, Any] = {
        "role": role,
        "affected_roles": affected_roles,
        "smoke_check": smoke_check,
        "trial_runner": lambda _idx: ctx.tower.hybrid_eval(),
        "n_trials": n_trials,
        "capability_row": cap_row,
        "env_overrides": env_overrides,
        "registry_overrides": registry_overrides,
        "restore_after_batch": restore_after_batch,
        "journal": ctx.journal,
        "trial_id": ctx.state.get("trial_counter"),
        "pause_dispatch": restart_proto.get("pause_dispatch"),
        "autopilot_state_path": restart_proto.get("autopilot_state_path"),
        "dispatch_pause_grace_s": restart_proto.get("dispatch_pause_grace_s", 0.0),
        "reload_runner": restart_proto.get("reload_runner"),
        "wait_for_health_fn": restart_proto.get("wait_for_health_fn"),
    }
    if restart_proto.get("registry_path") is not None:
        kwargs["registry_path"] = restart_proto["registry_path"]

    batch_result = execute_batched_restart_protocol(**kwargs)
    ctx.state["_last_batched_restart_result"] = batch_result
    if batch_result.get("status") != "ok" and not batch_result.get("trial_results"):
        return (
            SkipOutcome(
                "skipped",
                str(batch_result.get("error") or "batched restart protocol failed"),
                "numeric_trial",
            ),
            "numeric_swarm",
        )

    trial_results = [
        res for res in (batch_result.get("trial_results") or []) if res is not None
    ]
    if not trial_results:
        return (
            SkipOutcome(
                "skipped",
                str(batch_result.get("error") or "batched restart returned no trial results"),
                "numeric_trial",
            ),
            "numeric_swarm",
        )
    representative = trial_results[-1]
    if hasattr(representative, "details") and isinstance(representative.details, dict):
        representative.details.setdefault("numeric_trial_applied_params", dict(explicit_params))
        representative.details["batched_restart_protocol"] = {
            "capability_id": cap_row.get("id"),
            "role": role,
            "affected_roles": list(affected_roles),
            "restarts_count": batch_result.get("restarts_count"),
            "trials_requested": batch_result.get("trials_requested"),
            "trials_completed": batch_result.get("trials_completed"),
            "restored": batch_result.get("restored"),
            "status": batch_result.get("status"),
        }
    action["params"] = dict(explicit_params)
    return representative, "numeric_swarm"


# Wave D1: zero text-ROI / non-reversible surfaces, suppressed unconditionally.
DEAD_NUMERIC_SURFACES = frozenset(
    {"kv_compaction", "spec_decode_role_restart", "pdf_lighton", "lighton_concurrency"}
)
# Wave D1: high-leverage v13.1 surfaces the planner should prefer.
HIGH_ROI_NUMERIC_SURFACES = (
    "escalation",
    "memrl_retrieval",
    "think_harder",
    "chat_pipeline",
    "repl_executor",
)


def high_roi_numeric_surfaces(available: Any) -> list[str]:
    """Priority-ordered high-ROI surfaces, minus dead ones, restricted to ``available``."""
    avail = set(available) - DEAD_NUMERIC_SURFACES
    ordered = [x for x in HIGH_ROI_NUMERIC_SURFACES if x in avail]
    return ordered + sorted(avail - set(ordered))


def _action_numeric_trial(action: dict[str, Any], ctx: _ActionContext):
    ctx.state.pop(PLANNER_NUMERIC_STATE_KEY, None)  # AP-67: never inherit an aborted trial's marker
    surface = action.get("surface", "memrl_retrieval")
    explicit_params = _normalize_numeric_trial_params(surface, action.get("params", {}) or {})
    suppressed_surfaces = _planner_convention_bindings(ctx, species="numeric_swarm")
    suppressed_surfaces.update(suppressed_numeric_surfaces())
    suppressed_surfaces.update(DEAD_NUMERIC_SURFACES)
    if surface in suppressed_surfaces:
        return (
            SkipOutcome(
                "invalid",
                f"planner convention suppresses numeric surface: {surface}",
                "numeric_trial",
            ),
            "numeric_swarm",
        )

    # A staged candidate must survive T2/T3 replays and be exactly reversible
    # on rejection.  KV compaction mutates request-local cache state, while the
    # AP-3 role-restart surface does not yet expose a production-grade inverse;
    # neither may enter the binding promotion path.
    if surface in DEAD_NUMERIC_SURFACES:
        return (
            SkipOutcome(
                "skipped",
                f"staged multi-tier policy requires a reversible surface: {surface}",
                "numeric_trial",
            ),
            "numeric_swarm",
        )

    if explicit_params:
        restart_proto = ctx.restart_protocol if isinstance(ctx.restart_protocol, dict) else None
        if restart_proto is not None:
            return _execute_batched_restart_numeric_trial(
                action=action,
                ctx=ctx,
                surface=surface,
                explicit_params=explicit_params,
                restart_proto=restart_proto,
            )
        preimage = (
            _capture_param_preimage(explicit_params)
            if _multitier_runtime_enabled(ctx.settings)
            else None
        )
        if preimage is not None and preimage.get("status") != "ok":
            return (
                SkipOutcome(
                    "skipped",
                    f"exact numeric restore preimage unavailable: {preimage}",
                    "numeric_trial",
                ),
                "numeric_swarm",
            )
        tell_preimage = None
        tell_baseline_params = None
        if planner_numeric_tell_enabled():
            tell_baseline_params = action.get("baseline_params")
            tell_preimage = action.get("preimage")
            if tell_preimage is None and tell_baseline_params is None:
                try:
                    from species.numeric_swarm import SURFACES
                except ImportError:  # pragma: no cover
                    from scripts.autopilot.species.numeric_swarm import SURFACES
                surface_specs = SURFACES.get(surface, [])
                if len(surface_specs) > len(explicit_params):
                    try:
                        tell_preimage = _capture_param_preimage(
                            {spec.name: 0 for spec in surface_specs}
                        )
                    except Exception as exc:  # noqa: BLE001 - fail closed at tell time, never break eval
                        tell_preimage = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
        # Apply explicit params
        apply_result = _apply_params(explicit_params)
        if _numeric_apply_no_changes(apply_result):
            return (
                _numeric_no_change_skip(surface=surface, params=explicit_params),
                "numeric_swarm",
            )
        if apply_result.get("status") == "error":
            log.warning(
                "Skipping numeric trial eval; explicit params were not applied: %s",
                apply_result.get("errors") or apply_result,
            )
            return (
                _numeric_apply_error_skip(
                    surface=surface,
                    params=explicit_params,
                    apply_result=apply_result,
                ),
                "numeric_swarm",
            )
        action["params"] = dict(explicit_params)
        if preimage is not None:
            action["_multitier_restore_preimage"] = preimage
        if planner_numeric_tell_enabled():
            # AP-67: remember this applied planner trial so its outcome can reach the sampler.
            marker_payload: dict[str, Any] = {
                "surface": surface,
                "params": dict(explicit_params),
            }
            if tell_preimage is not None:
                marker_payload["preimage"] = tell_preimage
            if tell_baseline_params is not None:
                marker_payload["baseline_params"] = dict(tell_baseline_params)
            ctx.state[PLANNER_NUMERIC_STATE_KEY] = marker_payload
    else:
        # Let Optuna suggest
        trial = ctx.swarm.suggest_trial(surface)
        try:
            preimage = (
                _capture_param_preimage(dict(trial["params"]))
                if _multitier_runtime_enabled(ctx.settings)
                else None
            )
        except Exception as exc:
            ctx.swarm.mark_failed(surface, trial["trial_number"],
                                  f"preimage exception: {type(exc).__name__}")
            raise
        if preimage is not None and preimage.get("status") != "ok":
            reason = f"exact numeric restore preimage unavailable: {preimage}"
            ctx.swarm.mark_failed(surface, trial["trial_number"], reason)
            return SkipOutcome("skipped", reason, "numeric_trial"), "numeric_swarm"
        try:
            apply_result = _apply_params(trial["params"])
        except Exception as exc:
            if isinstance(exc, MemoryError):
                ctx.swarm.report_infeasible(surface, trial["trial_number"],
                                             outcome_class="preflight", reason="MemoryError")
            else:
                ctx.swarm.mark_failed(surface, trial["trial_number"],
                                      f"apply exception: {type(exc).__name__}")
            raise
        if _numeric_apply_no_changes(apply_result):
            reason = "suggested params produced no live config changes"
            ctx.swarm.mark_failed(surface, trial["trial_number"], reason)
            return (
                _numeric_no_change_skip(surface=surface, params=dict(trial["params"])),
                "numeric_swarm",
            )
        if apply_result.get("status") == "error":
            reason = "; ".join(apply_result.get("errors", [])) or str(apply_result)
            # Only the applicator's explicit validation/unknown-parameter paths
            # establish invalid configuration. An arbitrary hot-swap or restart
            # error can be an unavailable endpoint, not evidence about the config.
            invalid = bool(apply_result.get("unknown_params")) or any(
                str(e).startswith(("unknown_params:", "review_plane:", "placement_policy:", "role_restart:"))
                for e in apply_result.get("errors", [])
            ) and not any(k in apply_result for k in ("hot_swap_result", "env_result", "role_restart_result", "kv_compact_result"))
            if invalid:
                ctx.swarm.report_infeasible(surface, trial["trial_number"],
                                             outcome_class="preflight", reason=reason)
            else:
                ctx.swarm.mark_failed(surface, trial["trial_number"], reason)
            log.warning(
                "Skipping numeric trial eval; suggested params were not applied: %s",
                reason,
            )
            return (
                _numeric_apply_error_skip(
                    surface=surface,
                    params=dict(trial["params"]),
                    apply_result=apply_result,
                ),
                "numeric_swarm",
            )
        action["params"] = dict(trial["params"])
        if preimage is not None:
            action["_multitier_restore_preimage"] = preimage
        ctx.state["_current_optuna_trial"] = {
            "surface": surface,
            "trial_number": trial["trial_number"],
        }

    try:
        eval_result = ctx.tower.hybrid_eval()
    except Exception as exc:
        trial_info = ctx.state.pop("_current_optuna_trial", None)
        if trial_info:
            if isinstance(exc, MemoryError):
                ctx.swarm.report_infeasible(trial_info["surface"], trial_info["trial_number"],
                                            outcome_class="runtime", reason="MemoryError")
            else:
                ctx.swarm.mark_failed(trial_info["surface"], trial_info["trial_number"],
                                      f"evaluation exception: {type(exc).__name__}")
        raise
    if eval_result:
        eval_result.details.setdefault("numeric_trial_applied_params", dict(action.get("params") or {}))
    elif "_current_optuna_trial" in ctx.state:
        trial_info = ctx.state.pop("_current_optuna_trial")
        ctx.swarm.mark_failed(trial_info["surface"], trial_info["trial_number"], "evaluation returned no result")
    # Sampler completion belongs after the actual main-loop safety verdict.
    return eval_result, "numeric_swarm"


PLANNER_NUMERIC_TELL_ENV = "AUTOPILOT_PLANNER_NUMERIC_TELL"
PLANNER_NUMERIC_STATE_KEY = "_current_planner_numeric_trial"


def planner_numeric_tell_enabled() -> bool:
    """AP-67: feed completed planner-authored numeric trials to the sampler (default off)."""
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(PLANNER_NUMERIC_TELL_ENV, "")
    except Exception:
        raw = os.environ.get(PLANNER_NUMERIC_TELL_ENV, "")
    return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


def run_numeric_gate_check(state: dict[str, Any], gate: Any, result: Any, **kwargs: Any) -> tuple[Any, Any]:
    if "_current_optuna_trial" in state or PLANNER_NUMERIC_STATE_KEY in state:
        return gate.check_with_constraint_observation(result, **kwargs)
    return gate.check(result, **kwargs), None


def finalize_numeric_trial(state: dict[str, Any], swarm: Any, result: Any,
                           verdict: Any, gate: Any, *, excluded: bool = False,
                           observation: Any = None) -> None:
    """Finish a sampled numeric trial using the actual evaluation and gate verdict."""
    t = state.pop("_current_optuna_trial", None)
    if not t:
        _finalize_planner_numeric_trial(state, swarm, result, verdict,
                                        excluded=excluded, observation=observation)
        return
    surface, number = t["surface"], t["trial_number"]
    if excluded or getattr(result, "infra_failed_count", 0) or getattr(result, "scoring_failed_count", 0):
        swarm.mark_failed(surface, number, "evaluation excluded or infrastructure/scoring failure")
        return
    try:
        if getattr(result, "quality_measured", None) is not True:
            raise UnmeasuredObjectiveError("quality measurement is not explicitly qualified")
        details = getattr(result, "details", None)
        if not isinstance(details, dict):
            raise UnmeasuredObjectiveError("native objective provenance missing")
        cost_count = details.get("cost_tier_observed_count")
        reliability_count = details.get("reliability_observed_count")
        if (type(cost_count) is not int or cost_count <= 0
                or type(reliability_count) is not int or reliability_count <= 0
                or cost_count > reliability_count):
            raise UnmeasuredObjectiveError("native cost/reliability evidence unavailable")
        objectives = objectives_from(result)
        if not all(math.isfinite(value) for value in objectives):
            raise UnmeasuredObjectiveError("dominance axis is non-finite")
    except UnmeasuredObjectiveError:
        # Task-failed counts include ordinary model/agent failures and do not
        # establish that this configuration broke the evaluator.
        swarm.mark_failed(surface, number, "objective unavailable or provenance unqualified")
        return
    except Exception as exc:
        swarm.mark_failed(surface, number, f"objective construction exception: {type(exc).__name__}")
        raise
    if getattr(verdict, "retry_not_revert", False):
        swarm.mark_failed(surface, number, "gate requested retry: untrustworthy evidence")
        return
    if verdict:
        swarm.report_result(surface, number, objectives,
                            cost_tier_observed_count=cost_count,
                            reliability_observed_count=reliability_count)
        return
    overages = observation
    if not overages or any(cap <= 0 or overage <= 0 for _, overage, cap in overages):
        swarm.mark_failed(surface, number, "gate violation has no structured overage/cap")
        return
    normalized = [overage / cap for _, overage, cap in overages]
    if not all(math.isfinite(value) for value in normalized):
        swarm.mark_failed(surface, number, "gate overage cannot be represented finitely")
        return
    swarm.report_result(surface, number, objectives,
                        normalized_overages=normalized,
                        overage_cap_pairs=overages, outcome_class="slo_miss",
                        cost_tier_observed_count=cost_count,
                        reliability_observed_count=reliability_count)


def _finalize_planner_numeric_trial(state: dict[str, Any], swarm: Any, result: Any,
                                    verdict: Any, *, excluded: bool = False,
                                    observation: Any = None) -> None:
    """AP-67: record a COMPLETED planner-authored numeric trial into the surface study.

    Bound to the result by value: the marker's params must equal the params the action stamped
    on this result, so a stale marker (an aborted trial) can never be told against another
    trial's outcome. Excluded / unqualified / retry / unrepresentable outcomes are dropped, not
    injected as failures. Never raises into the loop.
    """
    marker = state.pop(PLANNER_NUMERIC_STATE_KEY, None)
    if not marker:
        return
    try:
        details = getattr(result, "details", None)
        if not isinstance(details, dict) or details.get("numeric_trial_applied_params") != marker.get("params"):
            return
        if excluded or getattr(result, "infra_failed_count", 0) or getattr(result, "scoring_failed_count", 0):
            return
        if getattr(result, "quality_measured", None) is not True:
            return
        cost_count = details.get("cost_tier_observed_count")
        reliability_count = details.get("reliability_observed_count")
        if (type(cost_count) is not int or cost_count <= 0
                or type(reliability_count) is not int or reliability_count <= 0
                or cost_count > reliability_count):
            return
        objectives = objectives_from(result)
        if not all(math.isfinite(value) for value in objectives):
            return
        if getattr(verdict, "retry_not_revert", False):
            return
        kwargs: dict[str, Any] = {
            "cost_tier_observed_count": cost_count,
            "reliability_observed_count": reliability_count,
        }
        if not verdict:
            overages = observation
            if not overages or any(cap <= 0 or overage <= 0 for _, overage, cap in overages):
                return
            normalized = [overage / cap for _, overage, cap in overages]
            if not all(math.isfinite(value) for value in normalized):
                return
            kwargs.update(normalized_overages=normalized, overage_cap_pairs=overages,
                          outcome_class="slo_miss")
        if marker.get("preimage") is not None:
            kwargs["preimage"] = marker["preimage"]
        if marker.get("baseline_params") is not None:
            kwargs["baseline_params"] = marker["baseline_params"]
        outcome = swarm.record_planner_trial(marker["surface"], dict(marker["params"]),
                                             objectives, **kwargs)
        details["planner_numeric_tell"] = dict(outcome)
        if outcome.get("status") != "recorded":
            log.info("Planner numeric trial not told to the sampler: %s", outcome.get("reason"))
    except Exception as exc:  # noqa: BLE001 - sampler feedback must never lose the trial
        log.warning("Planner numeric trial feedback failed: %s", type(exc).__name__)


def _verdict_detail(verdict: Any) -> str:
    violations = getattr(verdict, "violations", None) or []
    return "; ".join(str(v) for v in violations)[:500]


def _ledger_journal_dir(ctx: _ActionContext) -> Path | None:
    journal_dir = getattr(ctx.journal, "journal_dir", None)
    return Path(journal_dir) if isinstance(journal_dir, (str, Path)) else None


def _stash_prompt_interference(ctx: _ActionContext, mutation: Any) -> None:
    """MHS-15: carry the lint findings to the journal row (warn-only; fails open)."""
    try:
        warnings = [
            str(w)
            for w in (getattr(mutation, "safety_warnings", None) or [])
            if str(w).startswith("interference:")
        ]
        if warnings:
            ctx.state[PROMPT_LINT_STATE_KEY] = warnings
        else:
            ctx.state.pop(PROMPT_LINT_STATE_KEY, None)
    except Exception:  # noqa: BLE001
        pass


def _record_rejected_mutation(
    ctx: _ActionContext,
    *,
    mutation: Any,
    target: str,
    mutation_type: str,
    artifact_kind: str,
    rejecting_gate: str,
    eval_result: Any,
    description: str = "",
    gate_detail: str = "",
) -> None:
    """AP-53: harness-written rejection record. Fails open; never changes the trial."""
    try:
        journal_dir = _ledger_journal_dir(ctx)
        if journal_dir is None:
            return
        baseline_per_suite: dict[str, Any] | None = None
        tier = getattr(eval_result, "tier", None) if eval_result is not None else None
        baseline = getattr(ctx.gate, "baseline", None)
        if eval_result is not None and baseline is not None and hasattr(baseline, "pin_tier"):
            try:
                pin = baseline.pin_tier(int(tier or 0), register=False)
                baseline_per_suite = dict(getattr(pin, "per_suite_quality", None) or {})
            except Exception:  # noqa: BLE001 - deltas are optional context
                baseline_per_suite = None
        next_trial = getattr(ctx.journal, "next_trial_id", None)
        trial_id = ctx.state.get("trial_counter")
        if not isinstance(trial_id, int) and callable(next_trial):
            trial_id = next_trial()
        record = rejected_mutation_ledger.build_record(
            target=target,
            mutation_type=mutation_type,
            artifact_kind=artifact_kind,
            rejecting_gate=rejecting_gate,
            original_content=str(getattr(mutation, "original_content", "") or ""),
            mutated_content=str(getattr(mutation, "mutated_content", "") or ""),
            description=description,
            gate_detail=gate_detail,
            safety_warnings=getattr(mutation, "safety_warnings", None),
            per_suite_quality=(
                getattr(eval_result, "per_suite_quality", None) if eval_result is not None else None
            ),
            baseline_per_suite_quality=baseline_per_suite,
            quality=getattr(eval_result, "quality", None) if eval_result is not None else None,
            tier=tier if isinstance(tier, int) else None,
            trial_id=trial_id if isinstance(trial_id, int) else None,
        )
        rejected_mutation_ledger.append_record(journal_dir, record)
    except Exception as exc:  # noqa: BLE001
        log.warning("AP-53 rejected-mutation record failed: %s", exc)


def _record_accepted_warrant_telemetry(action: dict[str, Any], ctx: _ActionContext,
                                       result: EvalResult) -> None:
    """Observe explicit trial citations after acceptance; never decide the gate."""
    import re

    payload = {"schema": "accepted_warrant_telemetry.v1", "acceptance_effect": "none",
               "acceptance_boundary": "action_local_retained",
               "citation_syntax": "Trial #<id> in action.description",
               "scan_limit_chars": 8192, "scanned_chars": 0, "scan_truncated": False,
               "explicit_citation_found": None, "cites_observed_failure": None,
               "cited_trial_ids": [], "verified_failure_trial_ids": [], "status": "unknown"}
    try:
        description = action.get("description")
        if isinstance(description, str):
            # A bounded scan is honest about truncation; unrecognized syntax is not
            # evidence that no failure was cited in natural language.
            bounded = description[:payload["scan_limit_chars"]]
            payload["scanned_chars"] = len(bounded)
            payload["scan_truncated"] = len(description) > len(bounded)
            ids = sorted({int(x) for x in re.findall(r"\btrial\s*#\s*(\d+)\b", bounded, re.I)})
            payload["cited_trial_ids"] = ids
            payload["explicit_citation_found"] = bool(ids)
            payload["status"] = "scan_truncated" if len(description) > len(bounded) else "no_supported_citation"
            if ids:
                from experiment_journal import has_negative_evidence, is_learning_eligible
                entries = ctx.journal.entries_with_supersessions()
                by_id = {e.trial_id: e for e in entries if e.trial_id in ids}
                verified = sorted(i for i, e in by_id.items()
                                  if is_learning_eligible(e) and has_negative_evidence(e))
                payload["verified_failure_trial_ids"] = verified
                if verified:
                    payload["cites_observed_failure"] = True
                    payload["status"] = "verified"
                elif len(by_id) == len(ids) and all(is_learning_eligible(e) for e in by_id.values()):
                    payload["cites_observed_failure"] = False
                    payload["status"] = "resolved_no_failure"
                elif len(by_id) == len(ids):
                    payload["status"] = "unresolved_ineligible"
                else:
                    payload["status"] = "unresolved"
        result.details["accepted_warrant_telemetry"] = payload
    except Exception as exc:  # observation must never alter an acceptance
        log.warning("Warrant telemetry unavailable: %s", type(exc).__name__)
        try:
            payload["status"] = "unavailable"
            result.details["accepted_warrant_telemetry"] = payload
        except Exception:  # noqa: BLE001 - never turn telemetry failure into rejection
            pass


def _build_mutation_context(
    action: dict[str, Any],
    ctx: _ActionContext,
) -> tuple[str, dict | None]:
    """Shared failure-context + per-suite-quality assembly used by mutation handlers."""
    _discard_mutation_diversity_coverage(ctx)

    target = action.get("file", "")
    mutation_type = action.get("mutation", "targeted_fix")
    description = action.get("description", "")

    # Gather failure context from recent journal entries (AP-1)
    recent_failures = ctx.journal.recent_failures(species="prompt_forge", n=5)
    failure_context = "\n\n".join(
        f"Trial #{f.trial_id} ({f.action_type}):\n{ctx.journal.failure_analysis_for_prompt(f)}"
        for f in recent_failures
    )

    # B5: Cross-species fertilization — prepend insights from all species
    cross_insights = ctx.journal.insights_text(n=5)
    if cross_insights and cross_insights != "(no insights yet)":
        failure_context = f"## Cross-Species Insights\n{cross_insights}\n\n" + failure_context

    # B1: Strategy store retrieval — add past strategy insights
    if ctx.strategy_store is not None:
        query = f"{target} {mutation_type} {description}"
        if hasattr(ctx.strategy_store, "retrieve_for_journal"):
            strategies = ctx.strategy_store.retrieve_for_journal(
                query,
                journal=ctx.journal,
                k=3,
            )
        else:
            log.warning(
                "Skipping strategy retrieval: StrategyStore lacks journal-aware "
                "retrieve_for_journal()"
            )
            strategies = []
        if strategies:
            strategy_lines = "\n".join(
                f"- Trial #{s.source_trial_id} ({s.species}): {s.description} → {s.insight}"
                for s in strategies
            )
            failure_context = f"## Past Strategy Insights\n{strategy_lines}\n\n" + failure_context

        diversity_pressure = _mutation_diversity_coverage_pressure(action, ctx)
        if diversity_pressure:
            failure_context = f"{diversity_pressure}\n\n{failure_context}"

        convention_guardrails = _prompt_forge_convention_guardrails(ctx)
        if convention_guardrails:
            failure_context = f"{convention_guardrails}\n\n{failure_context}"

    # MH-11: Prefer structured trace IR when available. This is diagnostic
    # context only; mutation acceptance still uses the existing gates.
    critic_trace_ir_prompt = str(ctx.state.get("critic_trace_ir_prompt") or "").strip()
    if not critic_trace_ir_prompt and ctx.tower is not None:
        ir_formatter = getattr(ctx.tower, "format_critic_trace_ir", None)
        if callable(ir_formatter):
            try:
                critic_trace_ir_prompt = ir_formatter(ctx.state.get("critic_trace_ir"))
            except Exception as exc:  # trace feedback must never block mutation dispatch
                log.debug("Could not format critic trace IR: %s", exc)
                critic_trace_ir_prompt = ""

    # MH-7: Prefer labeled success/failure trace examples when available.
    contrastive_traces = ""
    if not critic_trace_ir_prompt:
        contrastive_traces = ctx.state.get("contrastive_traces", "")
    if not critic_trace_ir_prompt and not contrastive_traces and ctx.tower is not None:
        formatter = getattr(ctx.tower, "capture_contrastive_traces", None)
        if callable(formatter):
            try:
                contrastive_traces = formatter(
                    k_success=2,
                    k_failure=2,
                    trace_bank=ctx.state.get("contrastive_trace_bank"),
                )
            except Exception as exc:  # trace feedback must never block mutation dispatch
                log.debug("Could not format contrastive traces: %s", exc)
                contrastive_traces = ""
    if critic_trace_ir_prompt:
        failure_context = f"{critic_trace_ir_prompt}\n\n{failure_context}"
    elif contrastive_traces:
        failure_context = f"{contrastive_traces}\n\n{failure_context}"
    else:
        # B3 fallback: raw recent inference traces.
        last_traces = ctx.state.get("last_traces", "")
        if last_traces:
            failure_context = f"## Recent Execution Traces\n{last_traces}\n\n" + failure_context

    # AP-LH-DISTILL: which harness layer the failing traces implicate + the existing surfaces per layer
    # (annotation only; default off). Placed before the trace blocks so the proposer reads it first.
    if ctx.lh and ctx.lh.get("taxonomy"):
        layer_block = harness_layers.render_layer_block(ctx.lh.get("diagnosis"))
        if layer_block:
            failure_context = f"{layer_block}\n\n{failure_context}"

    # AP-53: harness-written memory of rejected changes to THIS target. Placed first
    # so it survives any downstream truncation of the failure context.
    journal_dir = _ledger_journal_dir(ctx)
    if journal_dir is not None and target:
        rejected_block = rejected_mutation_ledger.render_for_prompt(journal_dir, target)
        if rejected_block:
            failure_context = f"{rejected_block}\n\n{failure_context}"

    # B4-06: cap failure_context to a bounded token budget (keeping the rejected-mutation
    # ledger block first so it survives truncation).
    if failure_context:
        import context_budget as _context_budget

        failure_context = _context_budget.truncate_to_budget(failure_context, 8000)

    # Get per-suite quality from most recent eval
    last_entries = ctx.journal.recent(1)
    last_per_suite = (
        last_entries[-1].eval_details.get("per_suite_quality") if last_entries else None
    )

    if (action.get("type") == "prompt_mutation" and mutation_type == "crossover"
            and os.environ.get("AUTOPILOT_CROSSOVER_COMPLEMENTARITY_DIAGNOSTICS") == "1"
            and os.environ.get("AUTOPILOT_CROSSOVER_DONOR_SELECTION") == "1"):
        try:
            from species.mutation_graph import MutationGraph

            current = served_content_record([ctx.forge._resolve_prompt_path(target)])
            if current is None or len(current["files"]) != 1:
                raise ValueError("current target source unavailable")
            source = next(iter(current["files"]))
            pairs = MutationGraph.informed_crossover_candidates(
                target, ctx.journal.entries_with_supersessions(), source
            )
            if pairs:
                # JSON encoding preserves complete content without interpreting its fences.
                pair = pairs[0]
                donor_text = json.dumps({key: pair[key] for key in (
                    "trial_ids", "source", "sha256", "contents")}, ensure_ascii=False)
                if len(donor_text.encode("utf-8")) <= 8192:
                    failure_context += "\n\n## Selected crossover donor prompt texts (JSON)\n" + donor_text
        except Exception as exc:
            log.warning("Crossover donor selection unavailable (%s)", type(exc).__name__)
    if mutation_type == "crossover":
        try:
            from crossover_diagnostics import crossover_context
            donor_context = crossover_context(ctx.journal, target)
            if donor_context:
                failure_context = f"{failure_context}\n\n{donor_context}"
        except Exception as exc:
            log.warning("Crossover donor context unavailable (%s)", type(exc).__name__)
    return failure_context, last_per_suite


def _record_seq_action_gate(
    eval_result: EvalResult,
    *,
    applied: bool,
    reason: str = "",
    candidate: str = "",
    core_id: str = "",
) -> None:
    details = getattr(eval_result, "details", None)
    if isinstance(details, dict):
        details["seq_action_gate_check"] = {
            "enabled": True,
            "applied": applied,
            "reason": reason,
            "candidate": candidate,
            "core_id": core_id,
        }


def _action_gate_check(
    action: dict[str, Any],
    ctx: _ActionContext,
    eval_result: EvalResult,
):
    """Run the action-local revert gate, threading W4 seq inputs when available."""
    if not getattr(ctx.gate, "use_sequential", False):
        return ctx.gate.check(eval_result)

    def fallback():
        cached = getattr(eval_result, "gate_verdict", None)
        if cached is not None and getattr(cached, "seq", None) is not None:
            eval_result.gate_verdict = replace(cached, seq=None)
        return ctx.gate.check(eval_result)

    hooks = getattr(ctx, "seq_hooks", None) or {}
    seq_inputs_for_trial = hooks.get("_seq_inputs_for_trial")
    # SEQ-B: the paired rate measurement, not the Pareto/goodput one. Must match the
    # incumbent comparator `_seq_inputs_for_trial` builds or an unchanged config scores a
    # rate regression on every trial.
    _seq_rate_fn = seq_task_rate_qph_from
    quality_cutoff = hooks.get("_quality_exclude_before_ts_from_state")
    speed_cutoff = hooks.get("_seq_speed_cutoff_from_state")
    prepare_cache = hooks.get("_seq_prepare_cached_verdict")
    attach_witness = hooks.get("_seq_attach_rate_era_witness")
    if any(helper is None for helper in (
        seq_inputs_for_trial, _seq_rate_fn, quality_cutoff, speed_cutoff,
        prepare_cache, attach_witness,
    )):
        _record_seq_action_gate(
            eval_result,
            applied=False,
            reason="autopilot_seq_helpers_unavailable",
        )
        log.warning("Sequential action gate fell back to legacy check: helpers unavailable")
        return fallback()
    if ctx.journal is None:
        _record_seq_action_gate(eval_result, applied=False, reason="journal_unavailable")
        log.warning("Sequential action gate fell back to legacy check: journal unavailable")
        return fallback()

    try:
        seq_inputs = seq_inputs_for_trial(
            journal=ctx.journal,
            action=action,
            tier=eval_result.tier,
            quality_exclude_before_ts=quality_cutoff(ctx.state),
            rate_exclude_before_ts=speed_cutoff(ctx.state),
        )
        seq_may_be_fresh = prepare_cache(eval_result, seq_inputs)
        verdict = ctx.gate.check(
            eval_result,
            question_results=list(getattr(eval_result, "question_results", []) or []),
            task_rate=seq_task_rate_qph_from(eval_result),
            baseline_profile=seq_inputs["baseline_profile"],
            baseline_task_rate=seq_inputs["baseline_task_rate"],
            prior_quality_obs=seq_inputs["prior_quality_obs"],
            prior_rate_obs=seq_inputs["prior_rate_obs"],
            candidate=seq_inputs["candidate"],
            core_id=seq_inputs["core_id"],
        )
        if seq_may_be_fresh:
            attach_witness(verdict, seq_inputs)
        _record_seq_action_gate(
            eval_result,
            applied=verdict.seq is not None,
            reason="" if verdict.seq is not None else "seq_inputs_not_ready",
            candidate=seq_inputs.get("candidate", ""),
            core_id=seq_inputs.get("core_id", ""),
        )
        return verdict
    except Exception as exc:  # noqa: BLE001 - action revert gate must remain non-fatal
        _record_seq_action_gate(
            eval_result,
            applied=False,
            reason=f"seq_action_gate_error:{type(exc).__name__}",
        )
        log.warning("Sequential action gate fell back to legacy check: %s", exc)
        return fallback()


def _simplicity_check(
    mutation,
    eval_result,
    ctx: _ActionContext,
    *,
    kind: str,
    log_label: str,
) -> tuple[bool, str | None]:
    """AP-10 simplicity criterion. Returns (passed, deficiency_marker).

    `passed=False` means the caller should revert. `deficiency_marker` is set
    to "shrinkage" when catastrophic shrinkage is detected, else None.
    """
    orig_len = len(mutation.original_content)
    new_len = len(mutation.mutated_content)
    if orig_len <= 0:
        return True, None
    size_change = (new_len - orig_len) / orig_len
    last_quality = 0.0
    recent = ctx.journal.recent(1)
    if recent:
        last_quality = recent[-1].quality
    quality_delta = eval_result.quality - last_quality
    if size_change > 0.20 and quality_delta < 0.02:
        log.warning(
            "%s simplicity criterion: %s grew %.0f%% for %.3f quality gain, reverting",
            log_label,
            kind,
            size_change * 100,
            quality_delta,
        )
        return False, None
    if size_change < -0.50:
        log.warning(
            "%s simplicity criterion: %s shrank %.0f%% — likely destructive, reverting",
            log_label,
            kind,
            abs(size_change) * 100,
        )
        return False, "shrinkage"
    return True, None


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _skill_efficacy_without_result(ctx: _ActionContext) -> EvalResult | None:
    """Run the no-artifact arm for K-SKILL-1 when its gate is explicitly enabled."""
    if not _env_flag_enabled(_SKILL_EFFICACY_GATE_ENV):
        return None
    return ctx.tower.hybrid_eval()


def _bsv2_baseline_result(ctx: _ActionContext) -> EvalResult | None:
    """Run the pre-mutation BSV-2 baseline arm when explicitly enabled."""
    if not _env_flag_enabled(_BSV2_ACCEPT_GATE_ENV):
        return None
    return ctx.tower.hybrid_eval()


def _skill_efficacy_accepts(
    *,
    without_result: EvalResult | None,
    with_result: EvalResult,
    artifact_kind: str,
    target: str,
    mutation_type: str,
) -> bool:
    """Default-off EV-10a accept-path hook.

    ``without_result`` is the pre-mutation no-artifact arm; ``with_result`` is the
    post-mutation arm. When the env flag is off, ``without_result`` is ``None`` and
    this helper is a no-op.
    """
    if without_result is None:
        return True

    from skill_efficacy import evaluate_skill_efficacy

    verdict = evaluate_skill_efficacy(
        without_result.per_suite_quality,
        with_result.per_suite_quality,
    )
    detail = {
        "enabled": True,
        "artifact_kind": artifact_kind,
        "target": target,
        "mutation_type": mutation_type,
        "accept": verdict.accept,
        "aggregate_delta": verdict.aggregate_delta,
        "per_suite_delta": verdict.per_suite_delta,
        "regressed_suites": verdict.regressed_suites,
        "reason": verdict.reason,
        "without_per_suite_quality": dict(without_result.per_suite_quality),
        "with_per_suite_quality": dict(with_result.per_suite_quality),
    }
    with_result.details["skill_efficacy"] = detail
    if not verdict.accept:
        log.warning(
            "Skill efficacy gate rejected %s mutation on %s: %s",
            artifact_kind,
            target,
            verdict.reason,
        )
    return verdict.accept


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("Invalid integer %s=%r; using %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("Invalid float %s=%r; using %.6f", name, raw, default)
        return default


def _bsv2_eval_payload(
    result: EvalResult,
    *,
    label: str,
    artifact_kind: str,
    target: str,
    mutation_type: str,
) -> dict[str, Any]:
    details = dict(getattr(result, "details", {}) or {})
    details.setdefault("question_results", list(getattr(result, "question_results", []) or []))
    details.setdefault(
        "archive_member_id", f"bsv2:{label}:{artifact_kind}:{target}:{mutation_type}"
    )
    return {
        "tier": result.tier,
        "quality": result.quality,
        "speed": result.speed,
        "cost": result.cost,
        "reliability": result.reliability,
        "per_suite_quality": dict(result.per_suite_quality),
        "routing_distribution": dict(getattr(result, "routing_distribution", {}) or {}),
        "n_questions": getattr(result, "n_questions", 0),
        "question_results": list(getattr(result, "question_results", []) or []),
        "core_id": getattr(result, "core_id", ""),
        "avg_prompt_tokens": getattr(result, "avg_prompt_tokens", 0),
        "eval_details": details,
        "archive_member_id": details["archive_member_id"],
    }


def _bsv2_apply_rigor(
    *,
    ctx: "_ActionContext",
    detail: dict[str, Any],
    baseline_result: EvalResult,
    candidate_result: EvalResult,
    paired_accept: bool,
    report: dict[str, Any],
) -> bool:
    """R1-R5 on top of the paired decision. Fails closed on any error."""
    try:
        import bsv2_accept_rigor as rigor

        state = rigor.ensure_state(ctx.state)
        b_details = getattr(baseline_result, "details", {}) or {}
        fresh = baseline_result is not candidate_result and not any(
            b_details.get(k) for k in ("cached", "replayed", "reused", "from_journal")
        )
        stats = report.get("paired_stats") or {}
        record = rigor.evaluate_rigor(
            rigor_state=state,
            baseline_rows=list(getattr(baseline_result, "question_results", []) or []),
            candidate_rows=list(getattr(candidate_result, "question_results", []) or []),
            baseline_fresh=fresh,
            paired_accept=paired_accept,
            accuracy_delta=stats.get("delta_b_minus_a"),
        )
        rigor.commit_round(state, record)
    except Exception as exc:
        detail["rigor"] = {"accept": False, "error": str(exc)}
        detail["accept"] = False
        detail["blockers"] = list(detail.get("blockers") or []) + [f"rigor failed closed: {exc}"]
        return False
    detail["rigor"] = record
    detail["accept"] = record["accept"]
    detail["blockers"] = list(detail.get("blockers") or []) + list(record["blockers"])
    return bool(record["accept"])


def _bsv2_accepts(
    *,
    baseline_result: EvalResult | None,
    candidate_result: EvalResult,
    artifact_kind: str,
    target: str,
    mutation_type: str,
    ctx: "_ActionContext | None" = None,
) -> bool:
    """Default-off BSV-2 behavior-signature accept hook.

    With ``AUTOPILOT_BSV2_ACCEPT_RIGOR`` also on (and a ``ctx``), R1-R5 from
    ``bsv2_accept_rigor`` are enforced on top of the paired decision and the per-round
    decision record is written to ``details["bsv2_accept_gate"]["rigor"]``.

    When enabled, the caller supplies a pre-mutation baseline eval and the
    post-mutation candidate eval. The existing paired-report backend decides
    whether the candidate is behaviorally safe to keep.
    """
    if baseline_result is None:
        return True

    detail: dict[str, Any] = {
        "enabled": True,
        "artifact_kind": artifact_kind,
        "target": target,
        "mutation_type": mutation_type,
    }
    candidate_result.details["bsv2_accept_gate"] = detail

    try:
        from bsv_paired_report import (
            DEFAULT_MIN_SHARED_QIDS,
            build_eval_result_pair_report,
        )

        report = build_eval_result_pair_report(
            _bsv2_eval_payload(
                baseline_result,
                label="baseline",
                artifact_kind=artifact_kind,
                target=target,
                mutation_type=mutation_type,
            ),
            _bsv2_eval_payload(
                candidate_result,
                label="candidate",
                artifact_kind=artifact_kind,
                target=target,
                mutation_type=mutation_type,
            ),
            baseline_label="baseline",
            candidate_label="candidate",
            min_shared_qids=_env_int(_BSV2_MIN_SHARED_QIDS_ENV, DEFAULT_MIN_SHARED_QIDS),
            max_accuracy_regression=_env_float(_BSV2_MAX_ACCURACY_REGRESSION_ENV, 0.0),
        )
    except Exception as exc:  # pragma: no cover - exact exception type is backend-owned
        detail.update(
            {
                "accept": False,
                "gate_decision": "block",
                "blockers": [f"paired report failed: {exc}"],
                "error": str(exc),
            }
        )
        log.warning(
            "BSV-2 accept gate failed closed for %s mutation on %s: %s",
            artifact_kind,
            target,
            exc,
        )
        return False

    signature_diff = dict(report.get("signature_diff") or {})
    blockers = list(report.get("blockers") or [])
    accept = report.get("gate_decision") == "pass" and signature_diff.get("severity") != "blocking"
    detail.update(
        {
            "accept": accept,
            "gate_decision": report.get("gate_decision"),
            "blockers": blockers,
            "paired_stats": report.get("paired_stats"),
            "signature_diff": signature_diff,
            "thresholds": report.get("thresholds"),
        }
    )
    if ctx is not None and _env_flag_enabled(_BSV2_ACCEPT_RIGOR_ENV):
        accept = _bsv2_apply_rigor(
            ctx=ctx,
            detail=detail,
            baseline_result=baseline_result,
            candidate_result=candidate_result,
            paired_accept=accept,
            report=report,
        )
        blockers = list(detail.get("blockers") or [])
    if not accept:
        log.warning(
            "BSV-2 accept gate rejected %s mutation on %s: %s",
            artifact_kind,
            target,
            "; ".join(blockers) or signature_diff.get("severity") or "blocked",
        )
    return accept


@dataclass
class MutationTrial:
    """Parameters for the shared 4-gate mutation acceptance ladder (B3-10)."""

    ctx: "_ActionContext"
    action: dict[str, Any]
    mutation: Any
    target: str
    mutation_type: str
    artifact_kind: str
    description: str
    revert: Callable[[], None]
    skill_without: EvalResult | None
    bsv2_baseline: EvalResult | None
    record_coverage: bool = True
    simplicity_label: str = "Simplicity criterion:"
    safety_log_label: str = "Prompt mutation"


def _run_acceptance_ladder(trial: MutationTrial, eval_result: EvalResult) -> str | None:
    """Run safety -> simplicity -> skill-efficacy -> BSV2 gates for a mutation.

    On rejection, records diversity coverage (when ``trial.record_coverage`` is
    True), writes the rejected-mutation ledger row, invokes ``trial.revert()``,
    sets the shrinkage deficiency marker when triggered, and returns the
    rejecting gate name. Returns ``None`` when all four gates accept.
    """

    def _reject(gate_name: str, *, coverage_decision: str, gate_detail: str = "") -> str:
        if trial.record_coverage:
            _record_mutation_diversity_coverage(
                eval_result,
                trial.ctx,
                artifact_kind=trial.artifact_kind,
                target=trial.target,
                mutation_type=trial.mutation_type,
                decision=coverage_decision,
            )
        _record_rejected_mutation(
            trial.ctx,
            mutation=trial.mutation,
            target=trial.target,
            mutation_type=trial.mutation_type,
            artifact_kind=trial.artifact_kind,
            rejecting_gate=gate_name,
            eval_result=eval_result,
            description=trial.description,
            gate_detail=gate_detail,
        )
        trial.revert()
        return gate_name

    # Gate 1: Safety gate
    verdict = _action_gate_check(trial.action, trial.ctx, eval_result)
    if not verdict:
        log.warning("%s failed safety gate, reverting", trial.safety_log_label)
        return _reject(
            "safety_gate",
            coverage_decision="reverted_safety_gate",
            gate_detail=_verdict_detail(verdict),
        )

    # Gate 2: AP-10 simplicity criterion
    passed, deficiency = _simplicity_check(
        trial.mutation,
        eval_result,
        trial.ctx,
        kind=trial.artifact_kind,
        log_label=trial.simplicity_label,
    )
    if not passed:
        gate_name = _reject(
            "simplicity",
            coverage_decision=f"reverted_simplicity:{deficiency or 'unknown'}",
            gate_detail=str(deficiency or ""),
        )
        if deficiency == "shrinkage":
            trial.ctx.state["_dispatch_deficiency"] = "shrinkage"  # AP-14
        return gate_name

    # Gate 3: EV-10a / K-SKILL-1 skill efficacy
    if not _skill_efficacy_accepts(
        without_result=trial.skill_without,
        with_result=eval_result,
        artifact_kind=trial.artifact_kind,
        target=trial.target,
        mutation_type=trial.mutation_type,
    ):
        return _reject(
            "skill_efficacy",
            coverage_decision="reverted_skill_efficacy",
        )

    # Gate 4: BSV-2 acceptance gate
    if not _bsv2_accepts(
        baseline_result=trial.bsv2_baseline,
        candidate_result=eval_result,
        artifact_kind=trial.artifact_kind,
        target=trial.target,
        mutation_type=trial.mutation_type,
        ctx=trial.ctx,
    ):
        return _reject(
            "bsv2_accept_gate",
            coverage_decision="reverted_bsv2_accept_gate",
        )

    return None


def _action_prompt_mutation(action: dict[str, Any], ctx: _ActionContext):
    target = action.get("file", "frontdoor.md")
    mutation_type = action.get("mutation", "targeted_fix")
    description = action.get("description", "")
    failure_context, last_per_suite = _build_mutation_context(action, ctx)

    try:
        mutation = ctx.forge.propose_mutation(
            target_file=target,
            mutation_type=mutation_type,
            failure_context=failure_context,
            per_suite_quality=last_per_suite,
            description=description,
            **author_capture_kwargs(action, ctx),
        )
    except FileNotFoundError:
        log.warning("Prompt file not found: %s (may have been removed in refactoring)", target)
        _discard_mutation_diversity_coverage(ctx)
        return None, "prompt_forge"
    if not getattr(mutation, "safety_valid", True):
        log.warning(
            "Prompt mutation failed transfer safety, skipping: %s",
            getattr(mutation, "safety_reason", "unsafe"),
        )
        _record_rejected_mutation(
            ctx, mutation=mutation, target=target, mutation_type=mutation_type,
            artifact_kind="prompt", rejecting_gate="transfer_safety",
            eval_result=None, description=description,
            gate_detail=str(getattr(mutation, "safety_reason", "unsafe")),
        )
        _discard_mutation_diversity_coverage(ctx)
        return None, "prompt_forge"
    if getattr(mutation, "mutated_content", None) == getattr(mutation, "original_content", None):
        log.warning("Prompt mutation produced no file changes, skipping eval")
        _discard_mutation_diversity_coverage(ctx)
        return (
            SkipOutcome("skipped", "prompt_mutation produced no file changes", "prompt_mutation"),
            "prompt_forge",
        )
    _stash_prompt_interference(ctx, mutation)
    skill_without = _skill_efficacy_without_result(ctx)
    bsv2_baseline = _bsv2_baseline_result(ctx)
    ctx.forge.apply_mutation(mutation)
    served_path = _served_prompt_path(ctx, mutation.file)
    if served_path is not None:
        _record_served_content(ctx, [served_path], restore=_mutation_restore("prompt", mutation))
    eval_result = ctx.tower.hybrid_eval()
    # A reused result must never carry a prior trial's donor bytes through a rejection.
    if os.environ.get("AUTOPILOT_CROSSOVER_DONOR_SELECTION") == "1":
        try:
            eval_result._crossover_donor_content = None
        except Exception as exc:
            log.warning("Crossover donor reset unavailable (%s)", type(exc).__name__)

    trial = MutationTrial(
        ctx=ctx,
        action=action,
        mutation=mutation,
        target=target,
        mutation_type=mutation_type,
        artifact_kind="prompt",
        description=description,
        revert=lambda: ctx.forge.revert_mutation(mutation),
        skill_without=skill_without,
        bsv2_baseline=bsv2_baseline,
        record_coverage=True,
        simplicity_label="Simplicity criterion:",
        safety_log_label="Prompt mutation",
    )
    if _run_acceptance_ladder(trial, eval_result) is not None:
        return eval_result, "prompt_forge"

    _record_mutation_diversity_coverage(
        eval_result,
        ctx,
        artifact_kind="prompt",
        target=target,
        mutation_type=mutation_type,
        decision="kept",
    )
    _record_accepted_warrant_telemetry(action, ctx, eval_result)
    # Keep candidate bytes transient until the final journal verdict binds them.
    if (os.environ.get("AUTOPILOT_CROSSOVER_COMPLEMENTARITY_DIAGNOSTICS") == "1"
            and os.environ.get("AUTOPILOT_CROSSOVER_DONOR_SELECTION") == "1"):
        try:
            content = mutation.mutated_content
            raw = content.encode("utf-8")
            path = ctx.forge._resolve_prompt_path(target)
            observed = served_content_record([path])
            served = ctx.state.get(SERVED_CONTENT_STATE_KEY) or {}
            if (target == mutation.file and 0 < len(raw) <= 4096
                    and path.read_bytes() == raw and observed is not None
                    and observed["files"] == served.get("files")):
                source = next(iter(observed["files"]))
                eval_result._crossover_donor_content = (target, source, content)
        except Exception as exc:
            log.warning("Crossover donor capture unavailable (%s)", type(exc).__name__)
    # AP-7: Prompt change accepted — invalidate stale Optuna trials
    ctx.swarm.mark_epoch(f"prompt_mutation:{target}/{mutation_type}")
    return eval_result, "prompt_forge"


def _action_gepa_optimize(action: dict[str, Any], ctx: _ActionContext):
    # AP-19: GEPA evolutionary prompt optimization
    target = action.get("file", "frontdoor.md")
    max_evals = action.get("max_evals", 50)
    description = action.get("description", f"GEPA optimize {target}")

    log.info("GEPA optimize: %s (max_evals=%d)", target, max_evals)

    try:
        mutation = ctx.forge.propose_mutation(
            target_file=target,
            mutation_type="gepa",
            description=description,
            eval_tower=ctx.tower,
            gepa_max_evals=max_evals,
        )
    except FileNotFoundError:
        log.warning("Prompt file not found: %s", target)
        return None, "prompt_forge"

    # An unchanged candidate cannot be promoted on evaluation noise.
    if mutation.original_content == mutation.mutated_content:
        log.warning("GEPA produced no mutation for %s", target)
        return (
            SkipOutcome("skipped", "gepa_optimize produced no file changes", "gepa_optimize"),
            "prompt_forge",
        )

    _stash_prompt_interference(ctx, mutation)
    skill_without = _skill_efficacy_without_result(ctx)
    bsv2_baseline = _bsv2_baseline_result(ctx)
    ctx.forge.apply_mutation(mutation)
    served_path = _served_prompt_path(ctx, mutation.file)
    if served_path is not None:
        _record_served_content(ctx, [served_path], restore=_mutation_restore("prompt", mutation))
    eval_result = ctx.tower.hybrid_eval()

    trial = MutationTrial(
        ctx=ctx,
        action=action,
        mutation=mutation,
        target=target,
        mutation_type="gepa",
        artifact_kind="prompt",
        description=description,
        revert=lambda: ctx.forge.revert_mutation(mutation),
        skill_without=skill_without,
        bsv2_baseline=bsv2_baseline,
        record_coverage=False,
        simplicity_label="GEPA",
        safety_log_label="GEPA mutation",
    )
    if _run_acceptance_ladder(trial, eval_result) is not None:
        return eval_result, "prompt_forge"

    _record_accepted_warrant_telemetry(action, ctx, eval_result)
    ctx.swarm.mark_epoch(f"gepa_optimize:{target}")
    return eval_result, "prompt_forge"


def _action_code_mutation(action: dict[str, Any], ctx: _ActionContext):
    # Meta-Harness Tier 2: Python code mutation
    target = action.get("file", "")
    mutation_type = action.get("mutation", "targeted_fix")
    description = action.get("description", "")
    failure_context, last_per_suite = _build_mutation_context(action, ctx)

    try:
        mutation = ctx.forge.propose_code_mutation(
            target_file=target,
            mutation_type=mutation_type,
            failure_context=failure_context,
            per_suite_quality=last_per_suite,
            description=description,
            **author_capture_kwargs(action, ctx),
        )
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        log.error("Code mutation blocked: %s", e)
        _discard_mutation_diversity_coverage(ctx)
        return None, "prompt_forge"

    if not mutation.syntax_valid:
        log.warning("Code mutation failed syntax validation, skipping")
        _record_rejected_mutation(
            ctx, mutation=mutation, target=target, mutation_type=mutation_type,
            artifact_kind="code", rejecting_gate="syntax_validation",
            eval_result=None, description=description,
        )
        _discard_mutation_diversity_coverage(ctx)
        return None, "prompt_forge"
    if not getattr(mutation, "safety_valid", True):
        log.warning(
            "Code mutation failed transfer safety, skipping: %s",
            getattr(mutation, "safety_reason", "unsafe"),
        )
        _record_rejected_mutation(
            ctx, mutation=mutation, target=target, mutation_type=mutation_type,
            artifact_kind="code", rejecting_gate="transfer_safety",
            eval_result=None, description=description,
            gate_detail=str(getattr(mutation, "safety_reason", "unsafe")),
        )
        _discard_mutation_diversity_coverage(ctx)
        return None, "prompt_forge"
    if getattr(mutation, "mutated_content", None) == getattr(mutation, "original_content", None):
        log.warning("Code mutation produced no file changes, skipping eval")
        _discard_mutation_diversity_coverage(ctx)
        return (
            SkipOutcome(
                "skipped",
                "code_mutation produced no file changes",
                "code_mutation",
            ),
            "prompt_forge",
        )

    skill_without = _skill_efficacy_without_result(ctx)
    bsv2_baseline = _bsv2_baseline_result(ctx)
    trial_name = f"code-mutation-{uuid.uuid4().hex}"
    try:
        with ctx.forge.apply_mutation_isolated(trial_name) as experiment_ctx:
            applied = ctx.forge.apply_code_mutation_in_context(experiment_ctx, mutation)
            if isinstance(applied, dict) and applied.get("status") == "rejected":
                mutation.accepted = False
                _record_rejected_mutation(
                    ctx, mutation=mutation, target=target, mutation_type=mutation_type,
                    artifact_kind="code", rejecting_gate="isolated_apply",
                    eval_result=None, description=description,
                    gate_detail=str(applied.get("reason", "isolated_apply_rejected")),
                )
                _discard_mutation_diversity_coverage(ctx)
                return None, "prompt_forge"

            _record_served_content(
                ctx, [ORCH_ROOT / mutation.file], restore=_mutation_restore("code", mutation)
            )
            eval_result = ctx.tower.hybrid_eval()

            trial = MutationTrial(
                ctx=ctx,
                action=action,
                mutation=mutation,
                target=target,
                mutation_type=mutation_type,
                artifact_kind="code",
                description=description,
                revert=lambda: setattr(mutation, "accepted", False),
                skill_without=skill_without,
                bsv2_baseline=bsv2_baseline,
                record_coverage=True,
                simplicity_label="Simplicity criterion:",
                safety_log_label="Code mutation",
            )
            if _run_acceptance_ladder(trial, eval_result) is not None:
                return eval_result, "prompt_forge"

            experiment_ctx.accept(
                f"autopilot: code {mutation.mutation_type} on {mutation.file}\n\n"
                f"{mutation.description}"
            )
            _record_mutation_diversity_coverage(
                eval_result,
                ctx,
                artifact_kind="code",
                target=target,
                mutation_type=mutation_type,
                decision="kept",
            )
            _record_accepted_warrant_telemetry(action, ctx, eval_result)
            ctx.swarm.mark_epoch(f"code_mutation:{target}/{mutation_type}")
            return eval_result, "prompt_forge"


    except BaseException:
        mutation.accepted = False
        raise

def _action_structural_experiment(action: dict[str, Any], ctx: _ActionContext):
    flags = action.get("flags", {})
    denylisted_flags = _planner_convention_bindings(ctx, species="structural_lab")
    denied = sorted(set(flags) & denylisted_flags)
    if denied:
        return (
            SkipOutcome(
                "invalid",
                "planner convention denies feature flag(s): " + ", ".join(denied),
                "structural_experiment",
            ),
            "structural_lab",
        )

    noop_reason = _structural_noop_reason(flags, ctx.lab)
    if noop_reason:
        return (
            SkipOutcome("skipped", noop_reason, "structural_experiment"),
            "structural_lab",
        )

    validation = ctx.lab.propose_flag_experiment(flags)
    status = validation.get("status")
    if status != "valid":
        log.warning("Invalid flag experiment: %s", validation)
        # Surface the validator's reason instead of dropping it (graph_router
        # deadlock fix). The errors list carries the exact fix, e.g.
        # "graph_router feature requires specialist_routing feature".
        #
        # Map the validator status onto the SkipOutcome status so only STABLE
        # validation failures ("invalid") are blacklist-eligible. A transient
        # "error" (orchestrator unreachable, exception) must NOT be blacklisted,
        # or a momentary blip could permanently ban a perfectly valid flag.
        if status == "invalid":
            reason = "; ".join(validation.get("errors", [])) or "invalid flag experiment"
            return SkipOutcome("invalid", reason, "structural_experiment"), "structural_lab"
        reason = str(validation.get("error", "flag experiment error"))
        return SkipOutcome("skipped", reason, "structural_experiment"), "structural_lab"

    # AP-LH-DISTILL: a flag whose guard provably would not have fired on any motivating failing trace does not
    # pay for an eval (zero model calls; journaled as a skipped row with the replay record).
    replay_reject = _lh_replay_rejection(ctx)
    if replay_reject is not None:
        reason = f"trace_replay_precheck: {replay_reject['reason']}"
        log.warning("AP-LH-DISTILL %s", reason)
        return (
            SkipOutcome(
                "skipped",
                reason,
                "structural_experiment",
                lh_annotations=json.loads(json.dumps((ctx.lh or {}).get("annotations") or {})),
            ),
            "structural_lab",
        )

    try:
        prior_flags = ctx.lab.current_flags()
    except Exception as exc:  # noqa: BLE001
        return (
            SkipOutcome(
                "skipped",
                f"live flag state unavailable before structural_experiment: {exc}",
                "structural_experiment",
            ),
            "structural_lab",
        )
    if not isinstance(prior_flags, dict):
        return (
            SkipOutcome(
                "skipped",
                "live flag state unavailable before structural_experiment",
                "structural_experiment",
            ),
            "structural_lab",
        )

    restore_flags: dict[str, bool] = {}
    missing_restore: list[str] = []
    for name in flags:
        prior_value = _coerce_bool(prior_flags.get(name))
        if prior_value is None:
            missing_restore.append(str(name))
        else:
            restore_flags[str(name)] = prior_value
    if missing_restore:
        return (
            SkipOutcome(
                "skipped",
                "refusing structural_experiment without exact flag restore snapshot: "
                + ", ".join(sorted(missing_restore)),
                "structural_experiment",
            ),
            "structural_lab",
        )

    apply_result = ctx.lab.apply_flag_experiment(flags)
    apply_attestation = apply_result.get("attestation") if isinstance(apply_result, dict) else {}
    apply_ok = (
        isinstance(apply_result, dict)
        and apply_result.get("status") == "ok"
        and isinstance(apply_attestation, dict)
        and apply_attestation.get("status") == "ok"
    )
    if not apply_ok:
        restore_result = ctx.lab.apply_flag_experiment(restore_flags)
        reason = (
            f"structural flag apply/attestation failed: {apply_result}; "
            f"restore_result={restore_result}"
        )
        return (
            SkipOutcome(
                "skipped",
                reason,
                "structural_experiment",
                bug_corrupted_by="structural_flag_apply_failure",
                bug_corrupted_reason=reason,
            ),
            "structural_lab",
        )

    eval_result = ctx.tower.hybrid_eval()
    eval_result.details.setdefault("flag_prior_values", restore_flags)
    eval_result.details.setdefault("flag_attestation", apply_result.get("attestation"))
    eval_result.details.setdefault("flag_apply_result", apply_result)

    # Revert if quality drops
    verdict = _action_gate_check(action, ctx, eval_result)
    if not verdict:
        log.warning("Structural experiment failed safety gate, reverting")
        revert_result = ctx.lab.apply_flag_experiment(restore_flags)
        eval_result.details["flag_revert_result"] = revert_result
        revert_attestation = (
            revert_result.get("attestation") if isinstance(revert_result, dict) else {}
        )
        revert_ok = (
            isinstance(revert_result, dict)
            and revert_result.get("status") == "ok"
            and isinstance(revert_attestation, dict)
            and revert_attestation.get("status") == "ok"
        )
        if not revert_ok:
            reason = (
                "structural flag revert failed after eval; trial and following "
                f"runtime state may be contaminated: {revert_result}"
            )
            setattr(eval_result, "bug_corrupted_by", "structural_flag_revert_failure")
            setattr(eval_result, "bug_corrupted_reason", reason)
            eval_result.details["flag_revert_failed"] = True
    else:
        _record_accepted_warrant_telemetry(action, ctx, eval_result)
        # AP-7: Structural change accepted — invalidate stale Optuna trials
        ctx.swarm.mark_epoch(f"structural_experiment:{flags}")

    return eval_result, "structural_lab"


def _consult_gate_result_from_summary(
    summary: dict[str, Any],
    *,
    elapsed_s: float,
    tier: int,
) -> EvalResult:
    """Convert a J17 three-arm summary into a tiered EvalResult."""
    arms = summary.get("summary", {}) if isinstance(summary, dict) else {}
    gated = arms.get("gated", {}) if isinstance(arms, dict) else {}
    turns = int(gated.get("turns") or summary.get("turns_requested_per_arm") or 0)
    quality_0_1 = float(gated.get("quality") or 0.0)
    quality_0_3 = round(3.0 * quality_0_1, 4)
    elapsed_s = max(float(elapsed_s), 0.001)
    total_turns = sum(
        int(value.get("turns") or 0)
        for key, value in arms.items()
        if isinstance(value, dict) and key not in {"comparison", "gated_comparison"}
    )
    tasks_per_hour = round(3600.0 * total_turns / elapsed_s, 4) if total_turns else 0.0
    consult_calls = int(gated.get("consult_calls") or 0)
    consult_skips = int(gated.get("consult_skips") or 0)
    reruns = int(gated.get("rerun_requests") or 0)
    gate_reason_counts = gated.get("gate_reason_counts") or {}
    consult_decisions = max(1, consult_calls + consult_skips)
    cost = round(min(1.0, consult_calls / consult_decisions), 4)
    reliability = round((int(gated.get("passes") or 0) / max(1, turns)), 4)

    return EvalResult(
        tier=tier,
        quality=quality_0_3,
        speed=tasks_per_hour,
        cost=cost,
        reliability=reliability,
        per_suite_quality={"consult_gate_targeted": quality_0_3},
        per_suite_counts={"consult_gate_targeted": turns},
        n_questions=turns,
        core_id="internal_interaction_j17_targeted_gate_v1",
        # ETR-2: with zero gated turns in the summary, `quality_0_3` above is 0.0 only
        # because nothing ran — a placeholder, not a measured score. Say so explicitly so
        # SafetyGate refuses it on the quality axis instead of gating a fabricated 0.0.
        quality_measured=turns > 0,
        quality_unmeasured_reason="" if turns > 0 else "consult_gate_no_turns",
        details={
            "kind": "consult_gate_probe",
            "tier": tier,
            "summary": arms,
            "artifact_dir": summary.get("artifact_dir"),
            "rows_path": summary.get("rows_path"),
            "consult_calls": consult_calls,
            "consult_skips": consult_skips,
            "rerun_requests": reruns,
            "gate_reason_counts": gate_reason_counts
            if isinstance(gate_reason_counts, dict)
            else {},
            "quality_0_1": quality_0_1,
        },
        eval_wall_s=elapsed_s,
        speed_metric_mode="consult_gate_tasks_per_hour",
    )


def _action_consult_gate_probe(action: dict[str, Any], ctx: _ActionContext):
    task_suite = str(action.get("task_suite") or "targeted")
    turns = int(action.get("turns") or 10)
    tier = max(1, min(3, int(action.get("tier") or 3)))
    if task_suite not in {"targeted", "bep"}:
        return (
            SkipOutcome(
                "invalid",
                f"unsupported consult_gate_probe task_suite={task_suite!r}",
                "consult_gate_probe",
            ),
            "consult_gate",
        )
    turns = max(3, min(50, turns))
    script = ORCH_ROOT / "scripts" / "benchmark" / "internal_interaction_j17_live_ab.py"
    if not script.exists():
        return (
            SkipOutcome("skipped", f"missing consult gate harness: {script}", "consult_gate_probe"),
            "consult_gate",
        )
    started = datetime.now(timezone.utc)
    cmd = [
        sys.executable,
        str(script),
        "--apply",
        "--confirm-clean-window",
        "--allow-autopilot-active",
        "--task-suite",
        task_suite,
        "--turns",
        str(turns),
        "--arms",
        "baseline,consult,gated",
    ]
    timeout_s = max(900, turns * 240)
    proc = subprocess.run(
        cmd,
        cwd=str(ORCH_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_s = (datetime.now(timezone.utc) - started).total_seconds()
    if proc.returncode != 0:
        return (
            SkipOutcome(
                "skipped",
                "consult_gate_probe harness failed "
                f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}",
                "consult_gate_probe",
            ),
            "consult_gate",
        )

    artifact_dir: Path | None = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("wrote "):
            artifact_dir = Path(line.removeprefix("wrote ").strip())
            break
    if artifact_dir is None:
        return (
            SkipOutcome(
                "skipped",
                "consult_gate_probe did not report artifact directory",
                "consult_gate_probe",
            ),
            "consult_gate",
        )
    summary_path = artifact_dir / "summary.json"
    try:
        summary = json.loads(summary_path.read_text())
    except Exception as exc:
        return (
            SkipOutcome(
                "skipped", f"consult_gate_probe summary unreadable: {exc}", "consult_gate_probe"
            ),
            "consult_gate",
        )
    summary["artifact_dir"] = str(artifact_dir)
    return _consult_gate_result_from_summary(
        summary, elapsed_s=elapsed_s, tier=tier
    ), "consult_gate"


def _structural_noop_reason(flags: dict[str, Any], lab: Any) -> str | None:
    if not flags or lab is None or not hasattr(lab, "current_flags"):
        return None
    try:
        current = lab.current_flags()
    except Exception:
        return None
    if not isinstance(current, dict) or not current:
        return None

    requested: dict[str, bool] = {}
    for name, value in flags.items():
        desired = _coerce_bool(value)
        actual = _coerce_bool(current.get(name))
        if desired is None or actual is None:
            return None
        requested[str(name)] = desired
        if actual != desired:
            return None

    rendered = ", ".join(
        f"{name}={str(value).lower()}" for name, value in sorted(requested.items())
    )
    return f"structural_experiment would not change live flag state: {rendered}"


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off"}:
            return False
    return None


def _action_structural_prune(action: dict[str, Any], ctx: _ActionContext):
    # AP-17: Block-level deletion from .md prompt files
    target = action.get("file", "")
    block_id = action.get("block", "")

    if not target or not block_id:
        log.warning("structural_prune requires 'file' and 'block'")
        return None, "structural_lab"

    # Only allow pruning .md files in prompts directory
    prompts_dir = Path(__file__).resolve().parents[2] / "orchestration" / "prompts"
    target_path = prompts_dir / target
    if not target_path.exists() or not target.endswith(".md"):
        log.warning("Prune target not found or not .md: %s", target_path)
        return None, "structural_lab"

    original_content = target_path.read_text()
    pruned_content = ctx.lab.prune_block(original_content, block_id)
    if pruned_content is None or pruned_content == original_content:
        log.warning("Block '%s' not found in %s", block_id, target)
        return None, "structural_lab"

    # Save deleted block in action for journal rollback
    deleted_lines = original_content.split("\n")
    pruned_lines = pruned_content.split("\n")
    action["_deleted_block"] = "\n".join(line for line in deleted_lines if line not in pruned_lines)

    # Apply pruning
    target_path.write_text(pruned_content)
    pre_ratio = ctx.state.get("_last_instruction_ratio", 0.0)

    eval_result = ctx.tower.hybrid_eval()

    # Acceptance: safety gate passes AND instruction_token_ratio decreased
    verdict_result = _action_gate_check(action, ctx, eval_result)
    ratio_decreased = eval_result.instruction_token_ratio < pre_ratio

    if not verdict_result or not ratio_decreased:
        reasons = []
        if not verdict_result:
            reasons.append(f"safety gate: {verdict_result.violations}")
        if not ratio_decreased:
            reasons.append(
                f"ratio not decreased: {eval_result.instruction_token_ratio:.4f} >= {pre_ratio:.4f}"
            )
        log.warning("Structural prune rejected: %s", "; ".join(reasons))
        target_path.write_text(original_content)
        return eval_result, "structural_lab"

    _record_accepted_warrant_telemetry(action, ctx, eval_result)
    # Accepted — invalidate stale Optuna trials
    ctx.swarm.mark_epoch(f"structural_prune:{target}/{block_id}")
    return eval_result, "structural_lab"


def _action_train_routing_models(action: dict[str, Any], ctx: _ActionContext):
    min_mem = action.get("min_memories", 500)
    ctx.lab.checkpoint_state(
        trial_id=ctx.state.get("trial_counter", 0),
        notes="Pre-training checkpoint",
    )
    result = ctx.lab.train_routing_models(min_memories=min_mem)
    log.info("Training result: %s", result)
    eval_result = ctx.tower.hybrid_eval()
    return eval_result, "structural_lab"


def _action_distill_skillbank(action: dict[str, Any], ctx: _ActionContext):
    # Autonomous-teacher policy (operator, 2026-07-28): default is the metered
    # Claude CLI; the planned shift to the local teacher is ONE env line on the
    # supervisor — AUTOPILOT_DISTILL_TEACHER=local — no code change. An explicit
    # "teacher" in the action still wins.
    teacher = action.get("teacher") or os.environ.get("AUTOPILOT_DISTILL_TEACHER", "claude")
    categories = action.get("categories", ["routing"])
    # M-25: the first re-distil must not be an unlabelled pool.
    preview_fn = getattr(ctx.lab, "distill_pool_preview", None)
    pool = preview_fn() if callable(preview_fn) else {}
    pool_note = ""
    if isinstance(pool, dict) and pool:
        pool_note = (
            f" pool(teacher={teacher}, q>={pool.get('min_q_value')}): "
            f"total={pool.get('total')} by_outcome={pool.get('by_outcome')}"
        )
        # M-27(d): planned teacher calls (default batch 20 per outcome category); token
        # totals are only known after the run and are in the distill_skillbank report.
        by_o = pool.get("by_outcome") or {}
        planned = sum(-(-int(by_o.get(k, 0)) // 20) for k in ("success", "failure"))
        pool_note += f" planned_teacher_calls={planned}"
    ctx.lab.checkpoint_state(
        trial_id=ctx.state.get("trial_counter", 0),
        notes="Pre-distillation checkpoint" + pool_note,
    )
    result = ctx.lab.distill_skillbank(teacher=teacher, categories=categories)
    log.info("Distillation result: %s", result)
    if isinstance(result, dict) and result.get("status") == "not_available":
        return (
            SkipOutcome(
                "skipped",
                "distill_skillbank unavailable: DistillationPipeline not available",
                "distill_skillbank",
            ),
            "structural_lab",
        )
    eval_result = ctx.tower.hybrid_eval()
    return eval_result, "structural_lab"


def _action_reset_memories(action: dict[str, Any], ctx: _ActionContext):
    keep_seen = action.get("keep_seen", True)
    keep_skills = action.get("keep_skills", True)
    result = ctx.lab.reset_and_reseed(
        keep_seen=keep_seen,
        keep_skills=keep_skills,
        trial_id=ctx.state.get("trial_counter", 0),
    )
    log.info("Reset result: %s", result)
    return None, "structural_lab"


def _parse_entry_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value)
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _recent_eval_qids(
    journal: Any,
    *,
    limit: int = SEQ_PROMOTION_RECENT_QID_TRIALS,
    days: int = SEQ_PROMOTION_RECENT_QID_DAYS,
) -> set[str]:
    """Return recently seen compact eval qids for W8 promotion fresh draws."""
    if journal is None or limit <= 0:
        return set()
    try:
        if hasattr(journal, "entries_with_supersessions"):
            entries = list(journal.entries_with_supersessions())[-limit:]
        elif hasattr(journal, "all_entries"):
            entries = list(journal.all_entries())[-limit:]
        elif hasattr(journal, "recent"):
            entries = list(journal.recent(limit))
        else:
            entries = []
    except Exception:  # noqa: BLE001
        log.warning("Could not load recent journal entries for promotion eval qid exclusion")
        return set()

    cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, days))
    qids: set[str] = set()
    for entry in entries:
        timestamp = _parse_entry_timestamp(getattr(entry, "timestamp", None))
        # Missing timestamps are treated as recent so a malformed row cannot
        # silently re-enter a promotion draw.
        if timestamp is not None and timestamp < cutoff:
            continue
        details = getattr(entry, "eval_details", {}) or {}
        if not isinstance(details, dict):
            continue
        nested = details.get("details") or {}
        if not isinstance(nested, dict):
            nested = {}
        rows = (
            details.get("question_results")
            or nested.get("question_results")
            or getattr(entry, "question_results", None)
            or []
        )
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("qid", "stable_qid", "question_id", "id"):
                qid = str(row.get(key) or "").strip()
                if qid:
                    qids.add(qid)
    return qids


def _flush_eval_kv_slots() -> None:
    """Flush configured model servers before a new evaluation trial."""
    from urllib.parse import urlparse

    try:
        from src.config import get_config

        urls = get_config().server_urls
        ports = set()
        for role in ("frontdoor", "coder_escalation", "architect_general", "architect_critic"):
            for url in getattr(urls, role).removeprefix("full:").split(","):
                port = urlparse(url.strip()).port
                if port is None:
                    raise ValueError(f"Missing port in {url!r}")
                ports.add(port)
    except Exception:
        ports = {8070, 8083, 8074}
    try:
        from src.runtime.inference_lock import flush_idle_slots

        counts = flush_idle_slots(ports)
        if sum(counts.values()) > 0:
            log.info("Flushed idle KV slots before deep_eval: %s", counts)
    except Exception as exc:
        log.debug("Idle slot flush before deep_eval failed: %s", exc)


def _post_routing_effort(
    server_url: str, effort: str | None, timeout_s: float = 10.0
) -> tuple[bool, str]:
    import httpx

    from src.api.routes.config import local_config_headers

    try:
        response = httpx.post(
            f"{server_url.rstrip('/')}/config",
            json={"routing_effort": effort},
            headers=local_config_headers(),
            timeout=timeout_s,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return False, str(exc)
    return True, ""


def _action_deep_eval(action: dict[str, Any], ctx: _ActionContext):
    raw_effort = action.get("routing_effort")
    effort = None
    if raw_effort is not None:
        effort = str(raw_effort).strip().lower()
        if effort not in VALID_ROUTING_EFFORTS:
            return (
                SkipOutcome("invalid", f"invalid routing_effort: {raw_effort!r}", "deep_eval"),
                "seeder",
            )
    tier = action.get("tier", 2)
    multitier_marker = ctx.state.pop("_multitier_candidate_validation", None)
    replay_marker = (
        multitier_marker
        if isinstance(multitier_marker, dict)
        else ctx.state.pop("_seq_promotion_candidate_replay", None)
    )
    candidate_action = replay_marker.get("action") if isinstance(replay_marker, dict) else None
    replay_detail: dict[str, Any] | None = None
    if isinstance(candidate_action, dict):
        candidate_type = str(candidate_action.get("type") or "")
        if candidate_type == "numeric_trial":
            params = candidate_action.get("params")
            if not isinstance(params, dict) or not params:
                return (
                    SkipOutcome(
                        "invalid",
                        "seq promotion candidate numeric_trial lacks replayable applied params",
                        "deep_eval",
                    ),
                    "seeder",
                )
            apply_result = _apply_params(params)
            if apply_result.get("status") == "error":
                reason = "; ".join(apply_result.get("errors", [])) or str(apply_result)
                return (
                    SkipOutcome(
                        "invalid",
                        f"seq promotion candidate params were not applied: {reason}",
                        "deep_eval",
                    ),
                    "seeder",
                )
            replay_detail = {
                "candidate_action_type": candidate_type,
                "surface": candidate_action.get("surface"),
                "applied_params": dict(params),
                "apply_result": apply_result,
            }
        elif candidate_type == "structural_experiment":
            flags = candidate_action.get("flags")
            if not isinstance(flags, dict) or not flags:
                return (
                    SkipOutcome(
                        "invalid",
                        "seq promotion candidate structural_experiment lacks replayable flags",
                        "deep_eval",
                    ),
                    "seeder",
                )
            validation = ctx.lab.propose_flag_experiment(flags)
            if validation.get("status") != "valid":
                reason = "; ".join(validation.get("errors", [])) or str(
                    validation.get("error") or validation
                )
                return (
                    SkipOutcome(
                        "invalid",
                        f"seq promotion candidate flags are invalid: {reason}",
                        "deep_eval",
                    ),
                    "seeder",
                )
            apply_result = ctx.lab.apply_flag_experiment(flags)
            replay_detail = {
                "candidate_action_type": candidate_type,
                "flags": dict(flags),
                "apply_result": apply_result,
            }
        elif candidate_type in {"prompt_mutation", "gepa_optimize"}:
            try:
                replay_detail = prompt_replay_detail(
                    candidate_action, replay_marker,
                    path=_served_prompt_path(ctx, candidate_action.get("file")), root=ORCH_ROOT,
                )
            except (OSError, ValueError) as exc:
                return SkipOutcome("invalid", f"seq promotion candidate {exc}", "deep_eval"), "seeder"
            ctx.state[SERVED_CONTENT_STATE_KEY] = replay_detail["served_content"]
        else:
            return (
                SkipOutcome(
                    "invalid",
                    f"seq promotion candidate action is not replayable: {candidate_type or 'unknown'}",
                    "deep_eval",
                ),
                "seeder",
            )
    eval_kwargs: dict[str, Any] = {"tier": tier}
    if int(tier or 0) == 4:
        eval_kwargs["t4_split"] = action.get("split", "all")
        eval_kwargs["t4_n"] = action.get("n")
    if replay_detail is not None and not isinstance(multitier_marker, dict):
        eval_kwargs.update(
            {
                "promotion_eval": True,
                "trial_id": ctx.state.get("trial_counter"),
                "exclude_qids": _recent_eval_qids(ctx.journal),
            }
        )
    _base_out = ctx.state.pop("_pending_t2_baseline_outcomes", None)
    if _base_out is None:
        _base_out = action.pop("_baseline_outcomes", None)
    if _base_out and int(eval_kwargs.get("tier") or 0) == 2:
        eval_kwargs["baseline_outcomes"] = _base_out
    if (
        int(eval_kwargs.get("tier") or 0) >= 1
        and os.environ.get("AUTOPILOT_FLUSH_KV_BEFORE_TRIAL", "1") == "1"
        and (not os.environ.get("PYTEST_CURRENT_TEST") or "AUTOPILOT_FLUSH_KV_BEFORE_TRIAL" in os.environ)
    ):
        _flush_eval_kv_slots()
    if effort is not None:
        server_url = ctx.tower.url
        applied, err = _post_routing_effort(server_url, effort)
        if not applied:
            return (
                SkipOutcome("infra", f"failed to apply routing_effort={effort}: {err}", "deep_eval"),
                "seeder",
            )
    try:
        eval_result = ctx.tower.evaluate(**eval_kwargs)
    finally:
        if effort is not None:
            restored, err = _post_routing_effort(server_url, None)
            if not restored:
                log.error("Failed to reset routing_effort to the server default: %s", err)
    if effort is not None and isinstance(getattr(eval_result, "details", None), dict):
        eval_result.details["routing_effort"] = effort
    if replay_detail is not None:
        eval_result.details.setdefault("seq_promotion_candidate_replay", replay_detail)
    if isinstance(multitier_marker, dict):
        eval_result.details.setdefault(
            "multitier_candidate_validation",
            {
                "policy_version": multitier_marker.get("policy_version"),
                "stage": multitier_marker.get("stage"),
                "tier": multitier_marker.get("tier"),
                "candidate": multitier_marker.get("candidate"),
                "source_trial_id": multitier_marker.get("source_trial_id"),
                "candidate_replay": replay_detail,
            },
        )
    return eval_result, "seeder"


def _count_rollback_failure(ctx: "_ActionContext", reason: str) -> None:
    """Fix 6: bound the rollback retry loop; past the cap, stall loudly instead of spinning."""
    mt_state = MultitierState(ctx.state)
    failures, newly_stalled = mt_state.record_failure(
        reason, max_failures=MULTITIER_ROLLBACK_MAX_FAILURES
    )
    if not newly_stalled:
        return
    log.error(
        "MULTITIER ROLLBACK STALLED after %d failures: %s. Rollback is no longer re-forced "
        "and no new candidate is staged until an operator resolves it (remove "
        "state.multitier_rollback_stalled after restoring production state).",
        failures,
        reason,
    )
    _raise_rollback_alarm(
        ROLLBACK_STALLED_ALARM_KEY,
        "critical",
        f"AutoPilot multitier rollback failed {failures} times: {reason[:300]}. "
        "Rollback retries stopped; production state may still hold the rejected candidate.",
        {"failures": failures, "reason": reason[:300]},
    )


def _restore_numeric_candidate(
    ctx: "_ActionContext", pending: dict[str, Any], candidate_action: dict[str, Any]
) -> dict[str, Any]:
    preimage = candidate_action.get("_multitier_restore_preimage")
    if isinstance(preimage, dict):
        return _restore_param_preimage(preimage)
    return {"status": "error", "error": "numeric candidate lacks restore preimage"}


def _restore_mutation_candidate(
    ctx: "_ActionContext", pending: dict[str, Any], candidate_action: dict[str, Any]
) -> dict[str, Any]:
    return _restore_mutation_preimage(
        ctx, pending.get("candidate_restore"), pending.get("candidate_served_content")
    )


def _restore_structural_candidate(
    ctx: "_ActionContext", pending: dict[str, Any], candidate_action: dict[str, Any]
) -> dict[str, Any]:
    restore_flags = candidate_action.get("_multitier_restore_flags")
    runtime_restore = (
        ctx.lab.apply_flag_experiment(restore_flags)
        if isinstance(restore_flags, dict) and restore_flags
        else {"status": "error", "error": "structural candidate lacks restore flags"}
    )
    attestation = (
        runtime_restore.get("attestation")
        if isinstance(runtime_restore, dict)
        else None
    )
    if (
        isinstance(runtime_restore, dict)
        and runtime_restore.get("status") == "ok"
        and (not isinstance(attestation, dict) or attestation.get("status") != "ok")
    ):
        return {
            **runtime_restore,
            "status": "error",
            "error": "structural restore attestation failed",
        }
    return runtime_restore


_MUTATION_CANDIDATE_TYPES = frozenset({"prompt_mutation", "code_mutation", "gepa_optimize"})
_ROLLBACK_RESTORE_HANDLERS: dict[
    str, Callable[["_ActionContext", dict[str, Any], dict[str, Any]], dict[str, Any]]
] = {
    "numeric_trial": _restore_numeric_candidate,
    "prompt_mutation": _restore_mutation_candidate,
    "code_mutation": _restore_mutation_candidate,
    "gepa_optimize": _restore_mutation_candidate,
    "structural_experiment": _restore_structural_candidate,
}


def _action_rollback(action: dict[str, Any], ctx: _ActionContext):
    to_cp = action.get("to_checkpoint", "production_best")
    mt_state = MultitierState(ctx.state)
    runtime_restore: dict[str, Any] | None = None
    pending = mt_state.pending_validation
    if mt_state.rollback_pending and isinstance(pending, dict):
        candidate_action = pending.get("candidate_action") or {}
        candidate_type = str(candidate_action.get("type") or "")
        restore_handler = _ROLLBACK_RESTORE_HANDLERS.get(candidate_type)
        if restore_handler is None:
            runtime_restore = {
                "status": "error",
                "error": f"unsupported multitier rollback candidate type: {candidate_type}",
            }
        else:
            runtime_restore = restore_handler(ctx, pending, candidate_action)
        if (
            candidate_type in _MUTATION_CANDIDATE_TYPES
            and runtime_restore.get("status") == "external_change"
        ):
            # Fix 2: the file no longer holds the candidate's content, so there is
            # nothing of the candidate to undo and someone else's change must survive.
            # Touch nothing (no preimage write, no checkpoint restore) and retire the
            # candidate loudly.
            reason = "rejected_external_change: " + str(runtime_restore.get("error"))
            mt_state.retire_external_change(
                pending,
                runtime_restore,
                public_pending=_public_pending_copy(pending),
                reason=reason,
            )
            log.error(
                "MULTITIER ROLLBACK NOT APPLIED — %s. The candidate is retired as "
                "rejected_external_change; inspect the file and its history before "
                "re-running anything.",
                reason,
            )
            _raise_rollback_alarm(
                ROLLBACK_EXTERNAL_CHANGE_ALARM_KEY,
                "warning",
                f"AutoPilot multitier rollback skipped: {runtime_restore.get('error')}. "
                "The rejected mutation candidate was NOT restored because its file was "
                "changed by someone else. Review the file, then clear this alarm.",
                {
                    "file": runtime_restore.get("file"),
                    "served_sha256": runtime_restore.get("served_sha256"),
                    "current_sha256": runtime_restore.get("current_sha256"),
                    "candidate": pending.get("candidate"),
                },
            )
            return SkipOutcome("skipped", reason, "rollback"), "structural_lab"
        if runtime_restore.get("status") != "ok":
            reason = f"multitier runtime rollback failed: {runtime_restore}"
            _count_rollback_failure(ctx, reason)
            return (
                SkipOutcome(
                    "skipped",
                    reason,
                    "rollback",
                    bug_corrupted_by="multitier_rollback_failure",
                    bug_corrupted_reason=reason,
                ),
                "structural_lab",
            )
    mutation_candidate = (
        mt_state.rollback_pending
        and isinstance(pending, dict)
        and str((pending.get("candidate_action") or {}).get("type") or "")
        in _MUTATION_CANDIDATE_TYPES
    )
    # Fix 1: a mutation candidate's rollback restores only its own file (above). The
    # checkpoint's prompt copy would overwrite EVERY prompt, including unrelated operator
    # edits, so it is skipped; the rest of the checkpoint restore still runs.
    checkpoint_kwargs = {"restore_prompts": False} if mutation_candidate else {}
    if to_cp == "production_best":
        restore_result = ctx.lab.restore_checkpoint(**checkpoint_kwargs)
    else:
        restore_result = ctx.lab.restore_checkpoint(Path(to_cp), **checkpoint_kwargs)
    if mutation_candidate and isinstance(restore_result, dict) and restore_result.get("status") == "ok":
        # Attest the FINAL on-disk state, after everything the rollback wrote.
        final = _attest_mutation_restore(ctx, pending.get("candidate_restore") or {})
        runtime_restore = {**(runtime_restore or {}), "final_attestation": final}
        if final.get("status") != "ok":
            restore_result = {"status": "error", "error": final.get("error")}
    if mt_state.rollback_pending:
        if not isinstance(restore_result, dict) or restore_result.get("status") != "ok":
            reason = f"multitier rollback failed: {restore_result}"
            _count_rollback_failure(ctx, reason)
            return (
                SkipOutcome(
                    "skipped",
                    reason,
                    "rollback",
                    bug_corrupted_by="multitier_rollback_failure",
                    bug_corrupted_reason=reason,
                ),
                "structural_lab",
            )
        mt_state.clear_after_rollback(restore_result, runtime_restore)
    ctx.gate.reset_failures()
    if os.environ.get("AUTOPILOT_ROLLBACK_FAST_CHECK", "1") == "1":
        # Wave BG-3: the restore is already attested above; a full hybrid (T1)
        # re-eval burned ~12.5 min. T0 (10 sentinels, ~30s) is a liveness check
        # that still yields an EvalResult so journaling stays consistent.
        eval_result = ctx.tower.eval_t0()
    else:
        eval_result = ctx.tower.hybrid_eval()
    return eval_result, "structural_lab"


def _action_distill_knowledge(action: dict[str, Any], ctx: _ActionContext):
    # Evolution Manager: knowledge distillation (no eval, no system change)
    last_n = action.get("last_n", 10)
    if ctx.evo is None or ctx.strategy_store is None:
        log.warning("distill_knowledge requires evo + strategy_store")
        return (
            SkipOutcome(
                "invalid",
                "distill_knowledge unavailable: missing evo or strategy_store",
                "distill_knowledge",
            ),
            "evolution_manager",
        )
    journal_entries = (
        ctx.journal.entries_with_supersessions()
        if hasattr(ctx.journal, "entries_with_supersessions")
        else ctx.journal.all_entries()
    )
    result = ctx.evo.distill(
        journal_entries=journal_entries,
        strategy_store=ctx.strategy_store,
        last_n=last_n,
        trial_id=ctx.state.get("trial_counter", 0),
    )
    log.info("Knowledge distillation: %s", result)
    if isinstance(result, dict) and result.get("status") == "failed":
        reason = result.get("reason") or "unknown failure"
        return (
            SkipOutcome(
                "invalid",
                f"distill_knowledge failed: {reason}",
                "distill_knowledge",
            ),
            "evolution_manager",
        )
    return None, "evolution_manager"


def _action_slot_compact(action: dict[str, Any], ctx: _ActionContext):
    # Expected Attention KV Compression: score and evict KV cache entries
    # Uses the kv_compress module for telemetry, gap guardrails, and structured results.
    port = action.get("port")
    if port is not None and (isinstance(port, bool) or not isinstance(port, int) or port <= 0):
        return (
            SkipOutcome(
                "invalid",
                "slot_compact port must be an explicit TCP port >= 1 or omitted "
                "to compact all generated production slots",
                "slot_compact",
            ),
            "slot_management",
        )

    from kv_compress import compress_slot, auto_compress_all, ea_hybrid_refusal

    slot_id = action.get("slot_id", 0)
    keep_ratio = action.get("keep_ratio", 0.5)
    keep_first = action.get("keep_first", 4)
    scorer = action.get("scorer", "expected_attention")
    # EA-HYBRID-FOLD-GUARD: never EA-compact the hybrid 27B (:8083) without a
    # ladder-approved floor (kv_compress.EA_HYBRID_MIN_KEEP_RATIO). The
    # all-slots path is guarded inside kv_compress.auto_compress_all.
    refusal = ea_hybrid_refusal(port, scorer, keep_ratio)
    if refusal:
        return SkipOutcome("invalid", f"slot_compact: {refusal}", "slot_compact"), "slot_management"
    layer_weights = action.get("layer_weights")
    n_future = action.get("n_future", 128)
    use_covariance = action.get("use_covariance", True)

    if port:
        # Single-port compression
        result = compress_slot(
            port=port,
            slot_id=slot_id,
            keep_ratio=keep_ratio,
            scorer=scorer,
            keep_first=keep_first,
            n_future=n_future,
            use_covariance=use_covariance,
            layer_weights=layer_weights,
        )
        if result.success:
            log.info(
                "KV compact port=%d slot=%d: evicted=%d keep=%.0f%% scorer=%s time=%.1fms",
                port,
                slot_id,
                result.n_evicted,
                keep_ratio * 100,
                scorer,
                result.elapsed_ms,
            )
        else:
            log.warning("KV compact failed on port %d: %s", port, result.error)
    else:
        # Compress all production slots
        results = auto_compress_all(
            threshold=action.get("threshold", 0.80),
            keep_ratio=keep_ratio,
            scorer=scorer,
            keep_first=keep_first,
            n_future=n_future,
            use_covariance=use_covariance,
            layer_weights=layer_weights,
        )
        for role, r in results.items():
            if r and r.success:
                log.info("KV compact %s: evicted=%d", role, r.n_evicted)

    # Evaluate quality after compaction to measure impact
    eval_result = ctx.tower.hybrid_eval()
    return eval_result, "slot_management"


# -----------------------------------------------------------------------------
# Reviewer control-plane actions (H8 AP-5). Plan-generation is default;
# execution is inference-gated. The default (and un-flagged) path enumerates the
# trial plan WITHOUT calling any backend and returns a SkipOutcome carrying the
# summary; the full plan dict is stashed on ctx.state for inspection/tests.
# Screening-tier live execution is wired through screening_tier_runner and still
# requires the documented env flag plus action dry_run=false.
# -----------------------------------------------------------------------------

_REVIEW_POLICY_TRIAL_INFERENCE_ENV = "AUTOPILOT_REVIEW_POLICY_TRIAL_INFERENCE"
_SCREENING_TIER_INFERENCE_ENV = "AUTOPILOT_SCREENING_TIER_INFERENCE"


def _action_review_policy_trial(action: dict[str, Any], ctx: _ActionContext):
    from review_policy_trials import plan_review_policy_trial

    plan, error = plan_review_policy_trial(action)
    if error is not None or plan is None:
        return (
            SkipOutcome("invalid", error or "review_policy_trial: no plan", "review_policy_trial"),
            "review_plane",
        )

    ctx.state["_review_policy_trial_plan"] = plan.to_dict()
    summary = (
        f"review_policy_trial plan: {plan.n_trials} trials over knobs "
        f"{plan.knobs} on corpus slice {plan.corpus_slice.get('corpus_id')}"
        f"/{plan.corpus_slice.get('domain')} (n={plan.corpus_slice.get('n_rows')}); "
        "execution inference-gated"
    )
    log.info("%s", summary)

    dry_run = bool(action.get("dry_run", True))
    if dry_run:
        return SkipOutcome("skipped", summary, "review_policy_trial"), "review_plane"

    if not _env_flag_enabled(_REVIEW_POLICY_TRIAL_INFERENCE_ENV):
        return (
            SkipOutcome(
                "skipped",
                "review_policy_trial live execution is inference-gated; set "
                f"{_REVIEW_POLICY_TRIAL_INFERENCE_ENV}=1 to attempt (still unimplemented). "
                f"Plan enumerated: {summary}",
                "review_policy_trial",
            ),
            "review_plane",
        )

    raise NotImplementedError(
        "review_policy_trial live eval-tower execution is not wired (H8 AP-5 is "
        f"plan-generation only). {_REVIEW_POLICY_TRIAL_INFERENCE_ENV} was set but the "
        "inference path is intentionally unimplemented under the zero-inference "
        "constraint; the enumerated plan is on ctx.state['_review_policy_trial_plan']."
    )


def _action_screening_tier_driver(action: dict[str, Any], ctx: _ActionContext):
    from review_policy_trials import (
        load_corpus_manifest,
        load_pool_gen_output,
        plan_screening_tier,
    )

    pool_gen_path = action.get("pool_gen_path")
    if not pool_gen_path:
        return (
            SkipOutcome(
                "invalid",
                "screening_tier_driver requires 'pool_gen_path' (reviewer_pool_gen.py output)",
                "screening_tier_driver",
            ),
            "review_plane",
        )
    pool_gen_output = load_pool_gen_output(Path(str(pool_gen_path)))
    if not pool_gen_output.get("pairings"):
        return (
            SkipOutcome(
                "invalid",
                f"screening_tier_driver: no pairings loadable from {pool_gen_path!r}",
                "screening_tier_driver",
            ),
            "review_plane",
        )

    corpus_path = action.get("corpus_manifest_path")
    manifest = load_corpus_manifest(Path(str(corpus_path)) if corpus_path else None)
    plan, error = plan_screening_tier(
        pool_gen_output,
        corpus_manifest=manifest,
        per_pairing_n=int(action.get("per_pairing_n", 12)),
        eval_tier=str(action.get("tier", "T0")),
        max_pairings=0,
        domain=action.get("domain"),
    )
    if error is not None or plan is None:
        return (
            SkipOutcome(
                "invalid", error or "screening_tier_driver: no plan", "screening_tier_driver"
            ),
            "review_plane",
        )

    ctx.state["_screening_tier_plan"] = plan.to_dict()
    summary = (
        f"screening_tier plan: {len(plan.queue)} pairings queued (of "
        f"{plan.pairings_considered}) at n={plan.per_pairing_n} {plan.eval_tier} "
        f"on {plan.corpus_slice.get('corpus_id')}/{plan.corpus_slice.get('domain')}; "
        "placement-queue dispatch, inference-gated"
    )
    log.info("%s", summary)

    dry_run = bool(action.get("dry_run", True))
    if dry_run:
        return SkipOutcome("skipped", summary, "screening_tier_driver"), "review_plane"

    if not _env_flag_enabled(_SCREENING_TIER_INFERENCE_ENV):
        return (
            SkipOutcome(
                "skipped",
                "screening_tier_driver live execution is inference-gated; set "
                f"{_SCREENING_TIER_INFERENCE_ENV}=1 to attempt. "
                f"Plan enumerated: {summary}",
                "screening_tier_driver",
            ),
            "review_plane",
        )

    from screening_tier_runner import run_screening_tier

    output_path_raw = action.get("results_path") or action.get("output_path")
    row_ids_path_raw = action.get("row_ids_path") or action.get("row_ids_file")
    result = run_screening_tier(
        plan.to_dict(),
        pool_gen_output,
        corpus_manifest=manifest,
        output_path=Path(str(output_path_raw)) if output_path_raw else None,
        row_ids_path=Path(str(row_ids_path_raw)) if row_ids_path_raw else None,
        cap_per_pairing=int(action.get("cap_per_pairing", 0)),
        max_pairings=int(action.get("max_pairings", 0)),
        prune_unfit=not bool(action.get("no_prune", False)),
        priority=not bool(action.get("no_priority", False)),
        seed=int(action.get("seed", 42)),
    )
    ctx.state["_screening_tier_result"] = result
    mode = str(result.get("mode") or "unknown")
    ran = bool(result.get("inference_ran"))
    n_jobs = int(result.get("n_jobs", 0) or 0)
    return (
        SkipOutcome(
            "skipped",
            f"screening_tier_driver {mode} complete: inference_ran={ran}, n_jobs={n_jobs}",
            "screening_tier_driver",
        ),
        "review_plane",
    )


# -----------------------------------------------------------------------------
# Dispatcher — maps action_type → handler
# -----------------------------------------------------------------------------

_ACTION_HANDLERS = {
    "seed_batch": _action_seed_batch,
    "numeric_trial": _action_numeric_trial,
    "prompt_mutation": _action_prompt_mutation,
    "gepa_optimize": _action_gepa_optimize,
    "code_mutation": _action_code_mutation,
    "structural_experiment": _action_structural_experiment,
    "consult_gate_probe": _action_consult_gate_probe,
    "structural_prune": _action_structural_prune,
    "train_routing_models": _action_train_routing_models,
    "distill_skillbank": _action_distill_skillbank,
    "reset_memories": _action_reset_memories,
    "deep_eval": _action_deep_eval,
    "rollback": _action_rollback,
    "distill_knowledge": _action_distill_knowledge,
    "slot_compact": _action_slot_compact,
    # Reviewer control-plane actions (H8 AP-5) — plan-generation, inference-gated.
    "review_policy_trial": _action_review_policy_trial,
    "screening_tier_driver": _action_screening_tier_driver,
}


# -----------------------------------------------------------------------------
# Dirty-tree fence — never let a file-mutating action commit (or even write on
# top of) pre-existing uncommitted work in its commit target.
#
# The forge stages differently per path, so the guard scope differs:
#   * code_mutation -> `git add <single file>`  => check that one file
#     or, for mutation=new_file, check the parent directory that will receive
#     the untracked file (the target itself does not exist yet)
#   * prompt_mutation / gepa_optimize
#                   -> `git add <prompts dir>`  => check the WHOLE prompts dir
#     (a dirty *sibling* prompt would otherwise be swept into the commit).
#   * structural_prune -> direct write to one prompt file => check that file
# Fires regardless of auto_commit (a mutation must not write over unrelated
# uncommitted work either) and fails CLOSED: any git error => treat as dirty
# and skip the mutation rather than risk committing someone else's work.
# -----------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PROMPTS_DIR = _REPO_ROOT / "orchestration" / "prompts"
_CODE_FILE_MUTATORS = {"code_mutation"}
_PROMPT_DIR_MUTATORS = {"prompt_mutation", "gepa_optimize"}
_PROMPT_FILE_MUTATORS = {"structural_prune"}


def _pathspec_pending_change_report(pathspec: Path) -> tuple[bool, str]:
    """Return (is_dirty, evidence) for pending changes under ``pathspec``.

    Fail-closed: git errors are dirty. The evidence string is intentionally
    short because it is surfaced in AutoPilot skip reasons.
    """
    path_text = str(pathspec)
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--", path_text],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:  # noqa: BLE001 — fail closed on any git/subprocess error
        return True, f"pathspec={path_text}; git status raised {type(exc).__name__}: {exc}"
    if result.returncode != 0:
        stderr = result.stderr.strip() or "<no stderr>"
        return (
            True,
            f"pathspec={path_text}; git status rc={result.returncode}; stderr={stderr[:500]}",
        )
    status = result.stdout.strip()
    if status:
        lines = status.splitlines()
        sample = "\\n".join(lines[:8])
        if len(lines) > 8:
            sample += f"\\n... +{len(lines) - 8} more"
        return True, f"pathspec={path_text}; git status reported:\\n{sample}"
    return False, f"pathspec={path_text}; git status clean"


def _pathspec_has_pending_changes(pathspec: Path) -> bool:
    """True if ``git status --porcelain`` reports any change (modified, staged,
    or untracked) under ``pathspec``. Fail-closed: returns True on git error."""
    return _pathspec_pending_change_report(pathspec)[0]


def _mutation_dirty_target_reason(action: dict[str, Any]) -> str | None:
    """Return a skip reason if a file-mutating action would commit pre-existing
    uncommitted changes in its commit target; ``None`` if the action is
    non-mutating or its target is clean."""
    action_type = action.get("type", "")
    if action_type in _CODE_FILE_MUTATORS:
        target = action.get("file", "")
        if not target:
            return None  # missing-file is handled by the scope validator
        path = (_REPO_ROOT / target).resolve()
        pathspec = path.parent if action.get("mutation") == "new_file" else path
        is_dirty, evidence = _pathspec_pending_change_report(pathspec)
        if is_dirty:
            return (
                f"{action_type} target '{target}' has pre-existing uncommitted "
                "changes; skipping to avoid committing unrelated work "
                f"({evidence})"
            )
    elif action_type in _PROMPT_DIR_MUTATORS:
        # The prompt commit path stages the whole prompts dir, so any dirty
        # sibling prompt would be swept in — check the entire directory.
        is_dirty, evidence = _pathspec_pending_change_report(_PROMPTS_DIR)
        if is_dirty:
            return (
                f"{action_type} would stage the whole prompts dir, which has "
                "pre-existing uncommitted changes; skipping to avoid committing "
                f"unrelated work ({evidence})"
            )
    elif action_type in _PROMPT_FILE_MUTATORS:
        target = action.get("file", "")
        if not target:
            return None  # missing-file is handled by the scope validator
        path = (_PROMPTS_DIR / target).resolve()
        is_dirty, evidence = _pathspec_pending_change_report(path)
        if is_dirty:
            return (
                f"{action_type} target '{target}' has pre-existing uncommitted "
                "changes; skipping to avoid overwriting unrelated work "
                f"({evidence})"
            )
    return None


def _is_forced_seq_candidate_replay(
    action: dict[str, Any],
    state: dict[str, Any],
) -> bool:
    """Return True for the exact W8 replay action forced for the current trial."""
    marker = state.get("seq_candidate_replay_forced")
    if not isinstance(marker, dict):
        return False
    if marker.get("action") != action:
        return False
    try:
        marker_trial = int(marker.get("trial_id"))
        current_trial = int(state.get("trial_counter"))
    except (TypeError, ValueError):
        return False
    return marker_trial == current_trial


def _is_forced_rotation_anchor(
    action: dict[str, Any],
    state: dict[str, Any],
) -> bool:
    """Return True for the exact rotation-anchor deep_eval forced for the current trial."""
    if set(action) != {"type", "tier", "rotation_anchor", "rotation"}:
        return False
    tier = action.get("tier")
    rot = action.get("rotation")
    if (
        action.get("type") != "deep_eval"
        or isinstance(tier, bool)
        or tier != 1
        or action.get("rotation_anchor") is not True
        or isinstance(rot, bool)
        or not isinstance(rot, int)
        or rot < 0
    ):
        return False
    marker = state.get("rotation_anchor_forced")
    if not isinstance(marker, dict) or marker.get("action") != action:
        return False
    try:
        marker_trial = int(marker.get("trial_id"))
        current_trial = int(state.get("trial_counter"))
    except (TypeError, ValueError):
        return False
    return marker_trial == current_trial


def validate_restart_class_dispatch(
    action: dict[str, Any],
    *,
    capability_row: dict[str, Any] | None = None,
    capability_registry: list[dict[str, Any]] | None = None,
    state: dict[str, Any] | None = None,
    smoke_check: Any | None = None,
    affected_roles: list[str] | None = None,
    reload_runner: Any | None = None,
    wait_for_health_fn: Any | None = None,
    autopilot_state_path: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Enforce batched restart-class trial_protocol at the dispatch gate.

    Returns ``(restart_protocol_context, error_reason)``.
    Non-restart capabilities return ``(None, None)``.
    Strict validation: explicit ``affected_roles`` and callable ``smoke_check``
    are mandatory whenever a capability row declares a restart applicator or
    ``batched_restart`` protocol — restart scope is NEVER inferred.
    """
    from src.registry.capability_registry import (
        get_capability_row,
        resolve_capability_for_action,
    )

    state_dict = state if isinstance(state, dict) else {}
    cap_row = capability_row
    if cap_row is None:
        explicit_cap_id = str(action.get("capability_id") or "").strip()
        if explicit_cap_id:
            cap_row = get_capability_row(explicit_cap_id, capability_registry)
            if cap_row is None:
                return None, f"unknown capability_id {explicit_cap_id!r}"
        else:
            cap_row = resolve_capability_for_action(action, capability_registry)

    if cap_row is None:
        return None, None

    applicator = str(cap_row.get("applicator") or "")
    trial_protocol = cap_row.get("trial_protocol")
    if applicator not in {"role_restart", "stack_restart"} and not isinstance(
        trial_protocol, dict
    ):
        return None, None

    if not isinstance(trial_protocol, dict) or trial_protocol.get("class") != "batched_restart":
        return (
            None,
            f"capability {cap_row.get('id')!r} restart applicator requires batched_restart trial_protocol",
        )

    raw_affected = (
        affected_roles
        if affected_roles is not None
        else action.get("affected_roles")
        if "affected_roles" in action
        else state_dict.get("_restart_affected_roles")
    )
    if raw_affected is None or not isinstance(raw_affected, (list, tuple)):
        return (
            None,
            "batched restart-class trial rejected: explicit affected_roles required "
            "(never infer restart scope)",
        )
    cleaned_affected = [str(r).strip() for r in raw_affected if str(r).strip()]
    if not cleaned_affected:
        return (
            None,
            "batched restart-class trial rejected: explicit affected_roles must be non-empty "
            "(never infer restart scope)",
        )

    smoke_hook = (
        smoke_check
        if smoke_check is not None
        else action.get("smoke_check")
        or action.get("smoke_hook")
        or state_dict.get("_restart_smoke_check")
    )
    if smoke_hook is None or not callable(smoke_hook):
        return (
            None,
            "batched restart-class trial rejected: explicit callable smoke_check hook required",
        )

    role = str(action.get("role") or state_dict.get("_restart_role") or "").strip()
    if not role and isinstance(action.get("params"), dict):
        try:
            from config_applicator import (
                AP3_ROLE_RESTART_KNOB_SPECS,
                _AP3_ROLE_RESTART_BY_APPLY_KEY,
                normalize_ap3_role_restart_params,
            )
        except ImportError:
            from scripts.autopilot.config_applicator import (
                AP3_ROLE_RESTART_KNOB_SPECS,
                _AP3_ROLE_RESTART_BY_APPLY_KEY,
                normalize_ap3_role_restart_params,
            )
        param_roles: set[str] = set()
        for key in normalize_ap3_role_restart_params(dict(action["params"])):
            spec = AP3_ROLE_RESTART_KNOB_SPECS.get(key) or _AP3_ROLE_RESTART_BY_APPLY_KEY.get(key)
            if spec is not None:
                param_roles.add(spec.role)
        if len(param_roles) == 1:
            role = next(iter(param_roles))
    if not role:
        return (
            None,
            "batched restart-class trial rejected: explicit target role required "
            "(never infer restart scope)",
        )
    if role not in cleaned_affected:
        return (
            None,
            f"batched restart-class trial rejected: target role {role!r} missing from "
            f"explicit affected_roles {cleaned_affected!r}",
        )

    min_trials = int(trial_protocol.get("min_trials") or 1)
    n_trials = (
        action.get("n_trials")
        if "n_trials" in action
        else state_dict.get("_restart_n_trials")
    )
    if type(n_trials) is not int or n_trials < min_trials:
        return (
            None,
            f"batched restart-class trial rejected: capability {cap_row.get('id')!r} "
            f"requires n_trials >= {min_trials} (got {n_trials!r})",
        )

    restore_after_batch = action.get(
        "restore_after_batch", state_dict.get("_restart_restore_after_batch", True)
    )
    if trial_protocol.get("restore_after_batch") is True and restore_after_batch is not True:
        return (
            None,
            "batched restart-class trial rejected: restore_after_batch=True is required",
        )

    return (
        {
            "capability_row": cap_row,
            "role": role,
            "affected_roles": cleaned_affected,
            "smoke_check": smoke_hook,
            "n_trials": n_trials,
            "restore_after_batch": bool(restore_after_batch),
            "pause_dispatch": state_dict.get("_restart_pause_dispatch"),
            "dispatch_pause_grace_s": float(
                state_dict.get("_restart_pause_grace_s", 0.0) or 0.0
            ),
            "autopilot_state_path": (
                autopilot_state_path
                or (
                    Path(str(state_dict["_restart_autopilot_state_path"]))
                    if state_dict.get("_restart_autopilot_state_path")
                    else None
                )
            ),
            "registry_path": (
                registry_path
                or (
                    Path(str(state_dict["_restart_registry_path"]))
                    if state_dict.get("_restart_registry_path")
                    else None
                )
            ),
            "reload_runner": reload_runner or state_dict.get("_restart_reload_runner"),
            "wait_for_health_fn": (
                wait_for_health_fn or state_dict.get("_restart_wait_for_health_fn")
            ),
        },
        None,
    )


def dispatch_action(
    action: dict[str, Any],
    seeder: "Seeder | None" = None,
    swarm: "NumericSwarm | None" = None,
    forge: "PromptForge | None" = None,
    lab: "StructuralLab | None" = None,
    tower: "EvalTower | None" = None,
    gate: SafetyGate | None = None,
    archive: "ParetoArchive | None" = None,
    journal: "ExperimentJournal | None" = None,
    state: dict[str, Any] | None = None,
    strategy_store: "StrategyStore | None" = None,
    evo: "EvolutionManager | None" = None,
    watcher: Any | None = None,
    allowed_action_types: Iterable[str] | None = None,
    *,
    ctx: "_ActionContext | None" = None,
    capability_registry: list[dict[str, Any]] | None = None,
    restart_smoke_check: Any | None = None,
    restart_affected_roles: list[str] | None = None,
    reload_runner: Any | None = None,
    wait_for_health_fn: Any | None = None,
    autopilot_state_path: Path | None = None,
    registry_path: Path | None = None,
    settings: "AutopilotSettings | None" = None,
    seq_hooks: Mapping[str, Callable[..., Any]] | None = None,
) -> tuple[EvalResult | SkipOutcome | None, str]:
    """Execute an action and return (eval_result, species_name).

    The first element is an ``EvalResult`` for a metric-collecting trial, a
    ``SkipOutcome`` for an action that failed validation or was dropped by a
    dispatcher guard (so the main loop gets the reason as residue), or ``None``
    for a handler that ran a side effect but collected no metrics (meta no-op).

    B3-11: Callers may pass a pre-built ``ctx=_ActionContext(...)`` instead of
    the 12 individual species/state arguments.

    `watcher`: OrchestratorWatcher (Phase 5). When non-None, action handlers
    that issue /chat traffic (seed_batch + variants) use it to detect operator
    reloads of the orchestrator or llama-servers and retry inline. None
    preserves pre-Phase-5 behavior exactly.
    """
    if ctx is not None:
        state = ctx.state
    action_type = action.get("type", "")
    if allowed_action_types is not None:
        allowed = {str(item) for item in allowed_action_types if str(item)}
        if action_type not in allowed:
            reason = (
                f"action type {action_type!r} is not in the active live-loop "
                "allowlist; keep it in the shadow lane until action availability "
                "promotes it for dispatch"
            )
            log.warning("Live-loop allowlist: %s", reason)
            return SkipOutcome("skipped", reason, action_type), action_type

    if action_type == "numeric_trial" and action.get("surface") in suppressed_numeric_surfaces():
        surface = action.get("surface")
        reason = f"operator suppresses numeric surface: {surface}"
        log.warning("Numeric surface suppression: %s", reason)
        return SkipOutcome("skipped", reason, action_type), action_type

    # AP-9: Single-variable scope enforcement. Forced W8 candidate replays are
    # exact re-measurements of a journaled NumericSwarm candidate, not a new
    # planner-proposed multi-knob experiment.
    if _is_forced_seq_candidate_replay(action, state):
        log.info(
            "AP-9 scope check bypassed for forced seq candidate replay (trial=%s)",
            state.get("trial_counter"),
        )
    elif _is_forced_rotation_anchor(action, state):
        log.info(
            "AP-9 scope check bypassed for forced rotation anchor (trial=%s, rotation=%s)",
            state.get("trial_counter"),
            action.get("rotation"),
        )
    else:
        scope_err = validate_single_variable(action)
        if scope_err:
            log.warning("AP-9 scope violation: %s — skipping trial", scope_err)
            return SkipOutcome(
                "skipped", f"AP-9 scope violation: {scope_err}", action_type
            ), action_type
    # Dirty-tree fence (see _mutation_dirty_target_reason): a file-mutating
    # action must never commit — or write over — pre-existing uncommitted work.
    dirty_reason = _mutation_dirty_target_reason(action)
    if dirty_reason:
        log.warning("Dirty-tree fence: %s — skipping trial", dirty_reason)
        return SkipOutcome("skipped", f"Dirty-tree fence: {dirty_reason}", action_type), action_type

    restart_protocol, restart_err = validate_restart_class_dispatch(
        action,
        capability_registry=capability_registry,
        state=state,
        smoke_check=restart_smoke_check,
        affected_roles=restart_affected_roles,
        reload_runner=reload_runner,
        wait_for_health_fn=wait_for_health_fn,
        autopilot_state_path=autopilot_state_path,
        registry_path=registry_path,
    )
    if restart_err:
        log.warning("Restart-class dispatch gate: %s", restart_err)
        return SkipOutcome("invalid", restart_err, action_type), action_type

    log.info("Dispatching action: %s", action_type)

    handler = _ACTION_HANDLERS.get(action_type)
    if handler is None:
        log.warning("Unknown action type: %s", action_type)
        return SkipOutcome("skipped", f"unknown action type: {action_type}", action_type), "unknown"

    if ctx is None:
        ctx = _ActionContext(
            seeder=seeder,
            swarm=swarm,
            forge=forge,
            lab=lab,
            tower=tower,
            gate=gate,
            archive=archive,
            journal=journal,
            state=state,
            strategy_store=strategy_store,
            evo=evo,
            watcher=watcher,
            restart_protocol=restart_protocol,
            settings=settings,
            seq_hooks=seq_hooks,
        )
    else:
        ctx = replace(
            ctx,
            restart_protocol=restart_protocol,
            settings=settings if settings is not None else ctx.settings,
            seq_hooks=seq_hooks if seq_hooks is not None else ctx.seq_hooks,
        )
    if hasattr(ctx.tower, "set_trial_context"):
        ctx.tower.set_trial_context(ctx.state.get("trial_counter"))
    rigor_on = _bsv2_rigor_prepare(ctx)
    ctx.lh = _lh_prepare(action, ctx)
    try:
        outcome = handler(action, ctx)
    finally:
        if rigor_on:
            ctx.tower.bsv2_exclude_qids = None
    _lh_stamp(outcome, ctx)
    if rigor_on:
        _bsv2_rigor_note_eval(ctx, outcome[0] if isinstance(outcome, tuple) else outcome)
    return outcome


def _bsv2_rigor_prepare(ctx: _ActionContext) -> bool:
    """AP-BSV2-RIGOR-STATE: populate ``ctx.state["bsv2_rigor"]`` and partition the accept draw.

    Active only with both ``AUTOPILOT_BSV2_ACCEPT_GATE`` and ``AUTOPILOT_BSV2_ACCEPT_RIGOR`` on. The proposal batch
    is the qid set of the previous eval the proposer's traces came from (``state["bsv2_rigor"]["proposal_qids"]``,
    recorded by ``_bsv2_rigor_note_eval``); unknown with non-empty traces fails closed (None). The sealed split is a
    hash split of the question pool, kept across rounds. The tower draw then excludes proposal and sealed qids, so
    baseline and candidate arms share one accept partition disjoint from both. Never raises into the loop.
    """
    if not (_env_flag_enabled(_BSV2_ACCEPT_GATE_ENV) and _env_flag_enabled(_BSV2_ACCEPT_RIGOR_ENV)):
        return False
    try:
        import bsv2_accept_rigor as rigor

        cur = rigor.ensure_state(ctx.state)
        proposal = cur.get("proposal_qids")
        if proposal is None and not ctx.state.get("last_traces"):
            proposal = []  # nothing was shown to the proposer yet: a known-empty batch, not an unknown one
        pool_qids = None
        if not cur.get("sealed_qids"):
            import eval_tower as _et

            pool = ctx.tower._load_pool() or {}
            pool_qids = [_et._question_result_qid(q) for qs in pool.values() for q in qs]
        unit = os.environ.get("AUTOPILOT_BSV2_BUDGET_UNIT", "").strip() or cur["budget"].get("unit") or "rollouts"
        raw_limit = os.environ.get("AUTOPILOT_BSV2_BUDGET_LIMIT", "").strip()
        limit = float(raw_limit) if raw_limit else (cur["budget"].get("limit") or 5000.0)
        rigor.populate_state(
            ctx.state,
            proposal_qids=proposal,
            pool_qids=pool_qids,
            sealed_fraction=float(os.environ.get("AUTOPILOT_BSV2_SEALED_FRACTION", "0.2") or 0.2),
            budget_unit=unit,
            budget_limit=limit,
        )
        _bsv2_seal_alfworld_test_split(ctx)
        ctx.tower.bsv2_exclude_qids = rigor.accept_exclusions(ctx.state["bsv2_rigor"])
        return True
    except Exception as exc:  # noqa: BLE001 - state stays as-is; R1 then fails closed
        log.warning("BSV-2 rigor state population failed (%s); gate fails closed", exc)
        return False


def _bsv2_seal_alfworld_test_split(ctx: _ActionContext) -> None:
    """AP-ALFWORLD-SUITE R3: with the ALFWorld slice on, every qid of the sealed TEST split ``new_std`` joins
    ``sealed_qids``. The slice never draws from it; this makes any such qid in an accept eval an R3 blocker.
    Flag off: nothing is read or changed. A missing split file is logged, not fatal (the slice is then unavailable)."""
    import alfworld_suite

    if not alfworld_suite.flag_on():
        return
    try:
        test_qids = alfworld_suite.sealed_qids(alfworld_suite.config_from_env())
    except (OSError, ValueError, KeyError) as exc:
        log.warning("ALFWorld sealed split unreadable (%s); R3 seal not extended", exc)
        return
    cur = ctx.state["bsv2_rigor"]
    cur["sealed_qids"] = sorted(set(cur.get("sealed_qids") or []) | set(test_qids))


def _bsv2_rigor_note_eval(ctx: _ActionContext, result: Any) -> None:
    """The eval just run becomes the next round's proposal batch (its traces feed the next proposer)."""
    qids = [str(r.get("qid")) for r in (getattr(result, "question_results", None) or []) if r.get("qid")]
    if qids:
        ctx.state["bsv2_rigor"]["proposal_qids"] = sorted(set(qids))
