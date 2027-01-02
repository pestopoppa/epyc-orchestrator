"""Species 1 — NumericSwarm: Optuna multi-objective optimization with hot-swap.

Defines parameter surfaces from config/models.py, uses NSGA-II for
multi-objective search, and cluster-based robust selection.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

log = logging.getLogger("autopilot.numeric_swarm")

ORCH_ROOT = Path(__file__).resolve().parents[3]
OPTUNA_DB = ORCH_ROOT / "orchestration" / "optuna_study.db"


@dataclass
class ParamSpec:
    name: str
    low: float
    high: float
    param_type: str = "float"  # "float" or "int"
    log_scale: bool = False


# ── Parameter surfaces ───────────────────────────────────────────

SURFACES: dict[str, list[ParamSpec]] = {
    # Default 0 ("off"); 0=off, 1=shadow, 2=0.01, 3=0.02, 4=0.05 (certified manifest thresholds; default-off)
    "stopharm.alpha": [ParamSpec("stopharm.alpha", 0, 4, "int")],
    "dm_v7.lambda": [ParamSpec("dm_v7.lambda", 0.0, 0.25, "float")],  # Default 0.002
    "repl.coder_turn_token_cap": [ParamSpec("repl.coder_turn_token_cap", 1024, 4096, "int")],  # Default 2560
    "thinking.frontdoor_hard_budget": [ParamSpec("thinking.frontdoor_hard_budget", 256, 1536, "int")],  # Default 768
    "delegation.ds41f_concise_effort": [ParamSpec("delegation.ds41f_concise_effort", 10, 35, "int")],  # Default 20
    "delegation.ds41f_concise_budget_tokens": [ParamSpec("delegation.ds41f_concise_budget_tokens", 768, 2560, "int")],  # Default 1024
    "delegation.ds41f_deep_effort": [ParamSpec("delegation.ds41f_deep_effort", 20, 60, "int")],  # Default 30
    "delegation.ds41f_deep_budget_tokens": [ParamSpec("delegation.ds41f_deep_budget_tokens", 1024, 3584, "int")],  # Default 1792
    "delegation.ds41f_queue_concise_depth": [ParamSpec("delegation.ds41f_queue_concise_depth", 1, 5, "int")],  # Default 2
    "delegation.synthesis_queue_offload_depth": [ParamSpec("delegation.synthesis_queue_offload_depth", 1, 6, "int")],  # Default 2
    "dm.lora_temperature": [ParamSpec("dm.lora_temperature", 1.0, 4.0, "float")],  # Default 2.12
    "dm.post_frontdoor_threshold": [ParamSpec("dm.post_frontdoor_threshold", 0.4, 0.85, "float")],  # Default 0.62
    "dm.post_specialist_threshold": [ParamSpec("dm.post_specialist_threshold", 0.45, 0.9, "float")],  # Default 0.78
    "dm.fast_worker_threshold": [ParamSpec("dm.fast_worker_threshold", 0.55, 0.96, "float")],  # Default 0.78
    "dm.post_specialist_max_busy": [ParamSpec("dm.post_specialist_max_busy", 1, 4, "int")],  # Default 3
    "dm.post_frontdoor_arch_threshold": [ParamSpec("dm.post_frontdoor_arch_threshold", 0.70, 0.99, "float")],  # Default 0.99
    "pandora_voi.cost_g": [ParamSpec("pandora_voi.cost_g", 0.005, 0.2, "float")],  # Default 0.025
    "pandora_voi.sigma_scale": [ParamSpec("pandora_voi.sigma_scale", 0.25, 2.0, "float")],  # Default 1.0
    "corvus.max_files": [ParamSpec("corvus.max_files", 4, 32, "int")],  # Default 12
    "verify_monitor.max_interventions": [ParamSpec("verify_monitor.max_interventions", 1, 6, "int")],  # Default 2
    "delegation.coder_reasoning_budget": [ParamSpec("delegation.coder_reasoning_budget", 0, 2048, "int")],  # Default 768
    "delegation.architect_synthesis_min_tokens": [ParamSpec("delegation.architect_synthesis_min_tokens", 256, 2048, "int")],  # Default 1024
    "delegation.ds41f_architect_effort": [ParamSpec("delegation.ds41f_architect_effort", 15, 75, "int")],  # Default 20
    "delegation.ds41f_architect_budget_tokens": [ParamSpec("delegation.ds41f_architect_budget_tokens", 512, 3584, "int")],  # Default 2048
    "delegation.ds41f_max_unclosed_think_chars": [ParamSpec("delegation.ds41f_max_unclosed_think_chars", 2048, 10240, "int")],  # Default 6144
    "delegation.ds41f_synthesis_budget_tokens": [ParamSpec("delegation.ds41f_synthesis_budget_tokens", 512, 2048, "int")],  # Default 1280
    "delegation.specialist_turn_n_tokens_default": [ParamSpec("delegation.specialist_turn_n_tokens_default", 256, 2048, "int")],  # Default 1024
    "delegation.min_synthesis_remaining_s": [ParamSpec("delegation.min_synthesis_remaining_s", 30.0, 180.0, "float")],  # Default 120.0
    "memrl_retrieval": [
        ParamSpec("memrl_retrieval.q_weight", 0.3, 0.95),
        ParamSpec("memrl_retrieval.min_similarity", 0.1, 0.6),
        ParamSpec("memrl_retrieval.min_q_value", 0.1, 0.6),
        ParamSpec("memrl_retrieval.confidence_threshold", 0.3, 0.9),
        ParamSpec("memrl_retrieval.semantic_k", 5, 50, "int"),
        ParamSpec("memrl_retrieval.prior_strength", 0.05, 0.5),
    ],
    "think_harder": [
        ParamSpec("think_harder.min_expected_roi", 0.005, 0.1),
        ParamSpec("think_harder.token_budget_min", 512, 4096, "int"),
        ParamSpec("think_harder.token_budget_max", 2048, 8192, "int"),
        ParamSpec("think_harder.cot_roi_threshold", 0.1, 0.7),
    ],
    "chat_pipeline": [
        ParamSpec("chat.try_cheap_first_q_threshold", 0.3, 0.9),
        ParamSpec("chat.direct_default_max_tokens", 1024, 6144, "int"),
        ParamSpec("chat.long_doc_min_chars", 6000, 32000, "int"),  # Default 12000
    ],
    "chat_long_context": [
        # Above 26k, medium-long documents cannot explore the long-context path.
        ParamSpec("chat.long_context_threshold_chars", 12000, 26000, "int"),
    ],
    "chat_summarization": [
        ParamSpec("chat.summarization_threshold_tokens", 3000, 30000, "int"),
    ],
    "chat_review_skip": [
        ParamSpec("chat.review_skip_q_threshold", 0.45, 0.80),
    ],
    "monitor": [
        ParamSpec("monitor.entropy_threshold", 2.0, 6.0),
        ParamSpec("monitor.repetition_threshold", 0.1, 0.6),
        ParamSpec("monitor.entropy_spike_threshold", 1.0, 4.0),
    ],
    "escalation": [
        ParamSpec("escalation.max_retries", 1, 5, "int"),
        ParamSpec("escalation.max_escalations", 1, 5, "int"),
    ],
    "repl_executor": [
        # Sweep the REPL per-turn token cap (Fast-RLM truncation eval, originally
        # deferred in 01-fast-rlm-budget-controls.md §4). Range covers our default
        # (768) and reaches up to 4096 to test whether more headroom helps complex
        # REPL turns, and down to 256 to test the fast-rlm "aggressive truncation"
        # hypothesis. Note: when difficulty_signal mode == "enforce" the band-
        # adaptive budgets dominate; this knob sweeps the flat-cap path that runs
        # outside enforce-mode.
        ParamSpec("repl.turn_token_cap", 256, 4096, "int"),
        # Sibling: frontdoor REPL turn cap when tool_required=False. Default 768
        # (env: ORCHESTRATOR_FRONTDOOR_REPL_NON_TOOL_N_TOKENS). Same band-adaptive
        # bypass caveat applies.
        ParamSpec("repl.frontdoor_non_tool_token_cap", 256, 4096, "int"),
    ],
    "repl_budget": [
        # Fast-RLM REPL execution count cap. Default 30. Feature-flag-gated by
        # `worker_call_budget`; sweep is meaningful only when that flag is on.
        ParamSpec("repl.worker_call_budget_cap", 5, 100, "int"),
        # Fast-RLM aggregate completion-token cap per task. Default 200,000.
        # Feature-flag-gated by `task_token_budget`. Range probes both
        # aggressive (50K — forces tight reasoning) and conservative (500K).
        ParamSpec("repl.task_token_budget_cap", 50000, 500000, "int"),
    ],
    "codemode_bounds": [
        # Flag surface 2026-11-18. Env-backed (env_restart: a cheap API reload). The per-snippet tool-call cap
        # (default 1000) is a runaway-loop bound, not a quality lever: the lower edge stays at 100 so a batch loop of
        # ~200 items x read+write still fits; 0 (= unbounded) is outside the range on purpose. The regeneration cap
        # (default 8) bounds REPL turns that failed and were regenerated; 0 (= off) is outside the range.
        ParamSpec("codemode.max_tool_calls", 100, 2000, "int"),
        ParamSpec("codemode.max_regenerations", 2, 16, "int"),
        # Meaningful only while repl_turn_memory is on (the same convention as repl.worker_call_budget_cap).
        ParamSpec("codemode.turn_memory_n", 1, 8, "int"),
        # Meaningful only while codemode_guards is on (intake-2789).
        ParamSpec("codemode.per_tool_call_cap", 3, 100, "int"),
        ParamSpec("codemode.output_max_chars", 512, 32768, "int"),
    ],
    "tool_selector_picker": [
        # Meaningful only while tool_selector (+ repl_embedding_pool) is on. Recall-sensitive: watch the picker's
        # proxy_recall (logs/tool_selector_events.jsonl) alongside the task score; see program.md Tier 2.
        ParamSpec("tool_selector.k", 4, 16, "int"),
        ParamSpec("tool_selector.k_min", 2, 8, "int"),
        ParamSpec("tool_selector.k_max", 6, 24, "int"),
        ParamSpec("tool_selector.family_cap", 1, 6, "int"),
    ],
    "thinking_headroom": [
        # Meaningful only while thinking_budget_headroom (+ repl_thinking_budget) is on. Answer tokens kept free of
        # thinking: below ~64 the answer itself truncates, above ~1024 it starves thinking on small caps.
        ParamSpec("thinking.answer_floor_tokens", 64, 1024, "int"),
    ],
    "pdf_lighton": [
        # Pages in flight against the LightOnOCR aux server, which runs -np 4: above 4 only queues.
        ParamSpec("pdf.lighton_concurrency", 1, 4, "int"),
    ],
    "kv_compaction": [
        # Expected-Attention KV cache compression knobs (autopilot program.md
        # Tier 4.5). Applied via kv_compress.compress_slot() — NOT env-restart.
        # keep_ratio: fraction of KV entries to KEEP per compaction. Safe range
        # [0.50, 0.90]; below 0.25 format degrades. Lower bound capped at 0.25
        # so autopilot does not sample the catastrophic cliff zone.
        # Hybrid 27B (:8083) is excluded for EA regardless of keep_ratio: the
        # guard lives in kv_compress.compress_slot (the single chokepoint used
        # by config_applicator.KvCompactionApplicator and slot_compact), so no
        # candidate can bypass it. See EA-HYBRID-FOLD-GUARD.
        ParamSpec("kv.keep_ratio", 0.25, 0.90, "float"),
        # Sink tokens never evicted. Default 4. Protects system prompt.
        ParamSpec("kv.keep_first", 2, 16, "int"),
        # Future positions for RoPE averaging in EA scoring. Default 128.
        # Higher = more stable scores, slower.
        ParamSpec("kv.n_future", 64, 1024, "int"),
    ],
    "gpu_placement_policy": [
        # AXA-3 class-3 GPU placement/teleport policy knobs. These remain
        # default-off policy parameters: NumericSwarm can tune the thresholds and
        # lease weights, but it cannot flip placement_policy.teleport_enabled.
        ParamSpec("placement_policy.long_running_trigger_tokens", 0, 4096, "int"),
        ParamSpec("placement_policy.rate_window_tokens", 16, 1024, "int"),
        ParamSpec("placement_policy.min_resident_remaining_tokens", 64, 1024, "int"),
        ParamSpec("placement_policy.min_speedup", 1.0, 4.0, "float"),
        ParamSpec("placement_policy.lease_interactive_weight", 0.0, 4.0, "float"),
        ParamSpec("placement_policy.lease_batch_weight", 0.0, 4.0, "float"),
        ParamSpec("placement_policy.lease_eval_weight", 0.0, 4.0, "float"),
    ],
    "review_plane": [
        # RPK-SURFACE: reviewer control-plane class-1 numeric knobs declared in
        # orchestration/review_plane_knobs.yaml. Names are the apply keys
        # (`delegation.*`, env_restart via ENV_PARAMS["delegation"]); bounds mirror
        # config_applicator.REVIEW_PLANE_KNOB_SPECS. Bool knobs are not swept (numeric
        # surface). Absent a trial the knob defaults stay in force (behavior unchanged).
        ParamSpec("delegation.review_trigger_complexity_threshold", 0, 3, "int"),
        ParamSpec("delegation.max_review_iterations", 1, 5, "int"),
        ParamSpec("delegation.reminder_cadence", 0, 50, "int"),
        ParamSpec("delegation.review_majority_k", 1, 5, "int"),
        ParamSpec("delegation.request_evidence_round_budget", 0, 3, "int"),
        ParamSpec("delegation.review_token_multiplier", 1.0, 5.0, "float"),
        ParamSpec("delegation.review_near_band_width", 0.0, 0.5, "float"),
    ],
    "spec_decode_role_restart": [
        # AP-3 class-2 launch knobs. These are expensive role-restart params:
        # apply_params classifies them as role_restart and live application is
        # gated separately. Categorical spec-type and KV-profile choices are not
        # NumericSwarm floats; they stay explicit quality-gated action params.
        ParamSpec("role_restart.frontdoor_draft_max", 1, 8, "int"),
        ParamSpec("role_restart.frontdoor_draft_min", 0, 8, "int"),
        ParamSpec("role_restart.frontdoor_draft_p_min", 0.0, 0.5, "float"),
        ParamSpec("role_restart.frontdoor_draft_p_split", 0.0, 1.0, "float"),
        ParamSpec("role_restart.frontdoor_ngram_mod_n_min", 0, 1024, "int"),
        ParamSpec("role_restart.frontdoor_ngram_mod_n_max", 0, 1024, "int"),
        ParamSpec("role_restart.frontdoor_ngram_mod_n_match", 1, 1024, "int"),
        ParamSpec("role_restart.worker_draft_max", 1, 8, "int"),
        ParamSpec("role_restart.worker_draft_min", 0, 8, "int"),
        ParamSpec("role_restart.worker_draft_p_min", 0.0, 0.5, "float"),
        ParamSpec("role_restart.worker_draft_p_split", 0.0, 1.0, "float"),
        ParamSpec("role_restart.worker_threads_draft", 1, 96, "int"),
        ParamSpec("role_restart.worker_ngram_mod_n_min", 0, 1024, "int"),
        ParamSpec("role_restart.worker_ngram_mod_n_max", 0, 1024, "int"),
        ParamSpec("role_restart.worker_ngram_mod_n_match", 1, 1024, "int"),
        ParamSpec("role_restart.architect_draft_max", 1, 8, "int"),
        ParamSpec("role_restart.architect_draft_min", 0, 8, "int"),
        ParamSpec("role_restart.architect_draft_p_min", 0.0, 0.5, "float"),
        ParamSpec("role_restart.architect_draft_p_split", 0.0, 1.0, "float"),
        ParamSpec("role_restart.architect_ngram_mod_n_min", 0, 1024, "int"),
        ParamSpec("role_restart.architect_ngram_mod_n_max", 0, 1024, "int"),
        ParamSpec("role_restart.architect_ngram_mod_n_match", 1, 1024, "int"),
    ],
}

# Public alias preserves existing surface consumers.
PARAM_SPACES = SURFACES



# New study namespace: old studies used unconstrained selection and may contain
# tokens/second on axis 1. Never mix those observations with task-rate studies.
CONSTRAINT_STUDY_VERSION = "constraints_v1_task_rate_qph"


def _constraints(trial: Any) -> tuple[float]:
    return (float(trial.user_attrs["constraint_violation"]),)


def _env_name_for_param(dotted_name: str) -> str | None:
    if "." not in dotted_name:
        return None
    section, param = dotted_name.split(".", 1)
    try:
        from config_applicator import ENV_PARAMS
    except ImportError:  # pragma: no cover - package-path invocation
        try:
            from scripts.autopilot.config_applicator import ENV_PARAMS
        except ImportError:
            return None
    return ENV_PARAMS.get(section, {}).get(param)


def _parse_preimage_numeric_value(raw: Any, spec: ParamSpec) -> int | float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            return None
        if spec.param_type == "int":
            return int(raw) if float(raw) == int(raw) else None
        return float(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            fval = float(text)
        except ValueError:
            return None
        if not math.isfinite(fval):
            return None
        if spec.param_type == "int":
            try:
                return int(text)
            except ValueError:
                return int(fval) if fval == int(fval) else None
        return fval
    return None


def _fill_planner_params_from_preimage(
    surface: str,
    params: Mapping[str, Any],
    specs: Mapping[str, ParamSpec],
    *,
    preimage: Mapping[str, Any] | None = None,
    baseline_params: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str], str | None]:
    """Complete a partial planner vector from a live preimage without substituting 0.0."""
    foreign = sorted(set(params) - set(specs))
    if foreign:
        return None, [], f"partial_or_foreign_params: have {sorted(params)}, need {sorted(specs)}"
    missing = [name for name in specs if name not in params]
    if not missing:
        return dict(params), [], None
    if not params:
        return None, [], f"partial_or_foreign_params: have {sorted(params)}, need {sorted(specs)}"
    if preimage is None and baseline_params is None:
        return None, [], f"partial_or_foreign_params: have {sorted(params)}, need {sorted(specs)}"
    if preimage is not None:
        if not isinstance(preimage, Mapping):
            return None, [], "preimage_unavailable: preimage must be a mapping"
        if preimage.get("schema_version") == "autopilot-param-preimage.v1" or "status" in preimage:
            if preimage.get("status") != "ok":
                detail = preimage.get("error") or preimage.get("status") or "unavailable"
                return None, [], f"preimage_unavailable: {detail}"

    param_values = (
        preimage.get("param_values")
        if isinstance(preimage, Mapping) and isinstance(preimage.get("param_values"), Mapping)
        else {}
    )
    env_map = (
        preimage.get("env")
        if isinstance(preimage, Mapping) and isinstance(preimage.get("env"), Mapping)
        else {}
    )
    filled = dict(params)
    filled_names: list[str] = []
    still_missing: list[str] = []
    unparseable: list[str] = []

    for name in missing:
        found = False
        raw_val: Any = None
        if isinstance(baseline_params, Mapping) and name in baseline_params:
            raw_val = baseline_params[name]
            found = True
        elif name in param_values:
            raw_val = param_values[name]
            found = True
        elif isinstance(preimage, Mapping) and name in preimage:
            raw_val = preimage[name]
            found = True
        else:
            env_name = _env_name_for_param(name)
            if env_name and env_name in env_map:
                rec = env_map[env_name]
                if (
                    isinstance(rec, Mapping)
                    and rec.get("present") is True
                    and rec.get("value") is not None
                ):
                    raw_val = rec["value"]
                    found = True
        if not found:
            still_missing.append(name)
            continue
        parsed = _parse_preimage_numeric_value(raw_val, specs[name])
        if parsed is None:
            unparseable.append(name)
            continue
        filled[name] = parsed
        filled_names.append(name)

    if still_missing or unparseable:
        parts = []
        if still_missing:
            parts.append(f"missing={sorted(still_missing)}")
        if unparseable:
            parts.append(f"invalid={sorted(unparseable)}")
        return None, [], f"incomplete_preimage_missing_params: {surface} ({', '.join(parts)})"
    return filled, sorted(filled_names), None


class NumericSwarm:
    """Species 1: Optuna-based multi-objective parameter optimization."""

    def __init__(
        self,
        db_path: Path | None = None,
        seed: int = 42,
        epoch_label: str | None = None,
    ):
        self.db_path = db_path or OPTUNA_DB
        self.seed = seed
        self.epoch_label = _study_name_token(epoch_label)
        self._studies: dict[str, Any] = {}
        self._prescreen: dict[str, dict[str, Any]] = {}
        self._import_optuna()

    def _import_optuna(self) -> None:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            self._optuna = optuna
        except ImportError:
            log.error("Optuna not installed. Run: pip install optuna")
            raise

    # ── Default-off search-efficiency hooks (AP-BOUTE-COGNIFY-SEARCH-EFFICIENCY-1) ──
    @staticmethod
    def reparameterize_thresholds(fractions, role_scores):
        from . import search_efficiency as se
        return se.reparameterize_thresholds(fractions, role_scores)

    @staticmethod
    def transform_outcome(quality: float, latency: float):
        from . import search_efficiency as se
        return se.transform_outcome(quality, latency)

    def adaseek_prescreen(self, surface, evaluate, incumbent, *, enabled=None, **kw):
        """Prune low-sensitivity params; flag off -> all params kept, no evals."""
        from . import search_efficiency as se
        specs = SURFACES[surface]
        if not se.enabled(enabled):
            return {"ranked": [], "kept": [s.name for s in specs], "pruned": []}
        return se.adaseek_prescreen(specs, evaluate, incumbent, **kw)

    def configure_prescreen(self, surface: str, result: dict[str, Any],
                            incumbent: dict[str, float]) -> None:
        """Cache an adaseek_prescreen result; pruned params are frozen at incumbent when enabled."""
        self._prescreen[surface] = {"pruned": list(result.get("pruned", [])),
                                    "incumbent": dict(incumbent)}

    def _get_study(self, surface: str) -> Any:
        """Get or create an Optuna study for a surface."""
        if surface in self._studies:
            return self._studies[surface]

        optuna = self._optuna
        storage = f"sqlite:///{self.db_path}"
        study_name = self._study_name(surface)

        sampler = optuna.samplers.NSGAIISampler(seed=self.seed, constraints_func=_constraints)
        try:
            study = optuna.load_study(
                study_name=study_name,
                storage=storage,
                sampler=sampler,
            )
            log.info("Loaded existing study '%s' with %d trials", study_name, len(study.trials))
        except KeyError:
            study = optuna.create_study(
                study_name=study_name,
                storage=storage,
                sampler=sampler,
                directions=["maximize", "maximize", "maximize", "maximize"],
                # quality, questions/hour, -cost, reliability
            )
            log.info("Created new study '%s'", study_name)

        self._studies[surface] = study
        self._flush_pending(study)
        return study

    def suggest_trial(self, surface: str,
                      role_scores: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Suggest a new trial for a parameter surface.

        Returns dict of param_name → value.
        """
        if surface not in SURFACES:
            raise ValueError(f"Unknown surface: {surface}. Available: {list(SURFACES.keys())}")

        study = self._get_study(surface)
        trial = study.ask()

        params = {}
        from . import search_efficiency as se
        se_on = se.enabled()
        pre = getattr(self, "_prescreen", {}).get(surface) if se_on else None
        for spec in SURFACES[surface]:
            if pre and spec.name in pre["pruned"] and spec.name in pre["incumbent"]:
                params[spec.name] = pre["incumbent"][spec.name]
                continue
            if spec.param_type == "int":
                val = trial.suggest_int(spec.name, int(spec.low), int(spec.high))
            elif spec.log_scale:
                val = trial.suggest_float(spec.name, spec.low, spec.high, log=True)
            else:
                val = trial.suggest_float(spec.name, spec.low, spec.high)
            params[spec.name] = val

        if se_on and role_scores:
            # Suggested values for role-keyed params are load fractions -> raw thresholds.
            fr = {k: min(max(float(params[k]), 0.0), 1.0) for k in role_scores if k in params}
            params.update(se.reparameterize_thresholds(fr, {k: role_scores[k] for k in fr}))

        log.info("Trial %d for surface '%s': %s", trial.number, surface, params)
        return {"trial_number": trial.number, "params": params, "surface": surface}

    @staticmethod
    def _set_attrs(study: Any, trial_number: int, attrs: dict[str, Any]) -> None:
        trial = study.trials[trial_number]
        for key, value in attrs.items():
            study._storage.set_trial_user_attr(trial._trial_id, key, value)

    @staticmethod
    def _anchor(study: Any) -> list[float] | None:
        # Only native qualified vectors are eligible. Cost is explicitly a
        # reported cost-tier estimate; fallback and synthetic values are excluded.
        vectors = [t.values for t in study.trials
                   if t.state.name == "COMPLETE" and t.user_attrs.get("objective_source") == "native_qualified"
                   and t.values is not None and all(math.isfinite(v) for v in t.values)]
        return [min(values) for values in zip(*vectors)] if vectors else None

    def _flush_pending(self, study: Any) -> None:
        anchor = self._anchor(study)
        if anchor is None:
            return
        for trial in study.trials:
            if trial.state.name == "RUNNING" and trial.user_attrs.get("anchor_queued"):
                self._set_attrs(study, trial.number, {
                    "objective_source": "synthetic_worst_observed", "anchor_trial_values": anchor})
                study.tell(trial.number, anchor)

    def report_result(self, surface: str, trial_number: int,
                      objectives: tuple[float, float, float, float], *,
                      normalized_overages: list[float] | None = None,
                      overage_cap_pairs: list[tuple[float, float]] | None = None,
                      outcome_class: str | None = None,
                      cost_tier_observed_count: int,
                      reliability_observed_count: int,
                      latency: float | None = None,
                      quality_scale: float = 3.0) -> None:
        """Tell native objectives with qualified cost/reliability provenance."""
        from . import search_efficiency as se
        extra_attrs: dict[str, Any] = {}
        if se.enabled() and len(objectives) == 4 and all(math.isfinite(v) for v in objectives):
            raw_q, raw_speed = float(objectives[0]), float(objectives[1])
            q_scale = float(quality_scale) if quality_scale > 0 else 3.0
            eff_latency = latency if latency is not None else (1.0 / max(raw_speed, 1e-6))
            q_logit, lat_log = se.transform_outcome(raw_q / q_scale, eff_latency)
            # Study directions are all "maximize": axis 0 = logit(quality / scale),
            # axis 1 = -log(latency) (== +log(speed) when latency is derived from speed).
            objectives = (q_logit, -lat_log, objectives[2], objectives[3])
            extra_attrs = {
                "se_logit_quality": q_logit,
                "se_log_latency": lat_log,
                "se_raw_quality": raw_q,
                "se_raw_speed": raw_speed,
                "se_quality_scale": q_scale,
            }
        if len(objectives) != 4 or not all(math.isfinite(v) for v in objectives):
            raise ValueError("objectives must contain four finite values")
        if (type(cost_tier_observed_count) is not int or cost_tier_observed_count <= 0
                or type(reliability_observed_count) is not int or reliability_observed_count <= 0
                or cost_tier_observed_count > reliability_observed_count):
            raise ValueError("qualified cost-tier and reliability counts are required")
        overages = list(normalized_overages or [])
        if any(not math.isfinite(x) or x < 0 for x in overages):
            raise ValueError("normalized overages must be finite and nonnegative")
        total = sum(overages)
        violation = 1.0 - 1.0 / (1.0 + total) if total else 0.0
        if outcome_class == "slo_miss" and violation == 0:
            violation = math.nextafter(0.0, 1.0)
        # Clamp strictly below crash even with floating-point rounding.
        violation = min(violation, math.nextafter(1.0, 0.0))
        study = self._get_study(surface)
        self._set_attrs(study, trial_number, {"objective_source": "native_qualified",
            "constraint_violation": violation, "normalized_overages": overages,
            "overage_cap_pairs": overage_cap_pairs or [],
            "cost_tier_observed_count": cost_tier_observed_count,
            "reliability_observed_count": reliability_observed_count,
            "cost_source": "reported_cost_tier_estimate",
            "outcome_class": outcome_class or ("slo_miss" if total else "ok"),
            **extra_attrs})
        study.tell(trial_number, list(objectives))
        self._flush_pending(study)

    def report_infeasible(self, surface: str, trial_number: int, *,
                          outcome_class: str, reason: str) -> None:
        """Record a config-caused crash; wait durably for a qualified anchor."""
        if outcome_class not in {"startup", "preflight", "runtime"}:
            raise ValueError("invalid infeasible outcome class")
        study = self._get_study(surface)
        # Write the pending marker last, after all data needed to resume tell.
        self._set_attrs(study, trial_number, {"objective_source": "unknown",
            "constraint_violation": 1.0, "outcome_class": outcome_class,
            "outcome_reason": reason,
            "observed_native_values": {
                "quality": None, "task_rate_qph": None, "cost": None, "reliability": None},
            "anchor_queued": True})
        self._flush_pending(study)

    def record_planner_trial(self, surface: str, params: dict[str, Any],
                             objectives: tuple[float, float, float, float], *,
                             normalized_overages: list[float] | None = None,
                             overage_cap_pairs: list[tuple[float, float]] | None = None,
                             outcome_class: str | None = None,
                             cost_tier_observed_count: int,
                             reliability_observed_count: int,
                             preimage: Mapping[str, Any] | None = None,
                             baseline_params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """AP-67: tell the surface study about a COMPLETED planner-authored trial.

        The explicit-params branch applies and evaluates without ``study.ask``/``tell``, so NSGA-II
        never saw LLM trials. A finished one is added as a COMPLETE trial tagged ``source=planner``
        with the same native-qualified provenance and constraint attributes ``report_result``
        writes. A partial vector on a multi-param surface is filled fail-closed from a provided
        live ``preimage`` / ``baseline_params`` (failing closed if any surface param is missing
        rather than substituting 0.0). Anything unrepresentable returns ``{"status": "skipped", ...}``
        and the study is untouched. Failures are never injected here.
        """
        if surface not in SURFACES:
            return {"status": "skipped", "reason": f"unknown surface: {surface}"}
        if outcome_class is not None and outcome_class not in {"ok", "slo_miss"}:
            return {"status": "skipped", "reason": f"planner_failure_not_told: outcome_class={outcome_class}"}
        if len(objectives) != 4 or not all(math.isfinite(v) for v in objectives):
            return {"status": "skipped", "reason": "objectives must contain four finite values"}
        if (type(cost_tier_observed_count) is not int or cost_tier_observed_count <= 0
                or type(reliability_observed_count) is not int or reliability_observed_count <= 0
                or cost_tier_observed_count > reliability_observed_count):
            return {"status": "skipped", "reason": "qualified cost-tier and reliability counts are required"}
        overages = list(normalized_overages or [])
        if any(not math.isfinite(x) or x < 0 for x in overages):
            return {"status": "skipped", "reason": "normalized overages must be finite and nonnegative"}
        specs = {spec.name: spec for spec in SURFACES[surface]}
        resolved_params, filled_names, fill_err = _fill_planner_params_from_preimage(
            surface, params, specs, preimage=preimage, baseline_params=baseline_params
        )
        if fill_err is not None or resolved_params is None:
            return {"status": "skipped", "reason": fill_err or "incomplete_preimage"}
        distributions: dict[str, Any] = {}
        values: dict[str, Any] = {}
        for name, spec in specs.items():
            raw = resolved_params[name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                return {"status": "skipped", "reason": f"non-numeric value for {name}"}
            if spec.param_type == "int":
                if float(raw) != int(raw):
                    return {"status": "skipped", "reason": f"non-integer value for {name}"}
                value: Any = int(raw)
                distributions[name] = self._optuna.distributions.IntDistribution(int(spec.low), int(spec.high))
            else:
                value = float(raw)
                distributions[name] = self._optuna.distributions.FloatDistribution(
                    spec.low, spec.high, log=spec.log_scale)
            if not (spec.low <= value <= spec.high):
                return {"status": "skipped", "reason": f"{name}={value} outside [{spec.low}, {spec.high}]"}
            values[name] = value
        total = sum(overages)
        violation = 1.0 - 1.0 / (1.0 + total) if total else 0.0
        if outcome_class == "slo_miss" and violation == 0:
            violation = math.nextafter(0.0, 1.0)
        violation = min(violation, math.nextafter(1.0, 0.0))
        study = self._get_study(surface)
        user_attrs: dict[str, Any] = {
            "source": "planner", "objective_source": "native_qualified",
            "constraint_violation": violation, "normalized_overages": overages,
            "overage_cap_pairs": overage_cap_pairs or [],
            "cost_tier_observed_count": cost_tier_observed_count,
            "reliability_observed_count": reliability_observed_count,
            "cost_source": "reported_cost_tier_estimate",
            "outcome_class": outcome_class or ("slo_miss" if total else "ok"),
        }
        if filled_names:
            user_attrs["planner_explicit_params"] = sorted(params)
            user_attrs["preimage_filled_params"] = filled_names
        trial = self._optuna.trial.create_trial(
            params=values, distributions=distributions, values=list(objectives),
            user_attrs=user_attrs,
        )
        study.add_trial(trial)
        out: dict[str, Any] = {"status": "recorded", "surface": surface, "trial_number": len(study.trials) - 1}
        if filled_names:
            out["filled_from_preimage"] = filled_names
        return out

    def mark_failed(self, surface: str, trial_number: int, reason: str = "") -> None:
        """Terminate a non-answer without presenting it as optimizer evidence."""
        from optuna.trial import TrialState
        study = self._get_study(surface)
        self._set_attrs(study, trial_number, {"outcome_class": "unknown", "outcome_reason": reason, "constraint_violation": 0.0})
        study.tell(trial_number, state=TrialState.PRUNED)

    def best_params(self, surface: str, method: str = "cluster") -> dict[str, Any]:
        """Get best parameters using cluster-based robust selection.

        method: "cluster" for robust centroid, "best_quality" for highest quality.
        """
        study = self._get_study(surface)

        if len(study.trials) < 3:
            log.warning("Not enough trials for robust selection (have %d)", len(study.trials))
            return {}

        if method == "cluster":
            return self._cluster_select(study, surface)
        elif method == "best_quality":
            # Best trial by first objective (quality)
            eligible = [t for t in study.best_trials
                        if t.user_attrs.get("objective_source") == "native_qualified"
                        and t.user_attrs.get("constraint_violation") == 0]
            return dict(max(eligible, key=lambda t: t.values[0]).params) if eligible else {}
        else:
            raise ValueError(f"Unknown selection method: {method}")

    def _cluster_select(
        self, study: Any, surface: str, top_percent: float = 0.2
    ) -> dict[str, Any]:
        """Cluster-based robust selection (reuses optuna_orchestrator pattern).

        Take top 20% trials, cluster, return centroid of largest cluster.
        """
        import numpy as np

        trials = [t for t in study.trials if t.state.name == "COMPLETE" and t.user_attrs.get("objective_source") == "native_qualified" and t.user_attrs.get("constraint_violation") == 0]
        if not trials:
            return {}
        if len(trials) < 5:
            # Not enough for clustering, return best
            best = max(trials, key=lambda t: t.values[0])
            return dict(best.params)

        # Sort by quality (first objective) and take top fraction
        trials.sort(key=lambda t: t.values[0], reverse=True)
        n_top = max(3, int(len(trials) * top_percent))
        top_trials = trials[:n_top]

        # Build parameter matrix
        param_names = [spec.name for spec in SURFACES[surface]]
        matrix = np.array([
            [t.params.get(name, 0.0) for name in param_names]
            for t in top_trials
        ])

        # Normalize columns
        col_range = matrix.max(axis=0) - matrix.min(axis=0)
        col_range[col_range == 0] = 1.0
        normalized = (matrix - matrix.min(axis=0)) / col_range

        # K-means with k=3
        try:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=min(3, len(top_trials)), random_state=self.seed, n_init=10)
            labels = km.fit_predict(normalized)
        except ImportError:
            # Fallback: return centroid of all top trials
            centroid = matrix.mean(axis=0)
            # Find closest trial to centroid
            dists = np.linalg.norm(matrix - centroid, axis=1)
            best_idx = np.argmin(dists)
            return dict(top_trials[best_idx].params)

        # Find largest cluster
        from collections import Counter
        counts = Counter(labels)
        largest_label = counts.most_common(1)[0][0]
        cluster_indices = [i for i, label in enumerate(labels) if label == largest_label]

        # Centroid of largest cluster (in original space)
        cluster_matrix = matrix[cluster_indices]
        centroid = cluster_matrix.mean(axis=0)

        # Find closest trial to centroid
        dists = np.linalg.norm(cluster_matrix - centroid, axis=1)
        best_local_idx = np.argmin(dists)
        best_idx = cluster_indices[best_local_idx]

        return dict(top_trials[best_idx].params)

    def importance(self, surface: str) -> dict[str, float]:
        """Parameter importance via fANOVA (if available)."""
        try:
            from optuna.importance import FanovaImportanceEvaluator
            study = self._get_study(surface)
            measured = [t for t in study.trials
                        if t.state.name == "COMPLETE"
                        and t.user_attrs.get("objective_source") == "native_qualified"
                        and t.user_attrs.get("constraint_violation") == 0]
            if len(measured) < 10:
                return {}
            measured_study = self._optuna.create_study(directions=study.directions)
            measured_study.add_trials(measured)
            evaluator = FanovaImportanceEvaluator(seed=self.seed)
            # Never interpret a synthetic optimizer carrier as a measurement.
            return self._optuna.importance.get_param_importances(
                measured_study, evaluator=evaluator, target=lambda t: t.values[0]
            )
        except Exception as e:
            log.debug("fANOVA importance not available: %s", e)
            return {}

    def mark_epoch(self, reason: str) -> None:
        """Invalidate existing studies by starting a new epoch.

        After regime changes (StructuralLab flag changes, PromptForge prompt
        changes), old Optuna trials reflect a different optimization landscape.
        This method increments an epoch counter and creates fresh studies,
        so new trials start from the new regime's baseline.

        The old studies remain in the SQLite DB for historical reference
        but are no longer used for suggestions.
        """
        # Determine next epoch number by checking existing study names
        optuna = self._optuna
        storage = f"sqlite:///{self.db_path}"
        try:
            existing = optuna.study.get_all_study_summaries(storage=storage)
            epoch_numbers = []
            for s in existing:
                parts = s.study_name.split("_epoch")
                if len(parts) == 2:
                    try:
                        epoch_numbers.append(int(parts[1]))
                    except ValueError:
                        pass
            next_epoch = max(epoch_numbers, default=0) + 1
        except Exception:
            next_epoch = 1

        log.info(
            "Marking epoch %d (reason: %s). Old studies invalidated.",
            next_epoch, reason,
        )

        # Clear cached studies — they'll be recreated with new epoch suffix
        self._studies.clear()

        # Override study naming to include epoch
        self._epoch = next_epoch

    def _study_name(self, surface: str) -> str:
        """Get study name with optional epoch suffix."""
        base = f"autopilot_{surface}_{CONSTRAINT_STUDY_VERSION}"
        if self.epoch_label:
            base = f"{base}_era_{self.epoch_label}"
        epoch = getattr(self, "_epoch", 0)
        if epoch > 0:
            return f"{base}_epoch{epoch}"
        return base

    def summary(self) -> dict[str, Any]:
        """Summary for controller consumption."""
        result = {}
        for surface in SURFACES:
            try:
                study = self._get_study(surface)
                trials = [t for t in study.trials if t.state.name == "COMPLETE" and t.user_attrs.get("objective_source") == "native_qualified"]
                result[surface] = {
                    "n_trials": len(trials),
                    "best_quality": max((t.values[0] for t in trials), default=0),
                }
            except Exception:
                result[surface] = {"n_trials": 0}
        return result


def _study_name_token(value: str | None) -> str:
    """Return a stable Optuna study-name-safe token for an instrument era."""
    if not value:
        return ""
    token = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return token[:80]
