"""Production feature-wave overrides (layer 2 of the feature-on decision).

Operator decisions about which ``src.features`` flags the production stack
turns on, independent of each flag's registry ``default_prod``. This is feature
POLICY DATA, so it lives under ``src/`` beside the feature registry (A5-16):
``src.runtime_flag_spec`` and ``scripts/attest/generate_attestation.py`` can read
it without importing the multi-thousand-line stack launcher and its module graph.

``scripts/server/orchestrator_stack.py`` re-exports both names
(``PRODUCTION_FEATURE_WAVE_OVERRIDES`` and ``_production_feature_env``) so
existing ``from scripts.server.orchestrator_stack import ...`` callers keep
working.
"""

from __future__ import annotations

PRODUCTION_FEATURE_WAVE_OVERRIDES: dict[str, bool] = {
    # Fable5 routing-truth W1: conservative wave-1 production intent.
    "specialist_routing": True,
    # Wave A (typed decisions), operator-promoted: prefix-cached decision catalogues
    # and pre-routing KnowLine gate.
    "decision_model_prefix_cache": True,
    "decision_model_pre_routing": True,
    # 30-Day Audit P0.1: domain-grounded decision-model routing.
    "decision_model_routing_v2": True,
    # 30-Day Audit P0.2: Wave CL/CM fast-worker routing and co-processing.
    "worker_fast_routing": True,
    "worker_fast_repl_batch": True,
    "worker_fast_escalation_brief": True,
    "worker_fast_format_rescue": True,
    "worker_fast_tool_compress": True,
    "model_fallback": True,
    # Wave-2 paths have been dormant for months; keep them declared-off until
    # each has its own observation window.
    "plan_review": False,
    # Operator-approved 2026-12-13 (v13.1): promoted together; parallel_execution
    # validation requires architect_delegation, which requires memrl.
    "architect_delegation": True,
    "parallel_execution": True,
    "unified_streaming": False,
    # Weights have been absent since the 2026-05-25 memory reset.
    "routing_classifier": False,
    # OP-51 operator 2026-09-24: enable REPL /chat output_schema validation
    # (TD-21.1 FINAL() repair + 422-on-exhaustion, orch d7202dc9, evidence-
    # guarded since 2ffc3f51). Before: /chat force_mode=repl with an
    # output_schema returned the bare, unvalidated FINAL() value. After: the
    # value is validated against the caller's JSON Schema, repaired once on
    # failure, and the response is flagged 422 when still invalid after
    # exhausting the repair attempt.
    # OP-51 RE-ENABLED 2026-09-24 after an on/off A/B (15:35Z, region free): 3/3 on ->
    # HTTP 200 schema-valid {"result": 51}; 3/3 off -> HTTP 200 bare "51". The suspended
    # 13:41Z failures were a held CPU region (AutoKernel calibration), not this flag.
    "final_schema_validation": True,
    # HS-19a stage 1 ("Linked"), operator-approved 2026-09-27 for production: record
    # harness subagent parent->child session links (x-parent-session-id / body key) in
    # the inference tap and session log. Metadata only: no routing, admission or
    # response change (orch f58db8be; 45 unit tests). Enables the HS-19a live run.
    "v1_subagent_link": True,
    # UFH-13 TE-1, operator-approved 2026-09-28 for production: /v1 frontdoor
    # escalation. Opt-in per request (x_escalation=auto|architect_general); a request
    # without the key is served exactly as with the flag off (orch 280059cc). Enables
    # the thesis experiment's A2 arm.
    "v1_escalation": True,
    # RI-23 / OP-69 option (a), operator-approved 2026-09-29 for production: thinking-on roles
    # (architect_critic, coder_escalation, ingest_long_context) use the llama-server chat lane so
    # their template + chat_template_kwargs apply and reasoning is server-split; the review verdict
    # runs thinking-off with skip_suffix (fixes the RI-22 no-op gate). RI-23b A/B 2026-09-29:
    # verdicts parse (0/2 -> 2/2), code/ingest/REPL probes correct and faster.
    "thinking_roles_chat_lane": True,
    # SEC-EXEC-POST-e, operator-staged 2026-10-22 (step 1 of 3: exec_write_flags, then
    # web_fetch_guard, then exec_containment; one API reload + live proof each). Audit-only:
    # tool-call audit records gain write_outside_root (run_python_code: child audit hook;
    # run_shell: static argv check). No enforcement, no child-env change (SEC-EXEC-7).
    "exec_write_flags": True,
    # Bucket A1: wired deterministic fixes from the 2026-12-08 flag triage;
    # operator-authorized 2026-12-10 post-reboot 2x MI210 v12 rollout.
    "accurate_token_counting": True,
    "chat_finish_reason": True,
    "codemode_guards": True,
    "compaction_failed_action_ledger": True,
    "delegation_untrusted_data_field": True,
    "derived_prefill_timeout": True,
    "empty_output_vacuity_guard": True,
    "explicit_repl_max_tokens_contract": True,
    "harness_failure_ratio_guard": True,
    "patch_pre_gate_dispatch": True,
    "prefix_len_router": True,
    "repl_answer_force": True,
    "repl_explicit_egress_bounds": True,
    "repl_plan_narration_nudge": True,
    "repl_syntax_loop_breaker": True,
    "repl_think_fence_continue": True,
    "repl_tool_arg_validation": True,
    "stream_degeneration_guard": True,
    "test_result_skip_aware": True,
    "thinking_budget_headroom": True,
    "tool_call_arg_leak_guard": True,
    "tool_call_parse_error_retry": True,
    "web_fetch_guard": True,
    # Bucket A2: wired deterministic guards (2026-12-11 overnight v12 rollout;
    # RuntimeHooks wired in 1c41b309, host guards + peek arity test verified in f6f386f9).
    "autopilot_explicit_parent_id": True,
    # HOLD: test_ap72_speed_ceiling_table::test_table_matches_stack_priors_measured_values_and_slots
    # fails (stale 47.79 t/s ceiling vs 113.78 t/s v12 stack_priors for qwen3.8-27b-q8_0);
    # refresh ceiling table before enabling so valid v12 speeds are not false-rejected.
    "autopilot_speed_physical_bound": False,
    "control_token_neutraliser": True,
    "deploy_ancestry_guard": True,
    "repl_child_lane": True,
    "server_log_crash_class": True,
    "tool_output_attest_canary": True,
    "tool_output_envelope": True,
    "tool_preexec_gate": True,
    "tool_process_cpu_pin": True,
    # SELECTOR-HARDEN 2026-12-11: C3 66/66, B2 89.4%; C2 shadow stays off.
    "repl_embedding_pool": True,
    "tool_selector": True,
    # S3-P2c: trajectory_artifact no-ops unless ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR is set.
    "trajectory_artifact": True,
    # v13.1 operator-approved (live AutoPilot relaunch era E23): a :8000 reload must not stamp
    # these back to 0. typed_decisions_cpu_sidecar is self-sufficient (every reader checks only
    # it; the base typed_decisions flag is NOT required for Option C routing).
    "typed_decisions_cpu_sidecar": True,
    "epd3_canonical_embedding_text": True,
    # C3 codemode arm: repl_turn_memory stamps ORCHESTRATOR_REPL_TURN_MEMORY=4 (env_on);
    # codemode_prompt_v2 stamps ORCHESTRATOR_CODEMODE_PROMPT=v2 (mode env, not bool);
    # codemode_prompt_compact is role-scoped to frontdoor at read time.
    "repl_turn_memory": True,
    "codemode_prompt_v2": True,
    "codemode_prompt_compact": True,
    "codemode_stubs": True,
    "structured_read_only": True,
    "toc_supersede_repl_log": True,
    "ri25_delegation_record_capture": True,
}


def production_feature_env() -> dict[str, str]:
    """Complete, attestable ORCHESTRATOR_FEATURE_* block for API workers."""
    from src.features import FEATURE_ENV_PREFIX, _FEATURE_REGISTRY, _REGISTRY_BY_NAME

    block = {
        f"{FEATURE_ENV_PREFIX}{spec.env_var}": "1" if spec.default_prod else "0"
        for spec in _FEATURE_REGISTRY
    }
    for name, enabled in PRODUCTION_FEATURE_WAVE_OVERRIDES.items():
        spec = _REGISTRY_BY_NAME[name]
        block[f"{FEATURE_ENV_PREFIX}{spec.env_var}"] = "1" if enabled else "0"
    # Keep FEATURE_* aliases boolean; mode readers also need the canonical
    # spelling and value (TOOL_SELECTOR=embed, never TOOL_SELECTOR=1).
    for spec in _FEATURE_REGISTRY:
        if spec.env_parse is not None and spec.env_on:
            enabled = PRODUCTION_FEATURE_WAVE_OVERRIDES.get(spec.name, spec.default_prod)
            block[spec.env_name or f"ORCHESTRATOR_{spec.env_var}"] = (
                spec.env_on if enabled else spec.env_off
            )
    return block
