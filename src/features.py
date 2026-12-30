#!/usr/bin/env python3
"""Feature flag system for optional orchestration modules.

This module defines all optional features that can be enabled/disabled
independently of core orchestration functionality. Each feature has:
- A clear description of what it does
- Dependencies (what other features/modules it requires)
- Environment variable to enable/disable

Usage:
    from src.features import Features, get_features

    # Get feature flags (reads from environment or config)
    features = get_features()

    # Check if a feature is enabled
    if features.memrl:
        from orchestration.repl_memory import TaskEmbedder
        # ... use MemRL components

    # Create features with explicit flags
    features = Features(memrl=False, tools=True)

Environment Variables:
    ORCHESTRATOR_MEMRL=1         Enable MemRL (learned routing, Q-scoring)
    ORCHESTRATOR_TOOLS=1         Enable tool registry (REPL tools)
    ORCHESTRATOR_SCRIPTS=1       Enable script registry (prepared scripts)
    ORCHESTRATOR_STREAMING=1     Enable SSE streaming endpoints
    ORCHESTRATOR_OPENAI_COMPAT=1 Enable OpenAI-compatible API
    ORCHESTRATOR_REPL=1          Enable REPL execution environment
    ORCHESTRATOR_DEFERRED_TOOL_RESULTS=1  Disable mixin tool-output wrapping

Design Principles:
    1. Core orchestration works with ALL features disabled
    2. Features are opt-in by default in tests, opt-out in production
    3. Each feature can be toggled independently
    4. Dependencies are documented and checked at initialization

Adding New Features:
    1. Add field to Features dataclass with description
    2. Add environment variable check in get_features()
    3. Add dependency documentation if needed
    4. Guard feature code with if features.your_feature:
    5. Add tests for both enabled/disabled states
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from src.env_parsing import env_bool

# Environment variable prefixes for feature flags.
#
# ORCHESTRATOR_<FLAG> is the legacy spelling and remains supported for
# compatibility. ORCHESTRATOR_FEATURE_<FLAG> is preferred for stack-managed
# API workers because top-level ORCHESTRATOR_* names can collide with
# structured Pydantic settings such as OrchestratorSettings.repl.
ENV_PREFIX = "ORCHESTRATOR_"
FEATURE_ENV_PREFIX = "ORCHESTRATOR_FEATURE_"
RUNTIME_FLAGS_ENV = "ORCHESTRATOR_RUNTIME_FLAGS_PATH"
RUNTIME_FLAGS_TTL_S = 1.0
# A recovery lifetime for experiment enables, not a measurement threshold.
EXPERIMENT_FLAG_TTL_S = 6 * 60 * 60
logger = logging.getLogger(__name__)


# ── Declarative Feature Registry ──────────────────────────────────────────
# Single source of truth for feature metadata. Drives summary(), get_features()
# defaults, and env parsing. The Features dataclass fields must stay in sync
# (validated by test_features_registry_consistency).


def _env_in(*values: str) -> Callable[[str], bool]:
    """``env_parse`` helper: True when the (stripped, lower-cased) env value is one of ``values``."""
    wanted = frozenset(values)
    return lambda raw: raw.strip().lower() in wanted


def _env_not_in(*values: str) -> Callable[[str], bool]:
    """``env_parse`` helper: False when the (stripped, lower-cased) env value is one of ``values``."""
    blocked = frozenset(values)
    return lambda raw: raw.strip().lower() not in blocked


def _env_positive_int(raw: str) -> bool:
    try:
        return int(raw.strip()) > 0
    except ValueError:
        return False


@dataclass(frozen=True)
class FeatureSpec:
    """Declarative specification for a single feature flag."""
    name: str
    default_test: bool
    default_prod: bool
    env_var: str  # env var suffix (without ORCHESTRATOR_ prefix)
    description: str = ""
    dependencies: tuple[str, ...] = ()
    # Mode-valued env vars (flag-surface, 2026-11-18). Some pre-existing ORCHESTRATOR_* knobs are read
    # straight from os.environ and carry a MODE string (``ORCHESTRATOR_TOOL_SELECTOR=embed``), not a
    # bool. ``env_parse`` turns the raw env string into this flag's bool (default: the 1/0/true/false
    # parser). ``env_on`` / ``env_off`` are the env values the code path sees when a RUNTIME override
    # (``POST /config``) turns the flag on / off; ``env_on`` is used only when the env does not already
    # say "on" (so ``=oneshot`` survives a runtime ON). Empty ``env_on`` and ``env_off`` = the flag is
    # read via ``features()`` and has no env overlay. See ``src/flag_env.py``.
    env_parse: Callable[[str], bool] | None = None
    env_on: str = ""
    env_off: str = ""
    # Full env var name when it is not ORCHESTRATOR_<env_var> (two flags sharing one mode var).
    env_name: str = ""


_FEATURE_REGISTRY: tuple[FeatureSpec, ...] = (
    FeatureSpec("kv_pool_preemption", False, False, "KV_POOL_PREEMPTION", "Owner-verified preemption on KV pool shortage"),
    # Phase 4: MemRL
    FeatureSpec("memrl", False, True, "MEMRL", "Memory-based Reinforcement Learning"),
    # Tool and Script Registries
    FeatureSpec("tools", False, True, "TOOLS", "Tool Registry for REPL"),
    FeatureSpec("scripts", False, True, "SCRIPTS", "Script Registry", ("tools",)),
    # API Features
    FeatureSpec("streaming", False, True, "STREAMING", "SSE streaming endpoints"),
    FeatureSpec("openai_compat", False, True, "OPENAI_COMPAT", "OpenAI-compatible API"),
    FeatureSpec("voice_turn", False, False, "VOICE_TURN", "First-party session-backed voice-turn SSE route; opt-in until integrated acceptance"),
    # Live speech text front end (CS-8.L4, operator 2026-10-23): Italian only, kill-switch
    # ORCHESTRATOR_TTS_IT_NORMALIZE=0 / ORCHESTRATOR_TTS_IT_RESPELL=0.
    FeatureSpec("tts_it_normalize", True, True, "TTS_IT_NORMALIZE", "Italian TTS text normalizer (numbers, units, pH) on the live voice path"),
    FeatureSpec("tts_it_respell", True, True, "TTS_IT_RESPELL", "Italian TTS stress/proper-noun respelling on the live voice path"),
    # Core Features
    FeatureSpec("factual_search_fallback", False, True, "FACTUAL_SEARCH_FALLBACK", "web_search + one synthesis call when a niche-factual direct answer abstains or has low completion confidence"),
    FeatureSpec("repl", True, True, "REPL", "REPL execution environment"),
    FeatureSpec("caching", False, True, "CACHING", "Response caching with prefix routing"),
    # Phase 2: Structured Delimiters
    FeatureSpec("structured_delimiters", True, True, "STRUCTURED_DELIMITERS", "Wrap tool outputs with delimiters"),
    FeatureSpec("react_mode", False, True, "REACT_MODE", "ReAct-style tool loop"),
    FeatureSpec("output_formalizer", False, True, "OUTPUT_FORMALIZER", "Format constraint enforcement"),
    FeatureSpec("parallel_tools", True, True, "PARALLEL_TOOLS", "Parallel read-only tool dispatch"),
    FeatureSpec("deferred_tool_results", False, False, "DEFERRED_TOOL_RESULTS", "Deferred tool result wrapping"),
    FeatureSpec("escalation_compression", False, True, "ESCALATION_COMPRESSION", "LLMLingua-2 BERT for large prompts"),
    FeatureSpec("script_interception", False, False, "SCRIPT_INTERCEPTION", "Resolve trivial queries locally"),
    # Security Features
    FeatureSpec("credential_redaction", True, True, "CREDENTIAL_REDACTION", "Scan for leaked credentials"),
    FeatureSpec("cascading_tool_policy", False, True, "CASCADING_TOOL_POLICY", "Layered tool permission chain"),
    FeatureSpec("agent_file_injection", False, False, "AGENT_FILE_INJECTION", "Append role agent file (compression operating point) to role prompts"),
    FeatureSpec("restricted_python", False, False, "RESTRICTED_PYTHON", "RestrictedPython for REPL"),
    # Phase 3: Specialist routing
    FeatureSpec("specialist_routing", False, True, "SPECIALIST_ROUTING", "Q-value specialist routing", ("memrl",)),
    FeatureSpec("graph_router", False, False, "GRAPH_ROUTER", "GNN-based parallel routing", ("specialist_routing",)),
    FeatureSpec("ingest_triviality_guard", False, False, "INGEST_TRIVIALITY_GUARD", "Demote trivially-easy short prompts off ingest_long_context", ("specialist_routing",)),
    FeatureSpec("plan_review", False, True, "PLAN_REVIEW", "Architect plan review", ("memrl",)),
    FeatureSpec("architect_delegation", False, True, "ARCHITECT_DELEGATION", "Architect delegation", ("memrl",)),
    FeatureSpec("parallel_execution", False, True, "PARALLEL_EXECUTION", "Wave-based step execution", ("architect_delegation",)),
    FeatureSpec("personas", False, False, "PERSONAS", "Persona registry", ("memrl",)),
    FeatureSpec("stable_head_system_message", False, False, "STABLE_HEAD_SYSTEM_MESSAGE", "UFH14-B4b (R2): the root LM prompt carries a split marker after its ## Rules head, which the llama_server chat-completions lanes (blocking and streaming) turn into a [system, user] split. Other paths, including chat requests carrying their own chat payload, do not strip the marker. Off = byte-identical"),
    FeatureSpec("staged_rewards", False, False, "STAGED_REWARDS", "PARL-inspired annealing", ("memrl",)),
    # MemRL Distillation
    FeatureSpec("routing_classifier", False, False, "ROUTING_CLASSIFIER", "ColBERT-Zero routing classifier"),
    FeatureSpec("skillbank_failure_contrastive", False, False, "SKILLBANK_FAILURE_CONTRASTIVE", "SkillBank failure-contrastive delta-skills, BM25 drift retrieval, stale-skill decay/quarantine", env_on="1", env_off="0"),
    FeatureSpec("skillbank", False, True, "SKILLBANK", "SkillRL experience distillation", ("memrl",)),
    FeatureSpec("jepa_swm_retrieval", False, False, "JEPA_SWM_RETRIEVAL", "JEPA SWM latent-energy reranking for SkillBank retrieval"),
    # Phase 4: Input formalizer
    FeatureSpec("input_formalizer", False, True, "INPUT_FORMALIZER", "MathSmith-8B formal spec extraction"),
    # Unified streaming
    FeatureSpec("unified_streaming", False, True, "UNIFIED_STREAMING", "Route streaming through pipeline stages"),
    # Semantic classifiers
    FeatureSpec("semantic_classifiers", True, True, "SEMANTIC_CLASSIFIERS", "Config-driven classifiers"),
    # Generation Monitoring
    FeatureSpec("generation_monitor", False, True, "GENERATION_MONITOR", "Early failure detection"),
    # OpenClaw/Lobster concepts
    FeatureSpec("side_effect_tracking", False, True, "SIDE_EFFECT_TRACKING", "Tool side effect declarations"),
    FeatureSpec("structured_tool_output", False, True, "STRUCTURED_TOOL_OUTPUT", "ToolOutput envelope"),
    FeatureSpec("observed_dependency_logging", False, False, "OBSERVED_DEPENDENCY_LOGGING", "HIL-15: log resource reads/writes per tool call (observed grade)"),
    FeatureSpec("step_event_logging", False, False, "STEP_EVENT_LOGGING", "HIL-13a: per-step tool events (hash, ok/error, latency, size, truncation, mutating) for the L2 scan"),
    FeatureSpec("replay_recording", False, False, "REPLAY_RECORDING", "HIL-16: record per-turn model input/output and tool outputs content-addressed for the prefix-preserving replay tier (implies step events)"),
    FeatureSpec("exec_containment", True, True, "EXEC_CONTAINMENT", "SEC-EXEC-3/5: run_shell/run_python_code children run under Landlock+seccomp (no sockets, credential-file read-deny, foreign /proc hidden); fail-closed when the host cannot enforce"),
    FeatureSpec("web_fetch_guard", False, False, "WEB_FETCH_GUARD", "SEC-EXEC-3: web_fetch/fetch_docs deny private, loopback, link-local and metadata destinations (redirect- and DNS-rebinding-safe)"),
    FeatureSpec("tool_output_envelope", False, False, "TOOL_OUTPUT_ENVELOPE", "SEC-TOOL-OUTPUT-ENVELOPE: provenance-tagged untrusted-data envelope + Instruction Hierarchy framing on tool/CLI/HTTP outputs"),
    FeatureSpec("tool_output_attest_canary", False, False, "TOOL_OUTPUT_ATTEST_CANARY", "SEC-TOOL-OUTPUT-ENVELOPE: deterministic attestation-canary halt on tool output probing credentials/prompt/metadata/unapproved POST"),
    FeatureSpec("tool_preexec_gate", False, False, "TOOL_PREEXEC_GATE", "SEC-TOOL-OUTPUT-ENVELOPE: pre-execution gate blocking destructive/outbound write tool calls before dispatch"),
    FeatureSpec("freehand_turn_resource_meter", False, False, "FREEHAND_TURN_RESOURCE_METER", "UFH-FREEHAND-METER-AND-TIMEOUT-1: append a compact per-turn resource meter (context %, cached-prefix share, elapsed wall, remaining tokens) to turn state/prompt"),
    FeatureSpec("freehand_clamped_shell_timeout", False, False, "FREEHAND_CLAMPED_SHELL_TIMEOUT", "UFH-FREEHAND-METER-AND-TIMEOUT-1: honour model-requested shell timeouts clamped to [5s, policy_max_s] instead of a fixed 30s"),
    FeatureSpec("exec_write_flags", False, False, "EXEC_WRITE_FLAGS", "SEC-EXEC-7: audit records carry write_outside_root (child audit hook for run_python_code, static check for run_shell)"),
    FeatureSpec("model_fallback", False, True, "MODEL_FALLBACK", "Same-tier alternatives on circuit-open"),
    FeatureSpec("content_cache", False, False, "CONTENT_CACHE", "SHA-256 keyed response cache"),
    FeatureSpec("session_compaction", False, True, "SESSION_COMPACTION", "Summarize old context"),
    FeatureSpec("session_log", False, True, "SESSION_LOG", "Append-only processing journal"),
    FeatureSpec("session_log_verbatim", False, False, "SESSION_LOG_VERBATIM", "Verbatim experiment history"),
    FeatureSpec("context_arm_ab", False, False, "CONTEXT_ARM_AB", "Context compression experiment arms", ("session_log_verbatim",)),
    FeatureSpec("context_fold_digest", False, False, "CONTEXT_FOLD_DIGEST", "CTE-CFAB-A8 (CF-AB-1 arm A8): digest catalog of every past turn plus agent-selected unfold via the peek pointer in each digest line, under the declared history budget; arms digest_unfold and digest_unfold_compressor (second-role compressor with pinned-pointer restoration) selected by ORCHESTRATOR_CONTEXT_ARM; needs context_arm_ab; runs only after TOC-SP-5 shows a binding window at the role (default off)", ("context_arm_ab",)),
    FeatureSpec("session_scratchpad", False, True, "SESSION_SCRATCHPAD", "Model-extracted semantic insights"),
    FeatureSpec("depth_model_overrides", False, True, "DEPTH_MODEL_OVERRIDES", "Map nested depth to cheaper roles"),
    FeatureSpec("resume_tokens", False, True, "RESUME_TOKENS", "Base64url continuation tokens"),
    FeatureSpec("approval_gates", False, True, "APPROVAL_GATES", "Human approval at escalation boundaries", ("resume_tokens", "side_effect_tracking")),
    FeatureSpec("binding_routing", False, False, "BINDING_ROUTING", "Priority-ordered routing overrides"),
    # Budget controls
    FeatureSpec("worker_call_budget", False, True, "WORKER_CALL_BUDGET", "Cap total REPL executions per task"),
    FeatureSpec("task_token_budget", False, True, "TASK_TOKEN_BUDGET", "Cap cumulative tokens per task"),
    FeatureSpec("final_schema_validation", False, False, "FINAL_SCHEMA_VALIDATION", "Validate FINAL() value against caller-supplied JSON Schema; retry-with-error on failure"),
    # Context-Folding
    FeatureSpec("two_level_condensation", False, False, "TWO_LEVEL_CONDENSATION", "CF Phase 1: granular + deep consolidation"),
    FeatureSpec("segment_cache_dedup", False, False, "SEGMENT_CACHE_DEDUP", "CF Phase 1+: hash-based dedup"),
    FeatureSpec("helpfulness_scoring", False, False, "HELPFULNESS_SCORING", "CF Phase 2c: heuristic helpfulness scoring"),
    FeatureSpec("process_reward_telemetry", False, False, "PROCESS_REWARD_TELEMETRY", "CF Phase 3a: process reward telemetry"),
    FeatureSpec("role_aware_compaction", False, False, "ROLE_AWARE_COMPACTION", "CF Phase 3b: role-aware profiles"),
    FeatureSpec("compaction_shadow", False, False, "COMPACTION_SHADOW", "RTG-08 option C: non-mutating compaction shadow; computes role-aware compaction + helpfulness and creates the quality monitor but never writes seg.consolidated. Still requires two_level_condensation to be reached"),
    # Context window management
    FeatureSpec("accurate_token_counting", False, False, "ACCURATE_TOKEN_COUNTING", "Use llama-server /tokenize"),
    FeatureSpec("tool_result_clearing", False, True, "TOOL_RESULT_CLEARING", "Clear stale tool output blocks"),
    # Reasoning length alarm
    FeatureSpec("reasoning_length_alarm", False, True, "REASONING_LENGTH_ALARM", "Retry verbose reasoning"),
    # MF-RR-1: one retry after a native length cutoff only when no executable
    # action/tool call was emitted and the selected backend can honor thinking-off.
    FeatureSpec("reasoning_runaway_retry", False, False, "REASONING_RUNAWAY_RETRY", "MF-RR-1: one concise thinking-off retry after a native length cutoff with no executable action; default off"),
    # Tool output compression
    FeatureSpec("corvus_file_registry", False, False, "CORVUS_FILE_REGISTRY", "CORVUS synchronized live-file registry in PromptBuilder"),
    FeatureSpec("interwhen_verify_monitor", False, False, "INTERWHEN_VERIFY_MONITOR", "Deterministic VerifyMonitor mid-stream/REPL syntax, schema, and tool-policy monitor"),
    FeatureSpec("pandora_voi_routing", False, False, "PANDORA_VOI_ROUTING", "Pandora VoI cost-gated routing inspection over Venn/episodic vs typed sidecars"),
    FeatureSpec("repl_symbolic_guard", True, True, "REPL_SYMBOLIC_GUARD", "Prevent MemRL direct-mode demotion on programmatic multi-step state-simulation prompts"),
    FeatureSpec("direct_concise_lookup", True, True, "DIRECT_CONCISE_LOOKUP", "Concise exact-value and MCQ final-line formatting hint in direct mode"),
    FeatureSpec("decision_model_routing_v2", False, True, "DECISION_MODEL_ROUTING_V2", "Domain-grounded decision-model routing with borderline frontdoor second opinions"),
    FeatureSpec("tool_output_compression", False, False, "TOOL_OUTPUT_COMPRESSION", "Compress verbose output"),
    FeatureSpec("worker_fast_routing", False, True, "WORKER_FAST_ROUTING", "Route mechanical summarization/compaction to fast worker :8102 when healthy"),
    FeatureSpec("worker_fast_tier0_verify", True, True, "WORKER_FAST_TIER0_VERIFY", "Accept fast worker direct answers only after structural verification"),
    FeatureSpec("worker_fast_repl_batch", False, True, "WORKER_FAST_REPL_BATCH", "Wave CM: 16-way parallel REPL batch/rerank on worker_fast"),
    FeatureSpec("worker_fast_escalation_brief", False, True, "WORKER_FAST_ESCALATION_BRIEF", "Wave CM: worker_fast distills case brief for escalation"),
    FeatureSpec("worker_fast_format_rescue", False, True, "WORKER_FAST_FORMAT_RESCUE", "Wave CM: worker_fast extracts answer from truncated/malformed output"),
    FeatureSpec("worker_fast_tool_compress", False, True, "WORKER_FAST_TOOL_COMPRESS", "Wave CM: worker_fast semantic compression of tool output"),
    FeatureSpec("worker_fast_deterministic_tools", False, False, "WORKER_FAST_DETERMINISTIC_TOOLS", "Opt-in extensible deterministic tool registry + 1-2 turn tool loop for worker_fast (:8102) with fail-open fallback to frontdoor; default off"),
    FeatureSpec("direct_deterministic_tools", False, False, "DIRECT_DETERMINISTIC_TOOLS", "Opt-in fast 1-2 turn deterministic tool loop (Pack 1 symbolic + Pack 2 text/datetime/json) for frontdoor and specialist roles in direct_stage with fail-open fallback; default off"),
    FeatureSpec("architect_deterministic_tools", False, False, "ARCHITECT_DETERMINISTIC_TOOLS", "Opt-in Pack 1/2 deterministic JSON tool loop in architect_general (:8074) delegation; default off per 2026-12-29 A/B NO-GO"),
    FeatureSpec("worker_fast_symbolic_tools", False, False, "WORKER_FAST_SYMBOLIC_TOOLS", "Opt-in deterministic SymPy/Python-math tool loop for worker_fast (:8102), max 2 tool turns with fail-open fallback to frontdoor; default off"),
    FeatureSpec("det_verifier_cascade", False, False, "DET_VERIFIER_CASCADE", "RTG-DET-VERIFIER-FIRST-CASCADE-1: sub-10ms AST/JSON/arithmetic/format deterministic verifier cascade pre-filter; default off"),
    # TOC-SP-6: chronological per-task trajectory artifact (also needs ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR)
    FeatureSpec("trajectory_artifact", False, True, "TRAJECTORY_ARTIFACT", "Write a per-task chronological trajectory-artifact JSONL (TOC-SP-6)"),
    # Output spill
    FeatureSpec("output_spill_to_file", False, True, "OUTPUT_SPILL_TO_FILE", "Spill truncated output to file"),
    FeatureSpec("spill_extractive_summary", False, False, "SPILL_EXTRACTIVE_SUMMARY", "REPL-EMB-3.1: spill summary is verbatim head/tail + top-k task-relevant chunks (no worker call) instead of the 512-token worker summary"),
    # Pipeline monitoring
    # P-BENCH-3 A7: eval-batch serving-class switch. Metadata/shadow support may
    # land separately, but execution routing remains off until this flag is set.
    FeatureSpec("eval_batch_serving", False, False, "EVAL_BATCH_SERVING", "Route eval batches through an evidence-gated batch-serving class"),
    # HSD
    FeatureSpec("self_speculation", False, False, "SELF_SPECULATION", "Self-speculation with layer-exit draft"),
    FeatureSpec("hierarchical_speculation", False, False, "HIERARCHICAL_SPECULATION", "Hierarchical intermediate verification"),
    # LangGraph pre-migration
    FeatureSpec("state_history_snapshots", False, False, "STATE_HISTORY_SNAPSHOTS", "Full TaskState snapshots each turn"),
    FeatureSpec("generalized_interrupts", False, False, "GENERALIZED_INTERRUPTS", "Pluggable interrupt conditions", ("approval_gates", "resume_tokens")),
    # LangGraph migration
    FeatureSpec("langgraph_bridge", False, False, "LANGGRAPH_BRIDGE", "LangGraph Phase 1: hybrid bridge"),
    FeatureSpec("langgraph_ingest", False, False, "LANGGRAPH_INGEST", "LangGraph Phase 3: IngestNode"),
    FeatureSpec("langgraph_architect", False, False, "LANGGRAPH_ARCHITECT", "LangGraph Phase 3: ArchitectNode"),
    FeatureSpec("langgraph_worker", False, False, "LANGGRAPH_WORKER", "LangGraph Phase 3: WorkerNode"),
    FeatureSpec("langgraph_frontdoor", False, False, "LANGGRAPH_FRONTDOOR", "LangGraph Phase 3: FrontdoorNode"),
    FeatureSpec("langgraph_coder", False, False, "LANGGRAPH_CODER", "LangGraph Phase 3: CoderNode"),
    FeatureSpec("langgraph_coder_escalation", False, False, "LANGGRAPH_CODER_ESCALATION", "LangGraph Phase 3: CoderEscalationNode"),
    # Conversation Management
    FeatureSpec("injection_scanning", False, True, "INJECTION_SCANNING", "B7: prompt injection scanning"),
    FeatureSpec("skill_injection_scan", False, False, "SKILL_INJECTION_SCAN", "CT-19b: warn-only injection scan at SkillBank.store / PromptForge failure_context; flags to a ledger, accept/reject unchanged", ("injection_scanning",)),
    FeatureSpec("context_compression", False, False, "CONTEXT_COMPRESSION", "B2: protected-zone compression"),
    FeatureSpec("session_keyed_fold_cache", False, False, "SESSION_KEYED_FOLD_CACHE", "ORCH-FOLD-CACHE-1 (HS-4 3.6): /v1 history fold keyed by (x_session_id, fold_watermark); re-emits the byte-identical folded prefix between fold boundaries to preserve the llama-server KV prefix cache; fold failures are counted and logged loudly; needs context_compression and an x_session_id; off = per-request B2 fold exactly as before", ("context_compression",)),
    FeatureSpec("user_modeling", False, False, "USER_MODELING", "B1: cross-session user preferences", ("injection_scanning",)),
    FeatureSpec("session_token_budget", False, False, "SESSION_TOKEN_BUDGET", "B5: per-session token budget"),
    # Claude Code Local
    FeatureSpec("claude_code_mcp_chat", False, False, "CLAUDE_CODE_MCP_CHAT", "CC Local: MCP chat delegation"),
    # HS-4 P0.2: refuse (422) an agentic-shell /v1 request that lacks x_session_id
    # (OpenCode user-agent or x_tool_mode=client) — a failed session plugin is only
    # logged by OpenCode, so without this it degrades silently. Other clients unaffected.
    FeatureSpec("v1_client_session_guard", True, True, "V1_CLIENT_SESSION_GUARD", "HS-4: require x_session_id from OpenCode/client-tool-mode /v1 requests"),
    # HS-19a stage 1 ("Linked"): record the harness subagent tree on /v1 — the
    # x-parent-session-id header OpenCode already sends (plus HS-16's session-header
    # fallback and the typed x_parent_session_id / x_agent_name body keys) into the
    # inference-tap request_keys and the progress (session) log. RECORD ONLY: model
    # selection is unchanged. Default OFF in test and prod; off = byte-identical.
    # HS-19d stage 2 "Scheduled" dispatch (gate -> plan -> size -> select -> aggregate), design
    # docs/design/hs19-stage2-dispatch-20260927.md. All default OFF in test and prod; off = byte-identical.
    FeatureSpec("dispatch_scheduler", False, False, "DISPATCH_SCHEDULER", "HS-19d P2: readiness-DAG dispatcher with live-/slots admission (required by dispatch_plan)"),
    FeatureSpec("dispatch_gate_shadow", False, False, "DISPATCH_GATE_SHADOW", "HS-19d P3a: record the dispatch.mode gate decision on /chat; changes nothing"),
    FeatureSpec("dispatch_plan", False, False, "DISPATCH_PLAN", "HS-19d P3b: front door A live (gate -> plan -> size -> select -> aggregate); needs dispatch_scheduler"),
    FeatureSpec("dispatch_scout", False, False, "DISPATCH_SCOUT", "HS-19d P3c: route the gate's scout decision through stage 6.8 scouts"),
    FeatureSpec("hs19_interface_contract", False, False, "HS19_INTERFACE_CONTRACT", "HS-19 dual-door harness boundary with isolated REPLs and server-owned backpressure"),
    FeatureSpec("hs19_eval_pins", False, False, "HS19_EVAL_PINS", "Allow eval role pins under HS-19 when X-Orchestrator-Eval is explicitly set"),
    FeatureSpec("v1_subagent_link", False, False, "V1_SUBAGENT_LINK", "HS-19a stage 1: record harness subagent parent/child links on /v1 (tap + session log); never changes model selection"),
    # TE-1 (UFH-13) / HS-4 P4 subset: let a /v1 frontdoor answer take /chat's own
    # post-answer escalation hooks (quality escalation to coder_escalation and the
    # MemRL review gate to architect_general), OPT-IN per request via
    # x_escalation=auto|architect_general (absent or off = no escalation), with an
    # escalation receipt in the tap. Default OFF in test and prod. Flag off, or flag
    # on with the key absent, = byte-identical (golden-pinned in
    # test_v1_escalation_off_golden.py), so enabling it changes no unkeyed traffic.
    FeatureSpec("v1_escalation", False, False, "V1_ESCALATION", "TE-1: /v1 frontdoor answers may escalate through /chat's quality-escalation and review-gate hooks, opt-in per request (x_escalation=auto|architect_general; absent/off = none); default off"),
    # RI-23 / OP-69 (a), 2026-09-29: thinking-on roles (live stack priors: --jinja AND
    # acceleration.enable_thinking true — today the :8083 27B's architect_critic /
    # coder_escalation / ingest_long_context) move from /completion to the
    # /v1/chat/completions lane, so their GGUF chat template and registry
    # chat_template_kwargs (enable_thinking, reasoning_effort) take effect and the server
    # splits reasoning into reasoning_content. Read LIVE per request by both the backend
    # router and the orchestrator-side template skip, so the two cannot disagree across a
    # runtime flip. Default OFF in test and prod; flag off = byte-identical (RI-23b A/B).
    # UFH14-LB11.1: the REPL stop sequence "\n```\n" can cut a thinking role's /completion turn
    # inside an unclosed <think>; the extractor drops that text so the turn is wasted. ON: such a
    # turn is continued once (fence restored, no fence stop, output trimmed at the first closing
    # fence after </think>). Default OFF = byte-identical; the diag counter
    # turn_ended_in_unclosed_think is recorded regardless.
    FeatureSpec("repl_think_fence_continue", False, False, "REPL_THINK_FENCE_CONTINUE", "UFH14-LB11.1: continue a REPL turn once when the fence stop sequence cut it inside an unclosed <think> (thinking roles on raw /completion); default off"),
    FeatureSpec("repl_child_lane", False, False, "REPL_CHILD_LANE", "D-RI-CONTAIN-T2: REPL cells run in a warm, killable, Landlock+seccomp+RLIMIT/cgroup-limited CPython child with parent-brokered callbacks (src/repl_environment/child_lane.py); fails closed, never falls back inline; implies repl_tool_arg_validation and the structured exception schema; runtime-toggleable via POST /config; default off", env_on="1", env_off="0"),
    FeatureSpec("repl_tool_arg_validation", False, False, "REPL_TOOL_ARG_VALIDATION", "D-RI-CONTAIN (e)/(a): per-tool argument validation inside every REPL-exposed tool (src/repl_environment/tool_arg_validation.py) and the bounded structured exception schema for tool/REPL errors; tool wrappers are installed when a REPL environment is built; default off", env_on="1", env_off="0"),
    # SEC-MODEL-4LAYER-L3L4-MONTY-1: operator-approved default-ON 2026-12-26 (test AND prod). Adapter errors fail
    # CLOSED (the cell is refused, never re-run through an ungated exec); only screen/feature routing reaches the
    # parent's AST-gated CPython REPL. ORCHESTRATOR_MONTY_REPL=0 or POST /config turns it off.
    FeatureSpec("monty_repl", True, True, "MONTY_REPL", "D-RI-MONTY-LANE: route REPL cells to a confined pydantic-monty worker with a static screen; screened/unsupported cells run on the AST-gated CPython REPL, adapter errors fail closed (src/repl_environment/monty_adapter.py); default ON in test AND prod (operator-approved 2026-12-26); hot-swappable via POST /config"),
    FeatureSpec("thinking_roles_chat_lane", False, False, "THINKING_ROLES_CHAT_LANE", "RI-23: thinking-on roles (jinja + enable_thinking) route through /v1/chat/completions so chat_template_kwargs apply and reasoning_content is split and surfaced; short structured calls (review verdict, plan review/plan JSON) run thinking-off per call; default off pending the RI-23b A/B"),
    FeatureSpec("repl_thinking_budget", False, False, "REPL_THINKING_BUDGET", "Opt-in request and router-selected reasoning/generation budgets on chat turns; default off"),
    # Q38-T10 / Q38-T10.1 (operator ruling 2026-10-20, per-role parity): eval, judge, replay and
    # machine-parsed roles must emit output identical to non-speculative decoding. When ON, those
    # callers (eval_tower llm_judge + rubric judge, model_grader, coherence_judge, the judge_redundancy
    # and routing_replay CLIs) send the per-request llama-server field `speculative.n_max: 0`
    # (src/spec_policy.py). Serving callers never send it. Test default OFF = payloads byte-identical
    # to legacy. Prod default ON since 2026-10-20: the Q38-T10.1 control arm PASSED (per-request n_max 0
    # token-identical to a spec-off server, 20/20 alone and 20/20 beside a speculating slot).
    FeatureSpec("spec_off_bitwise_roles", False, True, "SPEC_OFF_BITWISE_ROLES", "Q38-T10: bitwise-required roles (judges, grader, replay CLIs) send per-request speculative.n_max=0; ON in prod after the Q38-T10.1 control arm passed 2026-10-20 (test default stays off)"),
    # Web research reranking
    FeatureSpec("web_research_rerank", False, False, "WEB_RESEARCH_RERANK", "ColBERT snippet reranking in web_research pipeline"),
    # Routing telemetry
    FeatureSpec("logit_probe", False, False, "LOGIT_PROBE", "First-token logprob capture for learned routing P1.5"),
    # NIB2-45 MindDR deep research mode (three-agent pipeline, feature-flag-gated at pipeline entry)
    FeatureSpec("deep_research_mode", False, False, "DEEP_RESEARCH_MODE", "NIB2-45 MindDR Phase 1: three-agent research pipeline"),
    # intake-607 harness cluster (default-off; shadow/observe only)
    FeatureSpec("ure_uncertainty_shadow_log", False, False, "URE_UNCERTAINTY_SHADOW_LOG", "URE-1: shadow-log routing decision-uncertainty (J10); changes no routing behavior"),
    FeatureSpec("ure_uncertainty_escalation", False, False, "URE_UNCERTAINTY_ESCALATION", "URE-1: calibrated uncertainty-quantified escalation signal (shadow telemetry only when on; default off)"),
    FeatureSpec("uncertainty_escalation_signal", False, False, "UNCERTAINTY_ESCALATION_SIGNAL", "URE-1: calibrated uncertainty-quantified escalation signal gate (off/shadow/enforce; default off)"),
    FeatureSpec("batch_edit_mode", False, False, "BATCH_EDIT_MODE", "BEP-1: coder emits one structured patch set after reasoning instead of interleaved REPL (J8)"),
    FeatureSpec("interleaved_edit_rider", False, False, "INTERLEAVED_EDIT_RIDER", "BEP-2 baseline: per-turn rider instructing coder/architect to apply interleaved file edits (vs answering in prose); experiment-only, default-off"),
    FeatureSpec("dcp_pre_assembly", False, False, "DCP_PRE_ASSEMBLY", "DCP-4 (J7): advisory delegation context pre-assembly — seed the specialist with a budget-bounded code bundle; reactive discovery stays on; default-off"),
    FeatureSpec("dcp_for_consult", False, False, "DCP_FOR_CONSULT", "Internal consults may reuse DCP pre-assembled context; requires dcp_pre_assembly", ("dcp_pre_assembly",)),
    FeatureSpec("dcp_colbert_prior_decisions", False, False, "DCP_COLBERT_PRIOR_DECISIONS", "TOC-CMP-13: optional fail-closed ColBERT KB prior-decisions retriever source in delegation context pre-assembly; requires dcp_pre_assembly (default off)", ("dcp_pre_assembly",)),
    FeatureSpec("review_before_commit_consult", False, False, "REVIEW_BEFORE_COMMIT_CONSULT", "P2 internal interaction: architect_general review_before_commit consult at the edit-transaction seam"),
    FeatureSpec("review_before_commit_targeted_gate", False, False, "REVIEW_BEFORE_COMMIT_TARGETED_GATE", "J17: restrict review_before_commit consults to high-risk edit shapes"),
    FeatureSpec("per_query_material_at_tail", False, False, "PER_QUERY_MATERIAL_AT_TAIL", "UFH14-B4d: append per-query CoT nudges after the prompt to preserve its stable cache prefix"),
    FeatureSpec("dispatch_prefix_grouping", False, False, "DISPATCH_PREFIX_GROUPING", "Group sibling fan-out calls by exact prompt prefix within a backend pool (default off)"),
    # RTE-Prefix (repl-turn-efficiency): render the fixed sections (task,
    # instruction) BEFORE the per-turn-mutating sections (state, context,
    # reference_code) in RootLMPrompt.to_string(), so successive REPL turns
    # share a longer prompt prefix and llama-server KV cache reuse pays off.
    # Default-off: behavioral change to the prompt, needs A/B validation first.
    FeatureSpec("ufh14_c1_stack_policy", False, False, "UFH14_C1_STACK_POLICY", "UFH14-C1: enforce ratified 5-role x 6-dim stack policy, Delete-Lens guardrails and 422-by-design multi-endpoint passthrough (src/scheduling/ufh14_c1_stack_policy.py); default off"),
    FeatureSpec("prefix_stable_order", False, False, "PREFIX_STABLE_ORDER", "RTE-Prefix: put fixed prompt sections before per-turn-mutating ones so REPL turns share a longer cache prefix"),
    # RTE-PFX-3: render the root-LM "Turn N" counter as the builder prompt's LAST line
    # instead of the head of the state block, so consecutive REPL turns share the state
    # block (and, in legacy order, the task text) as cache prefix. Default-off: prompt
    # bytes change when on; flag off is byte-identical.
    FeatureSpec("repl_turn_counter_tail", False, False, "REPL_TURN_COUNTER_TAIL", "RTE-PFX-3: move the root-LM Turn N counter from the state-block head to the prompt tail"),
    # CT-21 (DP-G ruling 2026-10-22, "Hold; architect trial"): boundary-only
    # "data, not instructions" sentence directly above the untrusted block in the
    # architect_investigate (evidence bundle) and architect_synthesis (specialist
    # report) prompts only. Worker/REPL roles never change. Default-off; trial only.
    FeatureSpec("architect_untrusted_boundary_sentence", False, False, "ARCHITECT_UNTRUSTED_BOUNDARY_SENTENCE", "CT-21: architect-only boundary sentence above untrusted evidence/report blocks (trial; default off)"),
    # UFH14-B1 F1 (D1): add the derived silent-prefill allowance (serving_params:
    # measured prefill rate of THIS server x THIS prompt) to the HTTP timeout of
    # long-prompt calls — primitives calls with no request deadline, and the
    # passthrough read timeout (raised, never lowered). A deadlined call is
    # clamped back to its deadline regardless. The serving_params record block
    # (allowance, at_risk, doomed) is written whether this is on or off.
    # Default-off in BOTH: it lengthens timeouts (weaker hang detection) and the
    # rate has no live samples yet — flip after a doomed-count window.
    FeatureSpec("derived_prefill_timeout", False, False, "DERIVED_PREFILL_TIMEOUT", "UFH14-B1 F1: add the measured silent-prefill allowance to long-prompt call timeouts (no-deadline primitives calls; passthrough read timeout raised, never lowered)"),
    # UFH14-B1 F2 (D4): wall-time forced-answer turn in the REPL graph. Once the
    # elapsed share of the request budget reaches ORCHESTRATOR_REPL_ANSWER_FORCE_FRAC
    # (default 0.65, F12), the turn prompt demands FINAL(best answer) now and
    # that turn skips session compaction. Default-off in BOTH: prompt change.
    # UFH14-B1: session compaction rewrites TaskState.context, which no turn
    # prompt renders; its worker_general index call therefore reached no model.
    # Off = deterministic index, no LLM call (the bug fix). On = the old LLM
    # index with its input capped to the worker's window, for a future renderer.
    FeatureSpec("session_compaction_llm_index", False, False, "SESSION_COMPACTION_LLM_INDEX", "UFH14-B1: LLM-written compaction index (worker_general, input capped to its window); off = deterministic index, since TaskState.context is not rendered into turn prompts"),
    FeatureSpec("compaction_failed_action_ledger", False, False, "COMPACTION_FAILED_ACTION_LEDGER", "HAR-COMPACT-LEDGER-1 (DMC-5 integrity, intake-2875): session compaction keeps every failed tool-call line verbatim in a ledger block and restores pinned pointers (paths, IDs, numbers) byte-exact when the compacted text lost them. Logic in src/graph/compaction.py::apply_integrity. Off = unchanged compaction output"),
    # OAB-19 (operator decision 2026-11-18): REPL turns keep their full context. Session compaction
    # rewrites TaskState.context, which no REPL turn prompt renders, so on a REPL turn it only produced
    # an externalised file and a rewritten field nobody reads. Retired by default (like the worker
    # summarisation in UFH14-B1). On = the old per-turn compaction call, still reachable. Runtime-toggleable
    # (POST /config) and on the autopilot surface; never pin it observe-only. A prompt that would
    # overflow the window is NOT silently trimmed: the server refuses it and the turn fails with an
    # explicit ContextOverflowError (graph/helpers._execute_turn).
    FeatureSpec("repl_compaction", False, False, "REPL_COMPACTION", "OAB-19: run session compaction on REPL turns (off = retired; REPL turns keep full context, since TaskState.context is not rendered into turn prompts)"),
    FeatureSpec("repl_answer_force", False, False, "REPL_ANSWER_FORCE", "UFH14-B1 F2: wall-time forced-answer turn (FINAL now at a fraction of the request budget; no compaction on that turn)"),
    # REPL harness-robustness guards (taskflow canary: a local 35B scored 0/10 from harness failures alone).
    # All default OFF, runtime-toggleable (POST /config) and on the autopilot flag surface.
    FeatureSpec("repl_syntax_loop_breaker", False, False, "REPL_SYNTAX_LOOP_BREAKER", "Harness guard A: count consecutive SyntaxError REPL turns per task; at 2 append a one-shot 'emit a minimal valid snippet' hint to the parser error, at 3 end the task as a harness failure (harness:syntax_loop) instead of burning turns/escalating"),
    FeatureSpec("repl_plan_narration_nudge", False, False, "REPL_PLAN_NARRATION_NUDGE", "Harness guard B: a prose-only turn that narrates a plan ('I will', 'Let me', 'Next I', 'First,', 'Plan:') is not rescued into a bogus FINAL; it gets a continue-nudge ('emit one python block now') counted by MAX_CONSECUTIVE_NUDGES"),
    FeatureSpec("harness_failure_ratio_guard", False, False, "HARNESS_FAILURE_RATIO_GUARD", "Harness guard C: when REPL+tool failures / turns >= 0.5 over >= 4 turns, mark artifacts harness_suspect=True and refuse tier escalation (the harness, not the model, is failing)"),
    # Prefix-cache layout (hybrid Qwen3.6-35B-A3B cannot --cache-reuse; it rolls back to context checkpoints, so a
    # byte change early in the prompt or a rewrite of earlier turns discards most of the KV cache). All default OFF.
    FeatureSpec("prompt_stable_prefix", False, False, "PROMPT_STABLE_PREFIX", "Prefix-cache layout (a): REPL root prompt renders system/tools/rules/task/instruction first (the stable prefix); the per-request selected-tools block, the previous-turns history and then the volatile state/last-output/turn counter follow, and selected tools are listed sorted by name. Off = legacy layout, byte-identical"),
    FeatureSpec("history_append_only", False, False, "HISTORY_APPEND_ONLY", "Prefix-cache layout (b): REPL turn memory (repl_turn_memory, N>0) keeps every turn until a char budget is hit, then drops the oldest turns once, down to half the budget (instead of sliding the N-turn window every turn); the /v1 B2 history fold (context_compression) only runs past a hard size. Off = C3 sliding window exactly as before"),
    FeatureSpec("tool_output_bound", False, False, "TOOL_OUTPUT_BOUND", "Prefix-cache layout (c): tool/REPL output and error text stored in REPL turn memory is cut to 2000 chars (3:1 head:tail, deterministic marker) when stored. Off = the 4000-char render-time clip only"),
    FeatureSpec("stream_degeneration_guard", False, False, "STREAM_DEGENERATION_GUARD", "Streaming chat path (llama_server _infer_chat_completions_stream): request timings_per_token and abort the stream (close the connection, retryable request_error, no tier escalation) when rolling MTP draft acceptance < 0.2 over >= 512 tokens or the word 6-gram repeat ratio over the last 4000 chars >= 0.6 (Qwen3.6-35B-A3B degenerates to the 4096 cap in ~1% of requests). Off = no detection and byte-identical request bodies"),
    FeatureSpec("tool_call_parse_error_retry", False, False, "TOOL_CALL_PARSE_ERROR_RETRY", "llama_server chat-completions (batch incl. the /v1 client-tool path, and the stream path): when the SERVER fails to parse a tool call, re-prompt ONCE in the same session with a short correction. Triggers: error.type == tool_call_parse_error (autokernel strict Qwen parser, PFXC-TOOLPARSE: HTTP 500 body or SSE error event; keyed on the type, never the status, so other 5xx stay on the infra path) and native tool parser loss (current servers; a truncated opener is not retried). A second failure raises a format error (FORMAT is no-escalate: no tier escalation, no model fallback; /v1 clients get an error). Counted by role and outcome (retried_ok|failed); raw_excerpt goes to telemetry only. Off = no detection, identical behaviour"),
    FeatureSpec("tool_call_arg_leak_guard", False, False, "TOOL_CALL_ARG_LEAK_GUARD", "Client-side belt-and-braces beside tool_call_parse_error_retry (same retry seam, llama_server chat-completions incl. the /v1 client-tool path): reject parsed tool-call argument values (recursing into dicts/lists) containing tool-call markup (<parameter=, <function=, <tool_call>, </tool_call>, </parameter>, </function>) that the server's parser copied from malformed nested XML. Re-prompts ONCE (shared with the parse-error flag: one retry per call, not two); a second leak fails as a model format error (FORMAT is no-escalate: no tier escalation, no model fallback). Counted by role, trigger arg_leak and outcome. Off = no validation, identical behaviour"),
    # intake-614/615 DAR-6 scaffolding (default-off in BOTH test and prod; no production routing until DAR-6.5 A/B clears)
    # P21.A test-time compute: DeepConf offline confidence-filtered self-consistency (intake-603)
    FeatureSpec("deepconf", False, False, "DEEPCONF", "DeepConf offline confidence-filtered self-consistency"),
    # RD-5 Reviewer decision plane (shadow/enforce split; intake-849 P2). Both default-off
    # in BOTH test and prod. review_decision_shadow has NO dependencies on purpose — it is
    # the DECOUPLED shadow-emission path: plan_review requires memrl (see validate()), but
    # the decision-plane shadow machinery must be able to flow WITHOUT flipping plan_review
    # (and therefore without requiring memrl). Always-on trace emission (TM-3) is independent
    # of both flags. A4-M2: NO orchestrator runtime code currently reads
    # review_decision_shadow — shadow_decide() is called unconditionally by the offline
    # scripts/review/review_replay_50.py, so the flag is declarative only and attesting it
    # on uvicorn workers proves nothing about TM-8 coverage. Do not use it as a gate.
    FeatureSpec("review_decision_shadow", False, False, "REVIEW_DECISION_SHADOW", "RD-5: declarative only (A4-M2) — no runtime code reads it; shadow_decide runs unconditionally from the offline replay. Decoupled from plan_review→memrl (no dependencies)."),
    FeatureSpec("review_semantics_serving", False, False, "REVIEW_SEMANTICS_SERVING", "EV-23: apply the policy reducer / authority / durable escalation sink to live delegation reviews (narrow-only, fail-closed). Default OFF."),
    FeatureSpec("review_decision_enforce", False, False, "REVIEW_DECISION_ENFORCE", "RD-5: ACT on review-plane decisions. Default OFF and BLOCKED on the H-LB LB-6 latency/sampling budget gate — do not enable until that gate passes."),
    # gpu-serving-tie-in-program P0-7: role-agnostic GPU-resident shadow lane
    # (MI210). Default-off in BOTH test and prod. Gates only the lane's
    # scaffolding surfaces (np_ceiling policy loader + preflight tooling); the
    # lane serves NO production traffic until the P3-3 three-gates sign-off
    # (shadow-only invariant, program decision D3).
    FeatureSpec("gpu_shadow_lane", False, False, "GPU_SHADOW_LANE", "GPU-resident shadow serving lane (MI210): tenant-as-data scaffolding, shadow-only"),
    # Typed decision plane (TD-1, intake-1473): one-pass choice/score/noul
    # decisions over the llm_call seam. Default-off in BOTH test and prod;
    # TD-1 ships the core only and is NOT wired into any live route — TD-5
    # performs the wiring under this flag.
    FeatureSpec("typed_decisions", False, False, "TYPED_DECISIONS", "TD-1: one-pass typed decision plane (choice/score/noul)"),
    # TD-5: observability-only shadow of the incumbent routing decision. The
    # flag alone is not enough — a log path must also be configured via
    # ORCHESTRATOR_TYPED_DECISIONS_SHADOW_LOG, otherwise submit_shadow no-ops.
    FeatureSpec("typed_decisions_shadow", False, False, "TYPED_DECISIONS_SHADOW", "TD-5: log one typed-decision shadow call beside the incumbent routing decision; never changes routing"),
    # TD-4: closed-set typed selection of tool-call arguments, wired at the
    # REPL tool dispatch chokepoint (src/repl_environment/context.py). The
    # typed arm is fail-open: any decline keeps the model-provided arguments.
    FeatureSpec("typed_decisions_tool_args", False, False, "TYPED_DECISIONS_TOOL_ARGS", "TD-4: closed-set typed selection of tool-call arguments; fail-open to the model-provided arguments"),
    # TD-29.M2: validate-first for the tool-argument shadow. Only meaningful with typed_decisions_tool_args on.
    FeatureSpec("typed_decisions_validate_first", False, False, "TYPED_DECISIONS_VALIDATE_FIRST", "TD-29.M2: validate the original tool kwargs against the lossless schema before any typed repair call; valid = zero repair calls, unsupported constraints refused, shadow only"),
    # TD-19 Option C (2026-11-30): unified CPU Q8_0 typed-decision sidecar split by question family
    # using both #40a damped Forward-Euler latent-loop-optimized models (0 MiB MI210 VRAM, 13.2 GiB RAM):
    #   - elephant-1 (Q8_0, 8.9 GiB, non-causal openjev, LLAMA_QWEN35_EULER_LOOP=14:18:2:block:0.0:overwrite)
    #     -> domain / coherence / tool_selection / routing / prepared_action / tool_args / codemode_tools / credibility_judge
    #   - KnowLine-4B-Gen5.5 (Q8_0, 4.3 GiB, causal --header, LLAMA_QWEN35_EULER_LOOP=12:16:2:block:0.0:overwrite)
    #     -> priority / triage / ood / fast_gate
    # Default OFF in test and prod; off = 100% existing typed_decisions behavior preserved.
    FeatureSpec("decision_model_prefix_cache", False, False, "DECISION_MODEL_PREFIX_CACHE", "Wave A: prefix-stable Option C catalogues with pinned cached slots"),
    FeatureSpec("decision_model_pre_routing", False, False, "DECISION_MODEL_PRE_ROUTING", "Wave A: bounded KnowLine pre-routing complexity and abstention gate"),
    FeatureSpec("typed_decisions_cpu_sidecar", False, False, "TYPED_DECISIONS_CPU_SIDECAR", "TD-19 Option C: route typed-decision question families to the unified CPU Q8_0 #40a latent-loop sidecar pair (elephant-1 14:18:2:block:0.0:overwrite for domain/coherence/tool_selection/routing/prepared_action/tool_args/codemode_tools/credibility_judge; KnowLine-4B-Gen5.5 12:16:2:block:0.0:overwrite causal --header for priority/triage/ood/fast_gate; 0 MiB VRAM, 13.2 GiB host RAM; default off)"),
    # UFH-12 REPL-EMB-1.1/1.4: placement-aware pooled embedding client with the
    # neighbour in-flight cap (src/embedding_pool/). Default OFF in BOTH test and
    # prod; with it off the factories return None and no consumer is migrated.
    FeatureSpec("repl_embedding_pool", False, False, "REPL_EMBEDDING_POOL", "UFH-12 REPL-EMB-1.1/1.4: pooled embedding client with placement-aware scheduling and the busy-frontdoor neighbour cap"),
    # ── Flag surface (2026-11-18): codemode / tool-picker / REPL / document knobs that used to be
    # env-only. Registering them here puts them on the autopilot manipulation surface (POST /config,
    # StructuralLab flag trials, the planner flag block) and makes them toggle at runtime: the code
    # paths read them through ``src.flag_env.flag_env()``, which overlays the shared runtime-flag file
    # on ``os.environ``. With no runtime override the env value is returned untouched, so a flag that
    # is not toggled behaves byte-identically. ``env_var`` is the ORIGINAL env name (unchanged).
    FeatureSpec("tool_selector", False, False, "TOOL_SELECTOR", "CM-1 hardened tool picker: narrow the per-request tool list (native /v1 path + REPL prompt); ORCHESTRATOR_TOOL_SELECTOR=embed|oneshot selects the variant (runtime ON = embed); fails open to the full list; embeds through the pooled embedder, so it needs repl_embedding_pool (without it the picker is not wired and every request gets the full list)", ("repl_embedding_pool",), env_parse=_env_in("embed", "oneshot"), env_on="embed", env_off="off"),
    FeatureSpec("trace_navigation_tools", False, False, "TRACE_NAVIGATION_TOOLS", "UTM-B1: model-facing read-only trace navigation (ms.search / ms.expand on the MCP server, ms_search / ms_expand as REPL tools through the shared tool broker); each call is scoped to the caller's own session (default off until measured; the MCP server reads it at startup)"),
    FeatureSpec("trace_navigation_cross_session", False, False, "TRACE_NAVIGATION_CROSS_SESSION", "UTM-B1: allow scope=\"all\" on ms.search / ms.expand to read trace rows from ANY session (privacy setting, default off; needs trace_navigation_tools)", ("trace_navigation_tools",)),
    FeatureSpec("tool_surface_logging", False, False, "TOOL_SURFACE_LOGGING", "UFH14-TOOLS-1: per-turn JSONL of the REPL-global and registry-tool counts each role can see (logs/tool_surface)"),
    FeatureSpec("autopilot_bsv2_accept_gate", False, False, "BSV2_ACCEPT_GATE", "BSV-2: mutation accept path runs a fresh pre-mutation baseline eval and keeps a prompt/GEPA/code mutation only when the paired report passes and signature severity is not blocking. Read by scripts/autopilot/actions.py::_bsv2_accepts (env AUTOPILOT_BSV2_ACCEPT_GATE; AUTOPILOT_BSV2_MIN_SHARED_QIDS / AUTOPILOT_BSV2_MAX_ACCURACY_REGRESSION tune it). Off = single-eval accept", env_name="AUTOPILOT_BSV2_ACCEPT_GATE", env_on="1", env_off="0"),
    FeatureSpec("autopilot_bsv2_accept_rigor", False, False, "BSV2_ACCEPT_RIGOR", "AP-BSV2-RIGOR-GATE-CODE: extends autopilot_bsv2_accept_gate (must also be on) with R1 disjoint accept tasks, R2 fresh parent re-run, R3 sealed test split, R4 per-round decision record (status split + tokens per accepted gain), R5 budget in rollouts/tokens. Fail-closed: unknown proposal qid set blocks. State in autopilot state bsv2_rigor; logic in scripts/autopilot/bsv2_accept_rigor.py", env_name="AUTOPILOT_BSV2_ACCEPT_RIGOR", env_on="1", env_off="0"),
    FeatureSpec("autopilot_lh_layer_taxonomy", False, False, "LH_LAYER_TAXONOMY", "AP-LH-DISTILL (Life-Harness four-layer taxonomy, HIL-2 item 24): the mutation proposer's failure context carries a Harness Layer Diagnosis (implicated layer from the failing traces + the EXISTING surfaces each layer may edit) and every mutation/structural trial journals its layer (action_realization / environment_contract / trajectory_regulation / procedural_skill, or the legacy kind prompt / routing / flag) in eval_details.details.harness_layer. Annotation only, never gates a proposal. Logic in scripts/autopilot/harness_layers.py; read by scripts/autopilot/actions.py (env AUTOPILOT_LH_LAYER_TAXONOMY). Off = unchanged context and rows", env_name="AUTOPILOT_LH_LAYER_TAXONOMY", env_on="1", env_off="0"),
    FeatureSpec("autopilot_lh_trace_replay_precheck", False, False, "LH_TRACE_REPLAY_PRECHECK", "AP-LH-DISTILL (HIL-2 item 24 trace replay): before a structural_experiment flag proposal pays for an eval, replay it with NO model call against the failing trace(s) that motivated it; a guard whose firing predicate (built from the real guard's own patterns, over-approximating it) fires on none of the motivating traces is skipped (SkipOutcome, journaled reason trace_replay_precheck) ONLY when every motivating trace has complete=True (a whole-trajectory capture) and no truncation marker; the current tap-tail trace bank is never complete, so today the status is inconclusive and the pre-check is observe-only. A rejection still counts toward the consecutive-skip pause and is shown to the planner like any skip. Prompt/code edits, flags without a predicate (incl. stream_degeneration_guard, tool_call_parse_error_retry) are recorded not_replayable and proceed. Logic in scripts/autopilot/harness_layers.py; read by scripts/autopilot/actions.py (env AUTOPILOT_LH_TRACE_REPLAY_PRECHECK). Off = no pre-check", env_name="AUTOPILOT_LH_TRACE_REPLAY_PRECHECK", env_on="1", env_off="0"),
    FeatureSpec("autopilot_lh_whole_trajectory_capture", False, False, "LH_WHOLE_TRAJECTORY_CAPTURE", "AP-LH-WHOLE-TRAJECTORY-CAPTURE: bank each FAILURE trial's contrastive trace from a whole-trajectory join (inference-tap events by eval batch id + REPL-tap result blocks by task id, no tail cut) with complete=True / source=whole_trajectory ONLY when completeness is proven (both tap windows cover the trial, every request has start+end, every REPL exec has its result, nothing cut by the tap, under the per-trial cap); a cap hit or any gap banks complete=False. Lets the autopilot_lh_trace_replay_precheck reject. Writes an id+length header line before each REPL result block in repl_tap.log (src/graph/helpers.py, src/graph/repl_tap.py). Logic in scripts/autopilot/whole_trajectory_capture.py; read by scripts/autopilot/autopilot.py and eval_tower.py (env AUTOPILOT_LH_WHOLE_TRAJECTORY_CAPTURE). Off = legacy tap-tail capture, tap bytes and bank items unchanged", env_name="AUTOPILOT_LH_WHOLE_TRAJECTORY_CAPTURE", env_on="1", env_off="0"),
    FeatureSpec("autopilot_alfworld_suite", False, False, "ALFWORLD_SUITE", "AP-ALFWORLD-SUITE: a small rotating ALFWorld slice (default 5 episodes, TRAIN split train_valid only, never the sealed TEST split new_std) rides on the journaled T1 eval. Episodes run in the Life-Harness native ALFWorld venv through a subprocess driver against the served model under test (orchestrator /v1/chat/completions, client tool take_action); episode success = 1; rows carry split-qualified qids alfworld:<split>:<index> and an R4 status, sit in partition alfworld (excluded from the scalar quality/speed aggregate, visible to the paired accept gate), and the T1 core_id gains an _alfw<n>_<hash> suffix. New_std qids join the BSV-2 rigor sealed set (R3). Logic in scripts/autopilot/alfworld_suite.py + alfworld_episode_driver.py; read by scripts/autopilot/eval_tower.py::eval_t1 (env AUTOPILOT_ALFWORLD_SUITE; AUTOPILOT_ALFWORLD_N / _MAX_STEPS / _EPISODE_WALL_S / _BATCH_WALL_S / _ROLE / _ENDPOINT tune it). Off = no suite change, no new core_id", env_name="AUTOPILOT_ALFWORLD_SUITE", env_on="1", env_off="0"),
    FeatureSpec("autopilot_speed_physical_bound", False, False, "SPEED_PHYSICAL_BOUND", "AP-72: SafetyGate marks a trial invalid when its reported speed exceeds the per-model physical ceiling in orchestration/autopilot_speed_ceilings.yaml (measured decode roofline x slots x 1.10); unknown model = no bound (fail-open). Read by scripts/autopilot/safety_gate.py per verdict; AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS, when set, overrides the table", env_name="AUTOPILOT_SPEED_PHYSICAL_BOUND", env_on="1", env_off="0"),
    # W-23 (AP-27): deterministic EvalTower T0/T1/T2 RLVR verification functions.
    FeatureSpec("autopilot_rlvr_verifiers", False, False, "RLVR_VERIFIERS", "AP-27 (W-23): formalize EvalTower T0/T1/T2 EvalResult/QuestionResult records through deterministic EvalTowerRLVRVerifier into bounded scalar + decomposed RLVRRewardSignal with SHA-256 digests; observe-only on SafetyGate/journal, zero SafetyGate accept-path mutation when off (default off)", env_name="AUTOPILOT_RLVR_VERIFIERS", env_on="1", env_off="0"),
    # AP-ME-1: per-operator context budgets for ShortTermMemory.
    FeatureSpec("autopilot_per_operator_context_budgets", False, False, "PER_OPERATOR_CONTEXT_BUDGETS", "AP-ME-1: per-operator character/token context budgets, deterministic priority eviction, and budget telemetry on ShortTermMemory (env AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS); off = byte-identical legacy STM summary (default off)", env_name="AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS", env_on="1", env_off="0"),
    FeatureSpec("autopilot_explicit_parent_id", False, False, "EXPLICIT_PARENT_ID", "AP-63(a): stamp explicit parent_id from select_lineage_parent (or action.parent_id) onto JournalEntry and use it for parent_trial/config_diff instead of the legacy same-species heuristic; default off = legacy heuristic parent_trial", env_name="AUTOPILOT_EXPLICIT_PARENT_ID", env_on="1", env_off="0"),
    FeatureSpec("autopilot_proxy_check_enforce", False, False, "PROXY_CHECK_ENFORCE", "AP-65: promote SafetyGate._proxy_check from warning-only to a binding violation (proxy_only_improvement) when overall quality improves on 1 suite (>=0.30) while >=2 suites decline (total <=-0.50); default off = warning-only", env_name="AUTOPILOT_PROXY_CHECK_ENFORCE", env_on="1", env_off="0"),
    FeatureSpec("autopilot_planner_numeric_tell", False, False, "PLANNER_NUMERIC_TELL", "AP-67: feed completed explicit planner-authored numeric trials (including 1-param trials on multi-param surfaces filled fail-closed from live preimage) into NumericSwarm's NSGA-II study; default off", env_name="AUTOPILOT_PLANNER_NUMERIC_TELL", env_on="1", env_off="0"),
    FeatureSpec("tool_surface_cap", False, False, "TOOL_SURFACE_CAP","UFH14-TOOLS-1: list_tools() shows only the per-role allowlist (orchestration/tool_surface_allowlist.yaml); the rest stay callable and list_tools(deferred=True) shows them"),
    FeatureSpec("tool_selector_shadow", False, False, "TOOL_SELECTOR_SHADOW", "C2 shadow rerank beside the applied picker pick (logs the one-shot decision-model choice, never applied); needs tool_selector; costs one worker call per selection", ("tool_selector",), env_parse=_env_in("oneshot"), env_on="oneshot", env_off="off"),
    FeatureSpec("repl_explicit_final", True, True, "REPL_EXPLICIT_FINAL", "codemode fix 1: a one-line REPL tool/exploration call is never auto-wrapped as FINAL(...) (ORCHESTRATOR_REPL_EXPLICIT_FINAL unset/tools); off = legacy wrap of every single-line expression", env_parse=_env_not_in("0", "false", "off", "no"), env_on="tools", env_off="0"),
    FeatureSpec("repl_explicit_final_strict", False, False, "REPL_EXPLICIT_FINAL_STRICT", "codemode fix 1 strict: only an obvious answer VALUE is auto-wrapped as FINAL (ORCHESTRATOR_REPL_EXPLICIT_FINAL=strict); implies repl_explicit_final", env_parse=_env_in("1", "true", "on", "yes", "strict"), env_name="ORCHESTRATOR_REPL_EXPLICIT_FINAL"),
    FeatureSpec("repl_turn_memory", False, False, "REPL_TURN_MEMORY", "codemode fix 2: last N REPL turns of code + output/error in the root prompt (ORCHESTRATOR_REPL_TURN_MEMORY=N; runtime ON = N 4)", env_parse=_env_positive_int, env_on="4", env_off="0"),
    FeatureSpec("codemode_prompt_v2", False, False, "CODEMODE_PROMPT", "codemode fix 3: v2 code-mode root prompt for task_root-scoped tool requests (ORCHESTRATOR_CODEMODE_PROMPT=v2)", env_parse=_env_in("v2"), env_on="v2", env_off=""),
    FeatureSpec("codemode_prompt_compact", False, False, "CODEMODE_PROMPT_COMPACT", "CM-COMPACT: compact code-mode root prompt variant (intake-2789); prod default ON only for role=frontdoor when ORCHESTRATOR_CODEMODE_PROMPT_COMPACT is unset (explicit 1/0 env or runtime override wins for all roles)", env_on="1", env_off="0"),
    FeatureSpec("codemode_stubs", False, False, "CODEMODE_STUBS", "codemode fix 4: typed Python stubs for picked tools, bound as direct REPL functions returning Python objects", env_on="1", env_off="0"),
    FeatureSpec("repl_tool_search", False, False, "REPL_TOOL_SEARCH", "CM-2: search_tools / describe_tool in the REPL", env_on="1", env_off="0"),
    FeatureSpec("structured_read_only", False, False, "STRUCTURED_READ_ONLY", "CM-3: ToolOutput envelope for read-only tools only (write tools keep today's shape); companion of codemode_stubs", env_on="1", env_off="0"),
    FeatureSpec("repl_classify", False, False, "REPL_CLASSIFY", "CM-4: classify / route_classify / risk_bands / q_scores in the REPL (per-session item budget ORCHESTRATOR_REPL_CLASSIFY_BUDGET)", env_on="1", env_off="0"),
    FeatureSpec("repl_handles", False, False, "REPL_HANDLES", "CM-5: store / load / handles (branch-replayed handle store) in the REPL; turns replay recording on by default while on", env_on="1", env_off="0"),
    FeatureSpec("untrusted_tool_text", True, True, "UNTRUSTED_TOOL_TEXT", "SECURITY: label, defang and cap UNTRUSTED tool text before it re-enters model context (ORCHESTRATOR_UNTRUSTED_TOOL_TEXT=0 is the kill switch); autopilot pinned, observe only", env_on="1", env_off="0"),
    FeatureSpec("usage_root_capture", False, False, "USAGE_ROOT_CAPTURE", "AEI-TOKEN-ROOT-CAPTURE: append one root-token row (request_id, prompt_tokens, output_tokens_reported, path cpu/gpu/stream) per completed /chat request to usage_roots.jsonl beside the usage ledger, for token_span_ratio.py --root (default off; off = no file)", env_on="1", env_off="0"),
    FeatureSpec("serving_calls_json_schema_capture", False, False, "SERVING_CALLS_JSON_SCHEMA_CAPTURE", "SPEC-GRAM-JSON-1 enabler: for serving_calls rows whose call carries a json_schema constraint, add a json_schema_capture block (schema sha256 into a content-addressed json_schema_store/, output text, request class, prompt sha256 + pointer to a json_schema_bodies/<record_id>.json body); rides serving_calls retention/rotation and kill switch (default off; off = rows byte-identical, no files)", env_on="1", env_off="0"),
    FeatureSpec("chat_finish_reason", False, False, "CHAT_FINISH_REASON", "AEI-CHAT-FINISH-REASON: /chat response carries finish_reason and truncated from the backend completion_reason (default off; fields omitted when off)", env_on="1", env_off="0"),
    FeatureSpec("autopilot_alert_push", False, False, "AUTOPILOT_ALERT_PUSH", "Push alert to alerts.target_session (env ORCHESTRATOR_ALERTS_TARGET_SESSION, empty = no-op) when AutoPilot health degrades, a smoke fails or consecutive_failures crosses its threshold; deduped and rate-limited (default off)", env_on="1", env_off="0"),
    FeatureSpec("tool_process_cpu_pin", False, False, "TOOL_PROCESS_CPU_PIN", "Pin tool/REPL child processes (child_lane, code_search, external_access, file_mutation, fence_kernel) with os.sched_setaffinity to tools.cpu_set (env ORCHESTRATOR_TOOLS_CPU_SET, default 84-87); startup warns if the set overlaps a serving role cpu_shape (default off)", env_on="1", env_off="0"),
    FeatureSpec("step_feedback_in_prompt", False, False, "STEP_FEEDBACK_IN_PROMPT", "Observed tool-feedback facts block (from step_event_logging's StepEventLog) is appended to the next REPL prompt. Separate from step_event_logging so recording flags never change prompt bytes (replay byte-identity); requires step_event_logging as well (default off; off = prompt byte-identical)", env_on="1", env_off="0"),
    FeatureSpec("progress_aware_retry_cap", False, False, "PROGRESS_AWARE_RETRY_CAP", "progress_aware_retry_cap: an autopilot retry attempt that ended incomplete (infra/timeout/partial) AND scored rows no earlier attempt in the series scored is not charged (completed failures always charged) against the multitier per-tier attempt cap or the safety-gate consecutive-failure auto-rollback/blacklist strikes; AP-55 seed re-run cap is unchanged (no per-attempt progress signal). Default off; off is byte-identical", env_on="1", env_off="0"),
    FeatureSpec("empty_output_vacuity_guard", False, False, "EMPTY_OUTPUT_VACUITY_GUARD", "Vacuity guard: an empty/whitespace model output with no tool calls fails at any elapsed time (empty_generation); the batch-edit verifier fails when nothing was verifiable/executed; FINAL('') is refused with a model-facing message and not labelled max-turns; batch-edit patch paths drop trailing #L<n>/:<n> suffixes (default off)", env_on="1", env_off="0"),
    FeatureSpec("server_log_crash_class", False, False, "SERVER_LOG_CRASH_CLASS", "HF-CRASH-CLASS: a connection drop / connect_error / empty reply is classed candidate_crash (counts against the candidate, not excluded as infra) when the role's llama-server log holds GGML_ASSERT / SIGSEGV / signal 11 / Segmentation fault / Aborted near the failure (default off; off = unchanged)", env_on="1", env_off="0"),
    FeatureSpec("truncation_narrowing_hint", False, False, "TRUNCATION_NARROWING_HINT", "AEI-TRUNC-NOTICE: the llm_call output-cap markers say how to get the rest (narrower request) instead of a bare '[... truncated at N chars]' (default off)", env_on="1", env_off="0"),
    FeatureSpec("test_result_skip_aware", False, False, "TEST_RESULT_SKIP_AWARE", "HF-SKIPS: pytest runs parse passed/failed/skipped/xfailed + skip reasons from the FULL output; an all-skipped or zero-passed rc==0 run is inconclusive (cause 'skipped'), not passed (default off)", env_on="1", env_off="0"),
    FeatureSpec("deploy_ancestry_guard", False, False, "DEPLOY_ANCESTRY_GUARD", "HF-DEPLOY-ANCESTRY: `reload` refuses a code ref that is not a descendant of the last-deployed ref (git merge-base --is-ancestor; --allow-rollback overrides), and revert_code_mutation refuses when the file no longer matches the mutation's post-apply hash (default off)", env_on="1", env_off="0"),
    FeatureSpec("timeout_contention_class", False, False, "TIMEOUT_CONTENTION_CLASS", "HF-TIMEOUT-CLASS: label every eval timeout provenance row contention/model_slow/unknown from host covariates and report timeout rate per class; label only, no exclusion change (default off)", env_on="1", env_off="0"),
    FeatureSpec("thinking_budget_headroom", False, True, "THINKING_BUDGET_HEADROOM", "AEI-THINK-HEADROOM: a chat-lane request's thinking_budget_tokens is clamped to max_tokens minus an answer floor (ORCHESTRATOR_THINKING_ANSWER_FLOOR_TOKENS, default 256) so a turn cannot spend its whole cap thinking; a reply with empty content, non-empty reasoning_content and finish_reason=length is stamped failure_reason=thinking_exhausted (distinct from empty_generation). Off = byte-identical request bodies and results"),
    FeatureSpec("tool_denial_names_allowed", False, False, "TOOL_DENIAL_NAMES_ALLOWED", "HF-DENIALS: every tool denial string (blocked shell commands, run_shell safety block, path-not-allowed, REPL sandbox hint) names the allowed set or says there is none (default off; off = legacy text)", env_on="1", env_off="0"),
    FeatureSpec("delegation_scope_fence", False, False, "DELEGATION_SCOPE_FENCE", "Delegation briefing: role instructions only on turn 0 (continuation reminder after) plus optional anti-ceremony scope-fence block (default off)"),
    FeatureSpec("delegation_untrusted_data_field", False, False, "DELEGATION_UNTRUSTED_DATA_FIELD", "AEI-LAUNDER-FIX-1: previous-turn REPL output/error and specialist reports travel in a delimited data block labelled as data, not interpolated into the child-role instruction (default off)", env_on="1", env_off="0"),
    FeatureSpec("http_post_guard", True, True, "HTTP_POST_GUARD", "SECURITY (AEI-HTTPPOST-GUARD): http_post refuses private, loopback, link-local and metadata destinations via the SEC-EXEC-3 web_guard check (ORCHESTRATOR_HTTP_POST_GUARD=0 is the kill switch); autopilot pinned, observe only", env_on="1", env_off="0"),
    FeatureSpec("repl_write_dedupe", True, True, "REPL_WRITE_DEDUPE", "REPL: an identical write call that already succeeded in this request is skipped, not re-run (ORCHESTRATOR_REPL_WRITE_DEDUPE=0 is the kill switch)", env_on="1", env_off="0"),
    FeatureSpec("pdf_route_lighton", False, False, "PDF_ROUTE_LIGHTON", "PDF ingest: needs_ocr documents go to the LightOnOCR-2-1B aux server, the rest to LiteParse (PIP-04 held-out rule); the stack launcher sets ORCHESTRATOR_PDF_ROUTE_LIGHTON=1", env_on="1", env_off="0"),
    FeatureSpec("l3_textrow", False, False, "L3_TEXTROW", "L3 empty-table fallback: text-row table extraction on pages with no parser table (method=textrow); the stack launcher sets ORCHESTRATOR_L3_TEXTROW=1", env_parse=_env_in("1"), env_on="1", env_off="0"),
    # M-27d.1: stamp the request-source label (interactive/autopilot/benchmark/...) on episodic rows so recall
    # composition can be separated by source. Write side only: default off, no retrieval change. Read through
    # src.flag_env.episodic_source_label_on(), so POST /config toggles it live.
    FeatureSpec("episodic_source_label", False, False, "EPISODIC_SOURCE_LABEL", "M-27d.1: stamp request_source (interactive/autopilot/benchmark/repl_experiment) on episodic task-start journal entries and MemRL rows (extra, not embedded); write side only, retrieval unchanged", env_on="1", env_off="0"),
    # M-27d.1: gate context.source allowlist/exclusion retrieval filter for the future flagged A/B.
    # Default OFF in test and prod; off = zero filtering, full recall pool unchanged.
    FeatureSpec("episodic_source_filter", False, False, "EPISODIC_SOURCE_FILTER", "M-27d.1: gate context.source allowlist/exclusion filter on episodic retrieval for flagged A/B (default off; off = zero filtering)", env_on="1", env_off="0"),
    # EPD-3: drop priority: segment and use single-convention canonical_embedding_text on live writers/queries.
    # Default OFF until EG2 re-embed window completes; off = byte-identical legacy BGE embedding text.
    FeatureSpec("epd3_canonical_embedding_text", False, False, "EPD3_CANONICAL_EMBEDDING_TEXT", "EPD-3: drop priority: segment via canonical_embedding_text on live episodic writers/queries; keep OFF until EG2 store re-embed completes (default off)", env_on="1", env_off="0"),
    # M-12k (2026-11-19): the memory-off arm of the frontdoor answer-quality A/B. ON (default) = today's
    # behaviour: the learned HybridRouter (episodic KNN over MemRL memories) picks the initial role, the
    # execution mode, the try-cheap-first Q-value gate and the plan-review Q-value gate. OFF = those four
    # episodic LOOKUPS are skipped (routing falls to the rules classifier / REPL-default mode / no Q gate);
    # episodic WRITES (task-start logging, Q-scoring) are untouched. The same switch exists per request as
    # ChatRequest.episodic_lookups (False = off for that request only; absent/None = follow this flag), so
    # two arms can interleave on one server. Read LIVE per request, so POST /config toggles it with no restart.
    FeatureSpec("episodic_routing_lookups", True, True, "EPISODIC_ROUTING_LOOKUPS", "M-12k: episodic (MemRL/HybridRouter) lookups feed initial-role routing, mode selection and the Q-value gates; off = those lookups are skipped (rules routing), writes unchanged; per-request override ChatRequest.episodic_lookups=false"),
    # ORCH-BARTER-SLOT-VAL-1 (2026-11-30): <50 us whole-slot joint (ready, victim) recovery-unit
    # valuation heuristic in PrefixRouter inspired by Barter/FlashStates. Preserves <1 s short-wait
    # TTL hold and strictly forbids arbitrary GDN suffix truncation. Default OFF in test and prod;
    # off = identical legacy LRU PrefixRouter behaviour.
    FeatureSpec("barter_slot_valuation", False, False, "BARTER_SLOT_VALUATION", "ORCH-BARTER-SLOT-VAL-1: <50 us whole-slot joint (ready, victim) recovery-unit valuation heuristic in PrefixRouter; preserves <1 s short-wait TTL hold and forbids GDN suffix truncation (default off)"),
    # UTM-SAG-CITATOR-AND-EXPANSION-1 (2026-11-30): SAG-Wiki zero-LLM SHA-256 + byte-range + word-LCS
    # (CHANGED_THRESHOLD=0.6) anchor relocator in ms.expand and SAG2 1-hop rare-term interleaved FTS5
    # expansion in ms.search without duplicating step_events.py storage. Default OFF in test and prod;
    # off = zero latency overhead and byte-identical output.
    FeatureSpec("sag_citation_and_fts_expand", False, False, "SAG_CITATION_AND_FTS_EXPAND", "UTM-SAG-CITATOR-AND-EXPANSION-1: SAG-Wiki zero-LLM SHA-256 + byte-range + word-LCS (CHANGED_THRESHOLD=0.6) anchor relocator and SAG2 1-hop rare-term interleaved FTS5 expansion in ms.search/ms.expand (default off)"),
    # MEMRL-VENN-BILINEAR-HEAD-1 (2026-11-30): Venn rank-16 BilinearHead (49,153 params for 2304-d
    # 3-field EmbeddingGemma-2 state x 768-d option), store-offline AWR training, <0.5 ms CPU scoring,
    # and grouped-CV debiased-ECE calibration gate over episodic rows. Strictly advisory-only:
    # unconditionally refuses security/guardrail/containment callers. Default OFF in test and prod;
    # off = incumbent KNN/rules routing unchanged.
    FeatureSpec("venn_bilinear_head", False, False, "VENN_BILINEAR_HEAD", "MEMRL-VENN-BILINEAR-HEAD-1: advisory-only Venn rank-16 BilinearHead (49,153 params, store-offline AWR, <0.5 ms CPU, grouped-CV debiased-ECE calibration gate) over EmbeddingGemma-2 episodic rows; unconditionally refuses security/guardrail callers (default off)"),
    # HARNESS-SHEPHERD-PERM-AND-CRO-1 (2026-11-30): Shepherd deterministic filesystem confinement
    # (symlink/inode/hardlink/NFC-casefold disjoint-root validation & PermissionPlan, strictly outside
    # neural routing, no BranchFS kernel >= 6.9 FOPEN_PASSTHROUGH required), network egress taint
    # enforcement + commit-time carrier verification gate, and non-destructive retained-proposal patch
    # staging with three-way merge apply & explicit conflict refusal in src/edit_transaction.py.
    # Default OFF in test and prod; off = byte-identical legacy edit_transaction behavior.
    FeatureSpec("shepherd_edit_confinement", False, False, "SHEPHERD_EDIT_CONFINEMENT", "HARNESS-SHEPHERD-PERM-AND-CRO-1: Shepherd deterministic filesystem confinement (symlink/inode/NFC-casefold disjoint-root validation, PermissionPlan outside neural routing), network egress taint + commit-time verification gate, and retained-proposal three-way merge staging in edit_transaction.py (default off)"),
    # HARNESS-SHEPHERD-PERM-AND-CRO-1 (2026-11-30): CRO fix-set/guard-set counterfactual suffix replay
    # and Tree-GRPO two-level fork-point credit assignment in src/trace/replay/driver.py without
    # duplicating step_events.py storage. Default OFF in test and prod; off = byte-identical legacy
    # ReplayDriver behavior.
    FeatureSpec("cro_suffix_replay", False, False, "CRO_SUFFIX_REPLAY", "HARNESS-SHEPHERD-PERM-AND-CRO-1: CRO fix-set/guard-set counterfactual suffix replay and Tree-GRPO two-level fork-point credit assignment in src/trace/replay/driver.py without duplicating step_events storage (default off)"),
    # ORCH-SPECIAL-TOKEN-DEFANG-1 (2026-11-30): dynamic llama-server /props + /tokenize single-token
    # control-sequence defanger for untrusted tool outputs (src/security/special_token_defang.py).
    # Default OFF in test and prod; off = zero-overhead no-op.
    FeatureSpec("special_token_defang", False, False, "SPECIAL_TOKEN_DEFANG", "ORCH-SPECIAL-TOKEN-DEFANG-1: dynamically probe llama-server /props + /tokenize for single-token control sequences and neutralize them in untrusted tool outputs (default off)"),
    # RTG-W27-PREFIX-LEN-ROUTER (2026-12-01): LiteLLM-style pre-call prompt-length fit check and
    # ordered fallback across heterogeneous slots (:8070 16k vs :8080/:8180 64k vs
    # ingest_long_context) plus SMG/SGLang-Router deterministic prefix-hash cache-affinity scoring.
    # Default OFF in test and prod; off = byte-identical legacy dispatch.
    FeatureSpec("prefix_len_router", False, False, "PREFIX_LEN_ROUTER", "RTG-W27-PREFIX-LEN-ROUTER: pre-call prompt-length fit checks + ordered fallback across heterogeneous instances/roles and SMG-style prefix-hash cache-affinity tie-breaking (default off)"),
    # RTG-ASK-TELEMETRY (2026-12-01): Log per-episode ask-point telemetry into the progress log:
    # generation_monitor avg/current entropy at the ask point, model-initiated escalate()
    # hand-offs (src/repl_environment/routing.py:303-319), and consult events as their own
    # EventTypes. Default OFF in test and prod; off = zero-overhead no-op.
    FeatureSpec("rtg_ask_telemetry", False, False, "RTG_ASK_TELEMETRY", "RTG-ASK-TELEMETRY: log per-episode generation_monitor avg/current entropy at the ask point, model-initiated escalate() hand-offs, and consult events as their own progress-log event types (default off)"),
    # TOC-SUPERSEDE-REPL-LOG (2026-12-01): record per-turn REPL tool calls and tool-output text
    # (plus sha256 + char/byte lengths) in the existing trajectory artifact sink so
    # scripts/analysis/toc_supersede_replay.py can replay the orchestrator REPL class.
    # Default OFF in test and prod; off = zero overhead and byte-identical trajectory schema.
    FeatureSpec("toc_supersede_repl_log", False, False, "TOC_SUPERSEDE_REPL_LOG", "TOC-SUPERSEDE-REPL-LOG: record per-turn REPL tool calls and tool-output text (with sha256 + char/byte lengths) in the existing trajectory artifact sink in toc_supersede_replay.py-compatible form (default off)"),
    # HARNESS-KERNEL-FLOOR-EBPF-1 (2026-12-01): advance broker-v6 (Landlock writable-root/read-deny
    # + extended seccomp + exact-endpoint SCM_RIGHTS broker + cgroup v2 child-process/setsid taint
    # and atomic reaping) beneath userspace src/tool_policy.py for live REPL and worker tool
    # execution. Default OFF in test and prod; off = byte-identical legacy execution path.
    FeatureSpec("broker_v6_kernel_floor", False, False, "BROKER_V6_KERNEL_FLOOR", "HARNESS-KERNEL-FLOOR-EBPF-1: broker-v6 kernel floor (Landlock writable-root/read-deny + extended seccomp + exact-endpoint SCM_RIGHTS broker + cgroup v2 child-process/setsid taint & reaping) beneath userspace src/tool_policy.py (default off)"),
    # RI-25a (2026-12-01): persist replayable per-delegate() JSONL records (role,
    # pre/post-truncation input around the 4,000-char hand-off cap, answer, outcome,
    # and caller follow-up/re-ask linkage) for scripts/analysis/ri25_delegation_replay.py.
    # Default OFF in test and prod; off = zero-overhead no-op, byte-identical delegate().
    FeatureSpec("ri25_delegation_record_capture", False, False, "RI25_DELEGATION_RECORD_CAPTURE", "RI-25a: persist replayable per-delegate() JSONL records (role, 4,000-char hand-off cap metrics, input/answer, and caller follow-up linkage) for RI-25 fold replay (default off)"),
    # EV-21 / EV-12 (2026-12-01): wire execution-free static patch_pre_gate into
    # coder_escalation dispatch (both pydantic_graph CoderEscalationNode and LangGraph
    # coder_escalation_node). Default OFF in test and prod until one live served-stack
    # coder_escalation dispatch logs a pre-gate skip on a provably-broken patch; off =
    # 100% byte-identical legacy dispatch with zero pre-gate calls.
    FeatureSpec("patch_pre_gate_dispatch", False, False, "PATCH_PRE_GATE_DISPATCH", "EV-21 (EV-12): run execution-free static patch_pre_gate before coder_escalation inference; skip escalation LLM call with structured rejection and log record on provably-broken patches (default off)"),
    # UFH14-B1e (2026-12-01): non-terminal PROVISIONAL(answer) REPL primitive ("JSON-first
    # and last-complete") storing state.provisional_answers; at max turns, selects the last
    # provisional validating against output_schema. Default OFF in test and prod.
    FeatureSpec("provisional_answer", False, False, "PROVISIONAL_ANSWER", "UFH14-B1e: expose non-terminal PROVISIONAL(answer) REPL primitive and rescue last schema-valid provisional answer at max turns (default off)"),
    # HARNESS-ATIF-SAFE-CRC-1 (2026-12-01): channel-typed tamper/escape-smuggling
    # detector, SafeAgents dual raw/decoded self-protection + assistant-excluded host
    # grounding, and TRACE Conformal Risk Control calibration for tool_picker.py.
    # All default OFF in test and prod per 2026-11-29 reset directive.
    FeatureSpec("atif_tamper_scan", False, False, "ATIF_TAMPER_SCAN", "HARNESS-ATIF-SAFE-CRC-1: channel-typed ATIF tamper, verifier-path, and escape-smuggling scanner (default off)"),
    FeatureSpec("safeagents_selfprotect", False, False, "SAFEAGENTS_SELFPROTECT", "HARNESS-ATIF-SAFE-CRC-1: SafeAgents dual raw/decoded self-protection and assistant-turn-excluded host grounding (default off)"),
    FeatureSpec("tool_picker_crc_calibration", False, False, "TOOL_PICKER_CRC_CALIBRATION", "HARNESS-ATIF-SAFE-CRC-1: offline TRACE Conformal Risk Control (alpha=0.10) k calibration for tool_picker.py preserving prompt_stable_prefix (default off)"),
    # KPF-TOKENCAKE-OFFLOAD-1 (2026-12-01): RebaseKV §7.1 EXACT_AGENTS format-fixer bypass
    # + Prop 3 zero-cost greedy logit-margin telemetry in src/scheduling/prefix_history.py.
    # Default OFF in test and prod; off = 100% legacy PrefixHistory behavior preserved.
    FeatureSpec("kpf_exact_agents_bypass", False, False, "KPF_EXACT_AGENTS_BYPASS", "KPF-TOKENCAKE-OFFLOAD-1: bypass prefix-history reuse for format-fixer/decision EXACT_AGENTS roles (RebaseKV §7.1) and record Prop 3 greedy logit-margin telemetry (default off)", env_on="1", env_off="0"),
    # MEM-DSWAP-BIAS-AUDIT-1 (2026-12-01): MemT eval_v2.py dswap/dzero (warn_mode_bias)
    # memory-specificity audit hook in MemRL replay diagnostics. Default OFF in test and prod.
    FeatureSpec("memrl_dswap_bias_audit", False, False, "MEMRL_DSWAP_BIAS_AUDIT", "MEM-DSWAP-BIAS-AUDIT-1: emit MemT eval_v2.py dswap/dzero (warn_mode_bias) specificity diagnostics in MemRL replay suites (default off)", env_on="1", env_off="0"),
    # D-g (2026-12-01): durable per-action external side-effect journal + crash-recovery gate.
    # Default OFF in test and prod; off = unchanged legacy execution/resume behavior.
    FeatureSpec("side_effect_journal", False, False, "SIDE_EFFECT_JOURNAL", "D-g: durable WAL journal + crash-recovery reconciliation gate for external/mutating side effects (default off)"),
    # D-h (2026-12-01): bounded-preview grammar in REPLEnvironment.get_state()
    # (`name = type(len=N, first k: [...], last k: [...])` with true shape/length).
    FeatureSpec("repl_bounded_preview", False, False, "REPL_BOUNDED_PREVIEW", "D-h: render REPL namespace variables in get_state() using bounded-preview grammar with true shape/length and head/tail slices (default off)", env_on="1", env_off="0"),
    # D-i (2026-12-01): explicit per-channel caps across KERNEL_EGRESS_CHANNELS and
    # opt-in cell final-expression auto-rendering.
    FeatureSpec("repl_explicit_egress_bounds", False, False, "REPL_EXPLICIT_EGRESS_BOUNDS", "D-i: enforce explicit per-channel byte/char caps and deterministic truncation markers across all KERNEL_EGRESS_CHANNELS in REPL execution and state summaries (default off)", env_on="1", env_off="0"),
    FeatureSpec("opt_in_final_expr_render", False, False, "OPT_IN_FINAL_EXPR_RENDER", "D-i: opt-in auto-rendering of a REPL cell's final expression value (bounded via KERNEL_EGRESS_CHANNELS['final_expr_repr']); suppressed when off (default off)", env_on="1", env_off="0"),
    # DAR-4 (2026-12-01): descriptor-conditioned bilinear predictor Q(prompt, model) =
    # sigmoid(v_model^T W v_prompt + b) over compiled model descriptors and normalized prompt
    # features/embeddings for cold-start model routing. Default OFF in test and prod.
    FeatureSpec("dar4_bilinear_predictor", False, False, "DAR4_BILINEAR_PREDICTOR", "DAR-4: descriptor-conditioned bilinear predictor Q(prompt, model) over compiled model descriptors and normalized prompt features/embeddings (default off)"),
    # HS-OD-4 (2026-12-01): make request.max_tokens an explicit cumulative model-generation
    # token budget in default text REPL mode (per-call ceiling 1024, independent 5-turn safety
    # ceiling, fail-closed on unknown usage, explicit token_budget metadata). Default OFF in
    # test and prod; off = 100% unchanged legacy turn-count mapping & 1024-token REPL calls.
    FeatureSpec("explicit_repl_max_tokens_contract", False, False, "EXPLICIT_REPL_MAX_TOKENS_CONTRACT", "HS-OD-4: enforce request.max_tokens as cumulative model-generation budget in default text REPL mode with explicit contract metadata (default off)", env_on="1", env_off="0"),
    # DATAFILTER-8B-PREP (2026-12-01): DataFilter-8B short-instruction extractor +
    # Llama-3.1 special-token round-trip guard running in shadow mode in front of the
    # orchestrator tool-output path (src/security/datafilter_sanitizer.py).
    # Default OFF in test and prod; off = zero-overhead no-op.
    FeatureSpec("datafilter_tool_sanitizer", False, False, "DATAFILTER_TOOL_SANITIZER", "DATAFILTER-8B-PREP: DataFilter-8B short-instruction extractor + Llama-3.1 special-token round-trip guard running in shadow mode in front of the orchestrator tool-output path (default off)"),
    # HS-OD-9 (2026-12-01): derive backpressure Retry-After delay and pre-dispatch queue hold
    # dynamically from live admission-ledger / DAR-LAT-1 queue state with bounded smoothing,
    # hysteresis, zero-delay pass-through below threshold, and safe fallback to constants.
    # Default OFF in test and prod; off = 100% unchanged legacy constant backpressure.
    FeatureSpec("dynamic_queue_backpressure", False, False, "DYNAMIC_QUEUE_BACKPRESSURE", "HS-OD-9: derive backpressure delay dynamically from live admission-ledger / DAR-LAT-1 queue state with bounded smoothing and constant fallback (default off)", env_on="1", env_off="0"),
    # HS-TD-1 (2026-12-01): pre-dispatch typed risk/intent classification over explicit closed
    # enum sets (risk tier, intent category, confidence, rationale) with fail-closed fallback
    # and structured shadow/telemetry emission. Default OFF in test and prod; off = zero-overhead no-op.
    FeatureSpec("predispatch_risk_classifier", False, False, "PREDISPATCH_RISK_CLASSIFIER", "HS-TD-1: pre-dispatch typed risk/intent classification over closed sets with fail-closed fallback and telemetry emission (default off)", env_on="1", env_off="0"),
    # HS-TD-2 (2026-12-01): observe-only per-turn noul self-check asking whether
    # the turn satisfied the task before handing back; logs confidence and never
    # gates or mutates response. Default OFF in test and prod; off = 100% byte-identical.
    FeatureSpec("per_turn_self_check_noul", False, False, "PER_TURN_SELF_CHECK_NOUL", "HS-TD-2: observe-only per-turn noul self-check before handing back; logs confidence and never gates or mutates response (default off)", env_on="1", env_off="0"),
    # CODEMODE-GUARDS (intake-2789) & CODEMODE-EFFECT (intake-2790): both default OFF.
    FeatureSpec("repl_pure_stdlib_arm", False, False, "REPL_PURE_STDLIB_ARM", "HARNESS-REPL-PURE-STDLIB-ARM-1: hide redundant file/shell wrapper tools from the model-visible surface; sandboxed REPL, CM-5 handles, FINAL, discovery and permission/Landlock boundary unchanged (default off)", env_on="1", env_off="0"),
    FeatureSpec("codemode_guards", False, False, "CODEMODE_GUARDS", "CODEMODE-GUARDS (intake-2789): per-cell per-tool call cap returning structured non-retryable call_limit error and middle (head+tail) truncation of oversized cell output with original char/token count marker (default off)", env_on="1", env_off="0"),
    FeatureSpec("codemode_effect_wal", False, False, "CODEMODE_EFFECT_WAL", "CODEMODE-EFFECT (intake-2790): durable append-only fsynced WAL written before external tool dispatch and resolved to explicit unknown outcome on resume (default off)", env_on="1", env_off="0"),
    # D-c1 (2026-12-01): paired resume-preamble sizing (prose vs code_log) &
    # post-resume re-derivation attribution telemetry (default off; zero writes when off).
    FeatureSpec("dc1_resume_preamble_telemetry", False, False, "DC1_RESUME_PREAMBLE_TELEMETRY", "D-c1: emit paired prose-vs-code-log resume preamble sizing and post-resume re-derivation attribution telemetry to JSONL (default off)"),
    # P4-1 (routing-program.md:215): consult integration-quality metrics emitted into harness_schema (default OFF).
    FeatureSpec("consult_integration_metrics", False, False, "CONSULT_INTEGRATION_METRICS", "P4-1: emit consult integration-quality metrics (advice_adopted_correctly, issue_catch_rate, false_block_rate, downstream_answer_quality_delta, contention_impact_tax) via harness_schema; zero writes when off (default off)", env_on="1", env_off="0"),
    # UTM-V4-WIRE-1: bounded-budget source-ID-citing answer-time evidence distiller on KB-RAG memory-read (UTM-M9 +0.20 promoted: prod default ON, test default OFF).
    FeatureSpec("answer_evidence_distiller", False, True, "ANSWER_EVIDENCE_DISTILLER", "UTM-V4: distill retrieved evidence to a 1024/2048-token source-ID-citing budget at memory-read time; zero behavior change when off (default off)", env_on="1", env_off="0"),
    # P4-2 (routing-program.md:227, RTG-09): separate consult_reward MemRL head; strictly isolated from delegation reward until calibrated (default OFF).
    FeatureSpec("consult_reward_head", False, False, "CONSULT_REWARD_HEAD", "P4-2 (RTG-09): wire consult integration-quality metrics into MemRL as a separate consult_reward head; strictly isolated from delegation reward until calibrated; no-op when off (default off)", env_on="1", env_off="0"),
    # EV-16 / S3-EV-02 (eval-tower-program.md:208): fail-closed validity gate for AUTOPILOT_RUBRIC_JUDGE_ROLES (default OFF).
    FeatureSpec("autopilot_rubric_judge_validity_gate", False, False, "RUBRIC_JUDGE_VALIDITY_GATE", "EV-16 (S3-EV-02): fail-closed gate requiring a passing fine-grained/swapped-pairwise controlled-perturbation validity receipt before AUTOPILOT_RUBRIC_JUDGE_ROLES scores quality-axis items (default off)", env_name="AUTOPILOT_RUBRIC_JUDGE_VALIDITY_GATE", env_on="1", env_off="0"),
    FeatureSpec("judge_commit_first", False, False, "JUDGE_COMMIT_FIRST", "EV-29: solve independently before judging a candidate under the clean rubric (default off)"),
    # CT-12.3(a) & CT-21 (2026-12-01): orchestrator control-token neutraliser (off/warn/neutralise;
    # defaults to warn when enabled via ORCHESTRATOR_CONTROL_TOKEN_MODE) and architect-only
    # boundary-only "data, not instructions" sentence. Both default OFF in test and prod.
    FeatureSpec("control_token_neutraliser", False, False, "CONTROL_TOKEN_NEUTRALISER", "CT-12.3(a): orchestrator-side control-token neutraliser at untrusted content boundaries with off/warn/neutralise modes (defaults to warn when enabled; default off)"),
    FeatureSpec("architect_boundary_sentence", False, False, "ARCHITECT_BOUNDARY_SENTENCE", "CT-21: inject architect-only boundary-only 'data, not instructions' sentence for architect roles (default off)"),
    # EV-10b (eval-tower-program.md:37): cross-family surrogate-verifier scoring producer wiring (default OFF).
    FeatureSpec("autopilot_surrogate_verifier", False, False, "AUTOPILOT_SURROGATE_VERIFIER", "EV-10b: cross-family surrogate-verifier scoring producer wiring for leak-constrained tasks; enforces check_cross_family(), preserves ground-truth oracles as authoritative arbiter, returns only opaque correctness bit to author path, and emits eval_details.details.surrogate_feedback (default off)", env_name="AUTOPILOT_SURROGATE_VERIFIER", env_parse=_env_in("1", "true", "yes", "on"), env_on="1", env_off="0"),
    # TD-33 (routing-program.md:84-86): physical (server_url, slot_id) KV cache-affinity bonus,
    # cold re-prefill penalty estimate, and anti-flapping session-stickiness hysteresis.
    # Default OFF in test and prod; reward weights default to 0.0 per instrument_eras.yaml.
    FeatureSpec("cache_affinity_session_stickiness", False, False, "CACHE_AFFINITY_SESSION_STICKINESS", "TD-33: physical (server_url, slot_id) KV cache-affinity bonus, cold re-prefill penalty estimate, and anti-flapping session-stickiness hysteresis (default off; reward weights default to 0.0)", env_on="1", env_off="0"),
    FeatureSpec("decoupled_cost_utility", False, False, "DECOUPLED_COST_UTILITY", "RTG-DECOUPLED-UTILITY-1: capability/cost-decoupled expected utility scoring + discrete load-regime profiles (default off)", env_on="1", env_off="0"),
    # HS-4-P4 (harness-program.md:183-185): /v1 model="orchestrator" shares /chat routing parity
    # (HybridRouter/rules, long-context guard, failure veto, mode parity, and x_max_escalation tier cap).
    # Default OFF in test and prod; off = 100% byte-identical legacy frontdoor behavior.
    FeatureSpec("v1_chat_routing_parity", False, False, "V1_CHAT_ROUTING_PARITY", "HS-4-P4: route /v1/chat/completions with model='orchestrator' through /chat's routing pipeline and enforce x_max_escalation tier caps (default off)", env_on="1", env_off="0"),
    # TOC-CMP-9 (2026-12-01): expected-value depth escalation gate behind default-off flag.
    FeatureSpec("ev_depth_escalation_gate", False, False, "EV_DEPTH_ESCALATION_GATE", "TOC-CMP-9: expected-value depth escalation gate requiring P(fail)*rescue_value - (1-P(fail))*harm_if_correct > cost_multiplier with depth-2 measured-threshold guard and fail-closed bindings (default off)"),
    # TD-34 (routing-program.md:87-88): first-class (model, effort) reasoning-level routing
    # action space over physical models from model_descriptors.yaml x certified effort levels
    # from reasoning_effort_certifications.yaml (explicit fail-closed defaults).
    # Default OFF in test and prod; off = zero live routing mutation.
    FeatureSpec("reasoning_level_routing_action", False, False, "REASONING_LEVEL_ROUTING_ACTION", "TD-34: first-class (model, effort) reasoning-level routing action space over physical models x certified effort levels with chat_template_kwargs enable_thinking enforcement (default off)"),
    # WORKER-TASK-BRIEF (harness-program.md:211-213): typed WorkerTaskBrief contract,
    # prefix-stable post-prefix renderer, and bounded shell=False acceptance check runner.
    # Default OFF in test and prod; off = byte-identical worker dispatch prompts.
    FeatureSpec("worker_task_brief", False, False, "WORKER_TASK_BRIEF", "WORKER-TASK-BRIEF: carry typed WorkerTaskBrief (where, <=5-line approach, bare acceptance, non_goals, tier) after stable prefix in worker dispatch with bounded shell=False acceptance runner (default off)"),
    # TB-6-ROUTER (context-and-token-economy.md:251): GPU concurrency admission &
    # np x reasoning_budget lookup surface (VRAM + bandwidth-collapse guard, MoE np=2
    # refusal). Default OFF in test and prod; off = unconditional ADMIT pass-through.
    FeatureSpec("gpu_np_budget_admission", False, False, "GPU_NP_BUDGET_ADMISSION", "TB-6-ROUTER: GPU concurrency admission & np x reasoning_budget lookup surface enforcing VRAM cap, bandwidth-collapse ceiling, np_ceiling(budget), and MoE np=2 exclusion (default off)", env_on="1", env_off="0"),
    # T1.1 / T1.2 (autopilot-program.md:731-733): scaffold-then-nothink composite executor.
    # Default OFF in test and prod; runtime-toggleable via POST /config & runtime_flags.json.
    # HARNESS-EXPLICIT-GIVEUP-TOOL-1: explicit give_up / structured-abstention REPL tool routing into escalation.
    FeatureSpec("explicit_giveup_tool", False, False, "EXPLICIT_GIVEUP_TOOL", "HARNESS-EXPLICIT-GIVEUP-TOOL-1: expose explicit give_up structured-abstention tool that hands a typed artifact to architect_critic via escalation (default off)", env_on="1", env_off="0"),
    FeatureSpec("scaffold_then_nothink_composite", False, False, "SCAFFOLD_THEN_NOTHINK_COMPOSITE", "T1.1/T1.2: scaffold-then-nothink composite executor (scaffold reasoner -> control-token neutralisation -> nothink beneficiary with single combined monotonic wall-clock timing; default off)", env_on="1", env_off="0"),
    # Debug/Development
    FeatureSpec("routing_propensity_log", False, False, "ROUTING_PROPENSITY_LOG", "RTG-PROPENSITY-IPS-OPE-1: boundary-band exploration propensity JSONL logging for IPS/DR off-policy routing evaluation (default off)", env_on="1", env_off="0"),
    FeatureSpec("architect_typed_delegate_compute", False, False, "ARCHITECT_TYPED_DELEGATE_COMPUTE", "Architect single typed delegate_compute tool -> worker_fast/frontdoor/coder_escalation; suppresses local CPU REPL instruction (default off)", env_on="1", env_off="0"),
    FeatureSpec("mock_mode", True, False, "MOCK_MODE", "Mock mode for safety"),
)

# Indexed for fast lookup
_REGISTRY_BY_NAME: dict[str, FeatureSpec] = {s.name: s for s in _FEATURE_REGISTRY}


def runtime_flags_path() -> Path:
    """Shared runtime flag override file used by all API workers."""
    override = os.environ.get(RUNTIME_FLAGS_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[1] / "orchestration" / "runtime_flags.json"


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
    return None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_runtime_expiry(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, OverflowError):
        return None
    try:
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _validate_runtime_flag_ttl(ttl_s: Any) -> float:
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)):
        raise ValueError("ttl_s must be a finite number of seconds")
    try:
        ttl = float(ttl_s)
    except OverflowError as exc:
        raise ValueError("ttl_s must be a finite number of seconds") from exc
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("ttl_s must be a finite positive number of seconds")
    return ttl


def _runtime_records(
    path: Path | None = None,
    *,
    as_of: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    path = path or runtime_flags_path()
    as_of = as_of or _utc_now()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    raw = data.get("flags", {}) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return {}
    records: dict[str, dict[str, Any]] = {}
    for name, record in raw.items():
        if name not in _REGISTRY_BY_NAME:
            continue
        if isinstance(record, dict):
            value = _coerce_bool(record.get("value"))
            if value is None:
                continue
            normalized = {
                "value": value,
                "set_by": str(record.get("set_by") or "unknown"),
                "ts": str(record.get("ts") or ""),
            }
            if "expires_at" in record:
                expiry = _parse_runtime_expiry(record.get("expires_at"))
                if expiry is None:
                    logger.warning("Ignoring runtime flag %s with invalid or timezone-naive expiry", name)
                    continue
                if expiry <= as_of:
                    logger.warning("Ignoring expired runtime flag override %s; using environment/registry baseline", name)
                    continue
                normalized["expires_at"] = expiry.isoformat(timespec="seconds")
            records[name] = normalized
        else:
            value = _coerce_bool(record)
            if value is not None:
                records[name] = {"value": value, "set_by": "legacy", "ts": ""}
    return records


def runtime_flag_overrides(
    path: Path | None = None,
    *,
    as_of: datetime | None = None,
) -> dict[str, bool]:
    """Return valid runtime overrides from the shared flag file."""
    return {
        name: bool(record["value"])
        for name, record in _runtime_records(path, as_of=as_of).items()
    }


def write_runtime_flag_overrides(
    overrides: dict[str, bool],
    *,
    set_by: str = "unknown",
    ttl_s: int | float | None = None,
    expires_at: datetime | str | None = None,
    path: Path | None = None,
) -> Path:
    """Atomically write runtime overrides; expiry metadata applies only to enables."""
    if ttl_s is not None and expires_at is not None:
        raise ValueError("specify ttl_s or expires_at, not both")
    path = path or runtime_flags_path()
    records = _runtime_records(path)
    now = _utc_now()
    ts = now.isoformat(timespec="seconds")
    expiry = None
    if ttl_s is not None:
        ttl = _validate_runtime_flag_ttl(ttl_s)
        try:
            expiry = now + timedelta(seconds=ttl)
        except OverflowError as exc:
            raise ValueError("ttl_s exceeds the supported datetime range") from exc
    elif expires_at is not None:
        expiry = _parse_runtime_expiry(expires_at.isoformat() if isinstance(expires_at, datetime) else expires_at)
        if expiry is None or expiry <= now:
            raise ValueError("expires_at must be a future timezone-aware ISO-8601 timestamp")
    for name, value in overrides.items():
        if name not in _REGISTRY_BY_NAME:
            continue
        record = {
            "value": bool(value),
            "set_by": set_by,
            "ts": ts,
        }
        record_expiry = expiry
        if value and record_expiry is None and name == "repl_embedding_pool":
            try:
                record_expiry = now + timedelta(seconds=EXPERIMENT_FLAG_TTL_S)
            except OverflowError as exc:
                raise ValueError("default runtime flag expiry exceeds the supported datetime range") from exc
        if value and record_expiry is not None:
            record["expires_at"] = record_expiry.isoformat(timespec="seconds")
        records[name] = record
    payload = {
        "version": 1,
        "updated_at": ts,
        "flags": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


@dataclass
class Features:
    """Feature flags for optional orchestration modules.

    All features default to False for test isolation. Production code should
    use get_features() which reads from environment variables.

    Attributes:
        memrl: Memory-based Reinforcement Learning (Phase 4)
            - TaskEmbedder: BGE-large embeddings for task similarity (1024-dim)
            - QScorer: Q-value scoring for escalation decisions
            - HybridRouter: Learned + rule-based routing
            - EpisodicStore: SQLite storage for task memories
            Dependencies: numpy, sqlite3, sentence-transformers (optional)

        tools: Tool Registry for REPL
            - TOOL() function in REPL environment
            - Role-based permission checking
            - Built-in tools (lint, test, search)
            Dependencies: None (tools are pure Python)

        scripts: Script Registry for prepared scripts
            - SCRIPT() function in REPL
            - Semantic search for script matching
            Dependencies: tools feature (scripts can invoke tools)

        streaming: SSE streaming for chat responses
            - /chat/stream endpoint
            - Server-sent events for incremental output
            Dependencies: None

        openai_compat: OpenAI-compatible API endpoints
            - /v1/chat/completions
            - /v1/models
            Dependencies: None

        repl: REPL execution environment
            - Sandboxed Python execution
            - Context-as-variable pattern
            - peek(), grep(), FINAL() built-ins
            Dependencies: None

        caching: Response caching with prefix routing
            - CachingBackend for LLM responses
            - Prefix-based routing to workers
            Dependencies: None

        restricted_python: Use RestrictedPython for REPL sandboxing
            - More battle-tested security model
            - compile_restricted for safer compilation
            - Built-in guards against attribute access exploits
            Dependencies: RestrictedPython>=7.0
    """

    # Phase 4: MemRL (Memory-based Reinforcement Learning)
    memrl: bool = False

    # Tool and Script Registries
    tools: bool = True  # Enable TOOL() in REPL
    scripts: bool = False  # Scripts require script_registry.yaml to exist

    # API Features
    streaming: bool = False
    openai_compat: bool = False
    voice_turn: bool = False  # First-party voice-turn route; opt-in pending integrated acceptance.

    tts_it_normalize: bool = True  # CS-8.L4: Italian-only TTS number/unit/acronym normalizer, live path.
    tts_it_respell: bool = True  # CS-8.L4: Italian-only stress/proper-noun respelling, live path.
    factual_search_fallback: bool = False  # Niche-factual abstention/low-confidence -> web_search + synth (prod default on).

    # Core Features (usually enabled)
    repl: bool = True
    caching: bool = True

    # Phase 2: Structured Delimiters for tool output isolation
    structured_delimiters: bool = True  # Wrap tool outputs with <<<TOOL_OUTPUT>>> delimiters

    # Phase 2: ReAct-style tool loop (direct mode with tool access)
    react_mode: bool = False  # Enable ReAct tool loop for direct-mode prompts

    # Phase 2: Output formalizer (format constraint enforcement)
    output_formalizer: bool = False  # Post-process answers to satisfy format constraints

    # Parallel read-only tool dispatch (ThreadPoolExecutor for independent REPL tools)
    parallel_tools: bool = True  # Dispatch independent read-only tools in parallel

    # Deferred tool result wrapping (keep mixin tool outputs out of prompt-by-default)
    deferred_tool_results: bool = False

    # Escalation prompt compression (LLMLingua-2 BERT for large prompts)
    escalation_compression: bool = False  # Compress prompts on architect escalation

    # Pre-routing optimization
    script_interception: bool = False  # Resolve trivial queries locally without LLM call

    # Security Features
    credential_redaction: bool = True  # Scan tool/REPL output for leaked credentials
    cascading_tool_policy: bool = True  # Layered tool permission chain (Global→Role→Task)
    agent_file_injection: bool = False  # F2: append registry-selected agent file to role prompts
    restricted_python: bool = False  # Use RestrictedPython for REPL (requires library)

    # Phase 3: Specialist routing (MemRL-driven intelligent orchestration)
    specialist_routing: bool = False  # Enable specialist routing (coder, architect) via Q-values

    # Phase 3+: GraphRouter (GNN-based parallel routing signal for cold-start optimization)
    graph_router: bool = False  # Enable bipartite GAT routing predictor

    # Ingest-triviality guard: keep trivially-easy short prompts off the 80B
    # accuracy/long-context specialist (opt-in; requires specialist_routing)
    ingest_triviality_guard: bool = False  # Demote easy short prompts off ingest_long_context

    # Phase 3: Architect plan review (pre-execution plan vetting)
    plan_review: bool = False  # Enable architect review of frontdoor plans before execution

    # Phase 5: Architect delegation (investigate via specialist tools)
    architect_delegation: bool = False  # Architect delegates tool work to faster specialists

    # Phase 7: Parallel step execution (wave-based dependency ordering)
    parallel_execution: bool = False  # Enable wave-based step execution in ProactiveDelegator

    # EV-23: reviewer-plane semantics on the serving path
    review_semantics_serving: bool = False  # Reducer/authority/escalation sink on live reviews

    # Phase 8: Persona registry (dynamic prompt specialization)
    personas: bool = False  # Enable persona-based system prompt overlays

    # Phase 9: Staged reward shaping (PARL-inspired explore→exploit annealing)
    stable_head_system_message: bool = False  # UFH14-B4b: split marker after the root LM stable head (default off)
    staged_rewards: bool = False  # Anneal exploration bonus in Q-value updates

    # MemRL Distillation: offline-trained routing classifier (ColBERT-Zero inspired)
    routing_classifier: bool = False  # Fast MLP routing before FAISS retrieval

    # SkillBank: Experience distillation into structured skills (SkillRL §3.1)
    skillbank_failure_contrastive: bool = False  # Failure-contrastive delta-skills + stale decay (default OFF)
    skillbank: bool = False  # Enable SkillBank skill retrieval + prompt injection
    jepa_swm_retrieval: bool = False

    # Phase 4: Input formalizer (extract formal specs before specialist execution)
    input_formalizer: bool = False  # Preprocess complex prompts via MathSmith-8B

    # Unified streaming: route streaming endpoint through pipeline stages
    unified_streaming: bool = False  # Use stream_adapter.py instead of inline generator

    # Phase 10: Semantic classifiers (externalized keyword matching + MemRL routing)
    semantic_classifiers: bool = True  # Use config-driven classifiers from classifier_config.yaml

    # Generation Monitoring (Phase 6)
    generation_monitor: bool = True  # Enable early failure detection (post-hoc quality check)

    # OpenClaw/Lobster concept integration
    side_effect_tracking: bool = False  # Declare tool side effects for safety reasoning
    structured_tool_output: bool = False  # ToolOutput envelope (human + machine modes)
    observed_dependency_logging: bool = False  # HIL-15: per-call read/write resource edges (default off)
    step_event_logging: bool = False  # HIL-13a: per-step tool events for the L2 scan (default off)
    replay_recording: bool = False  # HIL-16: content-addressed per-turn recording for replay (default off)
    exec_containment: bool = True  # SEC-EXEC-3/5: Landlock+seccomp for model-exec children (default ON; ORCHESTRATOR_EXEC_CONTAINMENT=0 is the kill switch)
    web_fetch_guard: bool = False  # SEC-EXEC-3: private-range/link-local/metadata deny for web_fetch + fetch_docs (default off)
    tool_output_envelope: bool = False  # SEC-TOOL-OUTPUT-ENVELOPE: untrusted-data envelope (default off)
    tool_output_attest_canary: bool = False  # SEC-TOOL-OUTPUT-ENVELOPE: attestation canary (default off)
    tool_preexec_gate: bool = False  # SEC-TOOL-OUTPUT-ENVELOPE: pre-exec destructive/outbound gate (default off)
    freehand_turn_resource_meter: bool = False  # UFH-FREEHAND-METER-AND-TIMEOUT-1: per-turn resource meter (default off)
    freehand_clamped_shell_timeout: bool = False  # UFH-FREEHAND-METER-AND-TIMEOUT-1: clamped model shell timeout (default off)
    exec_write_flags: bool = False  # SEC-EXEC-7: write_outside_root flag in tool-call audit records (default off)
    model_fallback: bool = False  # Try same-tier alternatives on circuit-open
    content_cache: bool = False  # SHA-256 keyed response cache for LLM calls
    session_compaction: bool = False  # Summarize old context on long conversations
    session_log: bool = False  # Append-only processing journal across REPL turns
    session_log_verbatim: bool = False
    context_arm_ab: bool = False
    context_fold_digest: bool = False  # CTE-CFAB-A8: digest catalog + unfold arms of the context-arm A/B (default off)
    session_scratchpad: bool = False  # Model-extracted semantic insights from session log
    depth_model_overrides: bool = False  # Map nested llm_call depth to cheaper roles
    resume_tokens: bool = False  # Base64url continuation tokens for crash recovery
    approval_gates: bool = False  # Human approval at escalation boundaries
    binding_routing: bool = False  # Priority-ordered routing overrides

    # LangGraph pre-migration: full state snapshots + generalized interrupts
    state_history_snapshots: bool = False  # Full TaskState snapshots each turn
    generalized_interrupts: bool = False  # Pluggable interrupt conditions before REPL

    # LangGraph migration Phase 1: hybrid bridge (run_task dispatches to LG backend)
    langgraph_bridge: bool = False  # Route orchestration through LangGraph instead of pydantic_graph

    # LangGraph migration Phase 3: per-node migration flags
    langgraph_ingest: bool = False             # Migrate IngestNode to LangGraph backend
    langgraph_architect: bool = False          # Migrate ArchitectNode to LangGraph backend
    langgraph_worker: bool = False             # Migrate WorkerNode to LangGraph backend
    langgraph_frontdoor: bool = False          # Migrate FrontdoorNode to LangGraph backend
    langgraph_coder: bool = False              # Migrate CoderNode to LangGraph backend
    langgraph_coder_escalation: bool = False   # Migrate CoderEscalationNode to LangGraph backend

    # Budget controls (Fast-RLM)
    worker_call_budget: bool = False  # Cap total REPL executions per task
    task_token_budget: bool = False   # Cap cumulative tokens across all turns
    final_schema_validation: bool = False  # Validate FINAL() value against caller JSON Schema

    # Pipeline monitoring: model-graded subjective evals

    # P-BENCH-3 A7: opt-in eval-batch serving-class switch.
    eval_batch_serving: bool = False

    # HSD: Hierarchical Self-Speculation
    self_speculation: bool = False  # Self-speculation with layer-exit draft
    hierarchical_speculation: bool = False  # Hierarchical intermediate verification

    # Two-level condensation (Context-Folding Phase 1)
    two_level_condensation: bool = False  # Granular + deep consolidation instead of per-2-turn re-summarization

    # Context-Folding Phase 1+: segment hash dedup cache
    segment_cache_dedup: bool = False  # Hash-based dedup to skip LLM consolidation on repeated blocks

    # Context-Folding Phase 2c: heuristic helpfulness scoring
    helpfulness_scoring: bool = False  # Score segments by recency/overlap/outcome for compaction priority

    # Context-Folding Phase 3a: process reward telemetry
    process_reward_telemetry: bool = False  # Log token_budget_ratio, on_scope, tool_success per turn

    # Context-Folding Phase 3b: role-aware compaction profiles
    role_aware_compaction: bool = False  # Per-role compaction aggressiveness (architect conservative, worker aggressive)
    compaction_shadow: bool = False  # RTG-08 option C: non-mutating shadow of role-aware compaction (needs two_level_condensation)

    # Context window management (C2/C3/C1)
    accurate_token_counting: bool = False  # Use llama-server /tokenize for exact token counts
    tool_result_clearing: bool = False  # Clear stale <<<TOOL_OUTPUT>>> blocks from last_output

    # Reasoning length alarm (short-m@k Action 9): retry with conciseness nudge
    reasoning_length_alarm: bool = False  # Cancel + retry when <think> exceeds 1.5× band budget
    reasoning_runaway_retry: bool = False  # MF-RR-1: retry native length cutoff with no action; default off

    # Tool output compression (Phase 2 native): compress verbose output before prompt injection
    corvus_file_registry: bool = False
    interwhen_verify_monitor: bool = False
    pandora_voi_routing: bool = False
    repl_symbolic_guard: bool = True
    direct_concise_lookup: bool = True
    decision_model_routing_v2: bool = False
    tool_output_compression: bool = False  # Compress pytest/git/build output to preserve actionable info only

    # CMV-style output spill (Action 11): write truncated output/error to temp file with peek() pointer
    output_spill_to_file: bool = False  # Spill long REPL output/error to file + retrieval pointer
    spill_extractive_summary: bool = False  # REPL-EMB-3.1: extractive (no-worker) spill summary (default off)
    trajectory_artifact: bool = False  # TOC-SP-6: per-task trajectory-artifact JSONL writer (needs ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR)

    # Conversation Management (B-series cherry-picks from Hermes/OpenGauss)
    injection_scanning: bool = False  # B7: Prompt injection scanning on loaded context
    skill_injection_scan: bool = False  # CT-19b: warn-only scan at skill store / PromptForge failure_context
    context_compression: bool = False  # B2: Protected-zone context compression
    session_keyed_fold_cache: bool = False  # ORCH-FOLD-CACHE-1: session-keyed prefix-preserving fold cache (default off)
    user_modeling: bool = False  # B1: Cross-session user preference modeling
    session_token_budget: bool = False  # B5: Per-session token budget with compact/stop signals
    worker_fast_routing: bool = False  # Wave CL: mechanical summarization -> worker_fast :8102 when healthy
    worker_fast_tier0_verify: bool = True
    worker_fast_repl_batch: bool = False  # Wave CM
    worker_fast_escalation_brief: bool = False  # Wave CM
    worker_fast_format_rescue: bool = False  # Wave CM
    worker_fast_tool_compress: bool = False  # Wave CM
    worker_fast_deterministic_tools: bool = False  # extensible deterministic tool registry on worker_fast
    direct_deterministic_tools: bool = False  # deterministic tool loop for frontdoor/specialists in direct_stage
    architect_deterministic_tools: bool = False  # opt-in JSON tool loop in architect_general (:8074); A/B NO-GO
    worker_fast_symbolic_tools: bool = False  # deterministic SymPy/Python-math tool loop on worker_fast
    det_verifier_cascade: bool = False  # RTG-DET-VERIFIER-FIRST-CASCADE-1 sub-10ms deterministic verifier cascade; default off

    # Claude Code Local Integration (CC Local)
    claude_code_mcp_chat: bool = False  # MCP tools for delegating chat to running orchestrator
    v1_client_session_guard: bool = False  # HS-4: 422 on OpenCode/client-mode /v1 requests without x_session_id
    dispatch_scheduler: bool = False  # HS-19d P2: readiness-DAG dispatcher; default off
    dispatch_gate_shadow: bool = False  # HS-19d P3a: record the dispatch gate decision only; default off
    dispatch_plan: bool = False  # HS-19d P3b: stage 2 dispatch live on /chat; default off
    dispatch_scout: bool = False  # HS-19d P3c: gate scout decision -> stage 6.8; default off
    hs19_interface_contract: bool = False
    hs19_eval_pins: bool = False
    v1_subagent_link: bool = False  # HS-19a stage 1: record /v1 subagent parent links (tap + session log); default off
    v1_escalation: bool = False  # TE-1: opt-in /v1 frontdoor escalation via /chat's post-answer hooks (explicit x_escalation); default off
    thinking_roles_chat_lane: bool = False  # RI-23: thinking-on roles on /v1/chat/completions (kwargs + reasoning_content); default off
    repl_think_fence_continue: bool = False  # UFH14-LB11.1: continue a turn cut inside an unclosed <think> by the fence stop; default off
    repl_child_lane: bool = False  # D-RI-CONTAIN-T2: contained child lane for REPL cells (opt-in; runtime-toggleable); default off
    repl_tool_arg_validation: bool = False  # D-RI-CONTAIN (e)/(a): per-tool argument validation + structured exception schema; default off
    monty_repl: bool = True  # D-RI-MONTY-SLICE / SEC-MODEL-4LAYER-L3L4-MONTY-1: confined pydantic-monty REPL lane; default ON (operator-approved 2026-12-26), fails closed
    spec_off_bitwise_roles: bool = False  # Q38-T10: bitwise-required roles send per-request speculative.n_max=0; prod default ON (registry), Q38-T10.1 control arm passed 2026-10-20

    # Web research reranking (ColBERT snippet pre-fetch filtering)
    web_research_rerank: bool = False  # Rerank DDG snippets via ColBERT before page fetch

    # Routing telemetry: capture first-token logprobs for learned routing P1.5
    logit_probe: bool = False  # Log top-64 first-token logprobs from frontdoor to JSONL

    # NIB2-45 MindDR: feature-flag-gated three-agent research pipeline (Planning → DeepSearch → Report).
    # When on, research-like queries (per classifier.is_research_like) route through the MindDR subgraph
    # instead of the direct flow. Phase 1 is prompt-level only; Phase 2 training is GPU-gated.
    deep_research_mode: bool = False

    # intake-607 harness cluster (default-off; shadow/observe only)
    ure_uncertainty_shadow_log: bool = False  # URE-1 (J10): shadow-log routing uncertainty; no behavior change
    ure_uncertainty_escalation: bool = False  # URE-1: calibrated uncertainty-quantified escalation shadow telemetry (default off)
    uncertainty_escalation_signal: bool = False  # URE-1: calibrated uncertainty-quantified escalation signal gate (default off)
    batch_edit_mode: bool = False  # BEP-1 (J8): coder emits one structured patch set after reasoning
    interleaved_edit_rider: bool = False  # BEP-2 baseline: per-turn interleaved-edit rider (experiment-only)
    dcp_pre_assembly: bool = False  # DCP-4 (J7): advisory delegation context pre-assembly (seed bundle)
    dcp_for_consult: bool = False  # P2 consult may reuse DCP seed context; requires dcp_pre_assembly
    dcp_colbert_prior_decisions: bool = False  # TOC-CMP-13: ColBERT KB prior-decisions source in DCP; requires dcp_pre_assembly
    review_before_commit_consult: bool = False  # P2 edit-transaction consult seam; default-off
    review_before_commit_targeted_gate: bool = False  # J17 targeted high-risk edit-shape consult gate

    # intake-614/615 DAR-6 (default-off; scaffolding only — no production routing until DAR-6.5 A/B clears)
    # P21.A test-time compute: DeepConf offline confidence-filtered self-consistency (intake-603).
    # When on, the caller filters low-confidence reasoning traces (bottom-10% group confidence
    # from per-token top-k logprobs) and takes a confidence-weighted majority vote. Default OFF;
    # build + scoring logic in src/test_time/deepconf.py. Wiring onto N parallel llama-server
    # completions (payload n_probs=K) is P21.A3, gated on the A2 live-server sanity check.
    deepconf: bool = False

    # RD-5 Reviewer decision plane (shadow/enforce split).
    # review_decision_shadow: emit + trace review decisions (verifier precedence,
    #   reject-admissibility, warn-only downgrade) but NEVER act. Deliberately has
    #   NO memrl dependency — this is the decoupled shadow-emission path so shadow
    #   data flows without flipping plan_review (which requires memrl).
    # review_decision_enforce: act on review decisions. Default OFF and BLOCKED on
    #   the H-LB LB-6 latency/sampling budget gate — do not enable until it passes.
    review_decision_shadow: bool = False
    review_decision_enforce: bool = False

    # GPU shadow lane (gpu-serving-tie-in-program P0-7): default OFF everywhere.
    # Gates the np_ceiling policy loader + preflight scaffolding only; no
    # production routing or launch path reads this flag (D3 shadow-only).
    gpu_shadow_lane: bool = False

    # Typed decision plane (TD-1, intake-1473): default OFF everywhere. TD-1
    # ships the core (types/confidence/schema/runner) only; no route reads
    # this flag yet — TD-5 wires the plane in under it.
    typed_decisions: bool = False

    # TD-5: observability-only shadow of the incumbent routing decision.
    # Default OFF; also requires ORCHESTRATOR_TYPED_DECISIONS_SHADOW_LOG to be
    # set — with no configured sink the shadow no-ops even when on.
    typed_decisions_shadow: bool = False

    # TD-4: closed-set typed selection of tool-call arguments at the REPL tool
    # dispatch chokepoint. Default OFF in both test and prod; fail-open — any
    # decline keeps the model-provided arguments.
    typed_decisions_tool_args: bool = False

    # TD-29.M2: validate-first before any typed repair call (shadow). Default OFF.
    typed_decisions_validate_first: bool = False

    # TD-19 Option C: unified CPU Q8_0 #40a latent-loop typed-decision sidecar pair
    # (elephant-1 for domain/coherence/tool_selection/routing/prepared_action/tool_args/
    # codemode_tools/credibility_judge; KnowLine-4B-Gen5.5 causal --header for
    # priority/triage/ood/fast_gate). Default OFF in both test and prod.
    decision_model_prefix_cache: bool = False
    decision_model_pre_routing: bool = False
    typed_decisions_cpu_sidecar: bool = False

    # UFH-12 REPL-EMB-1.1/1.4: pooled embedding client (src/embedding_pool/).
    # Default OFF in both test and prod; get_pooled_embedder()/get_sync_embedder()
    # return None while off, so no live path changes until a consumer migrates.
    repl_embedding_pool: bool = False

    # UFH14-B4d: per-query CoT nudges at the prompt tail (default off).
    per_query_material_at_tail: bool = False

    # RTE-Prefix (repl-turn-efficiency): render fixed prompt sections (task,
    # instruction) BEFORE per-turn-mutating ones (state, context,
    # reference_code) in RootLMPrompt.to_string(), so successive REPL turns
    # share a longer llama-server KV-cache prefix. Default OFF — prompt
    # behavioral change, pending A/B validation.
    prefix_stable_order: bool = False
    ufh14_c1_stack_policy: bool = False  # UFH14-C1 stack policy guard; default off
    dispatch_prefix_grouping: bool = False  # Role-local fan-out placement, opt-in.
    # RTE-PFX-3: root-LM Turn N counter at the prompt tail (default off).
    repl_turn_counter_tail: bool = False
    # CT-21: architect-only untrusted-boundary sentence (default off; trial).
    architect_untrusted_boundary_sentence: bool = False

    # UFH14-B1 F1: derived silent-prefill allowance on long-prompt call timeouts.
    derived_prefill_timeout: bool = False
    # UFH14-B1: LLM-written session-compaction index (off = deterministic).
    session_compaction_llm_index: bool = False
    # HAR-COMPACT-LEDGER-1: failed-action ledger + pinned-pointer restore across compaction (off = unchanged).
    compaction_failed_action_ledger: bool = False
    # OAB-19: session compaction on REPL turns (off = retired, full context kept).
    repl_compaction: bool = False
    # UFH14-B1 F2: wall-time forced-answer turn in the REPL graph.
    repl_answer_force: bool = False
    # REPL harness-robustness guards (default off): syntax-loop breaker, plan-narration nudge, failure-ratio guard.
    repl_syntax_loop_breaker: bool = False
    repl_plan_narration_nudge: bool = False
    harness_failure_ratio_guard: bool = False
    # Prefix-cache layout flags (default off): stable prompt prefix, append-only REPL history, tool-output bound.
    prompt_stable_prefix: bool = False
    history_append_only: bool = False
    tool_output_bound: bool = False
    stream_degeneration_guard: bool = False
    tool_call_parse_error_retry: bool = False
    tool_call_arg_leak_guard: bool = False


    # Flag surface (2026-11-18): see the registry block above. Defaults mirror the registry.
    tool_selector: bool = False
    tool_selector_shadow: bool = False
    trace_navigation_tools: bool = False  # UTM-B1: ms.search/ms.expand (MCP + REPL), session-scoped (default off)
    trace_navigation_cross_session: bool = False  # UTM-B1: allow scope="all" (default off)
    tool_surface_logging: bool = False  # UFH14-TOOLS-1: per-turn tool-surface counts (default off)
    autopilot_bsv2_accept_gate: bool = False  # BSV-2: paired baseline/candidate accept gate (default off)
    autopilot_bsv2_accept_rigor: bool = False  # AP-BSV2-RIGOR-GATE-CODE: R1-R5 under the BSV-2 gate (default off)
    autopilot_lh_layer_taxonomy: bool = False  # AP-LH-DISTILL: four-layer harness taxonomy in critic prompt + journal (default off)
    autopilot_lh_trace_replay_precheck: bool = False  # AP-LH-DISTILL: zero-model trace-replay pre-check of flag proposals (default off)
    autopilot_lh_whole_trajectory_capture: bool = False  # AP-LH-WHOLE-TRAJECTORY-CAPTURE: joined whole-trajectory trace bank items (default off)
    autopilot_alfworld_suite: bool = False  # AP-ALFWORLD-SUITE: small rotating ALFWorld slice on the T1 eval (default off)
    autopilot_speed_physical_bound: bool = False  # AP-72: per-model physical speed ceiling in SafetyGate (default off)
    autopilot_rlvr_verifiers: bool = False  # AP-27 (W-23): deterministic EvalTower T0/T1/T2 RLVR verifiers (default off)
    autopilot_per_operator_context_budgets: bool = False  # AP-ME-1: per-operator STM budgets & priority eviction (default off)
    autopilot_explicit_parent_id: bool = False  # AP-63(a): explicit stored parent_id precedence over same-species heuristic (default off)
    autopilot_proxy_check_enforce: bool = False  # AP-65: opt-in thresholded binding violation for SafetyGate._proxy_check (default off)
    autopilot_planner_numeric_tell: bool = False  # AP-67: tell completed explicit planner numeric trials to NumericSwarm (default off)
    tool_surface_cap: bool = False  # UFH14-TOOLS-1: per-role list_tools allowlist, deferred rest (default off)
    repl_explicit_final: bool = True
    repl_explicit_final_strict: bool = False
    repl_turn_memory: bool = False
    codemode_prompt_v2: bool = False
    codemode_prompt_compact: bool = False
    codemode_stubs: bool = False
    repl_tool_search: bool = False
    structured_read_only: bool = False
    repl_classify: bool = False
    repl_handles: bool = False
    untrusted_tool_text: bool = True
    usage_root_capture: bool = False  # AEI-TOKEN-ROOT-CAPTURE: root token row per /chat request
    serving_calls_json_schema_capture: bool = False  # SPEC-GRAM-JSON-1: schema/output/prompt-body capture for json_schema calls
    chat_finish_reason: bool = False  # AEI-CHAT-FINISH-REASON: finish_reason/truncated on /chat
    autopilot_alert_push: bool = False  # push alerts on autopilot degraded/smoke-fail/consecutive_failures
    step_feedback_in_prompt: bool = False  # observed tool-feedback facts in the prompt (needs step_event_logging)
    progress_aware_retry_cap: bool = False  # progressing retry attempts are not charged against autopilot caps
    tool_process_cpu_pin: bool = False  # pin tool/REPL child processes to tools.cpu_set
    empty_output_vacuity_guard: bool = False  # empty output / unverified batch-edit / FINAL("") are failures
    server_log_crash_class: bool = False  # HF-CRASH-CLASS: log-confirmed server crash -> candidate_crash, not infra
    truncation_narrowing_hint: bool = False  # AEI-TRUNC-NOTICE: output-cap markers carry a narrowing hint
    test_result_skip_aware: bool = False  # HF-SKIPS: skipped/zero-passed pytest runs are inconclusive, not passed
    deploy_ancestry_guard: bool = False  # HF-DEPLOY-ANCESTRY: reload refuses non-descendant refs; revert refuses a moved file
    timeout_contention_class: bool = False  # HF-TIMEOUT-CLASS: timeout rows labelled contention/model_slow/unknown
    thinking_budget_headroom: bool = False  # AEI-THINK-HEADROOM: thinking budget clamped to max_tokens - answer floor; thinking_exhausted stamp
    tool_denial_names_allowed: bool = False  # HF-DENIALS: denial strings name the allowed set
    delegation_scope_fence: bool = False  # Delegation briefing: turn-0-only role instructions + scope-fence contract (default off)
    delegation_untrusted_data_field: bool = False  # AEI-LAUNDER-FIX-1: untrusted text in a labelled data block, not the instruction
    http_post_guard: bool = True  # AEI-HTTPPOST-GUARD: http_post refuses non-global destinations
    repl_write_dedupe: bool = True
    pdf_route_lighton: bool = False
    l3_textrow: bool = False
    episodic_source_label: bool = False  # M-27d.1: stamp request_source on episodic rows (write side)
    episodic_source_filter: bool = False  # M-27d.1: gate context.source retrieval filter for flagged A/B (default off)
    epd3_canonical_embedding_text: bool = False  # EPD-3: drop priority: segment on live embedding text (keep OFF until EG2 re-embed)
    episodic_routing_lookups: bool = True  # M-12k: False skips episodic lookups in routing (see registry)
    barter_slot_valuation: bool = False  # ORCH-BARTER-SLOT-VAL-1: <50 us whole-slot joint (ready, victim) valuation in PrefixRouter (default off)
    sag_citation_and_fts_expand: bool = False  # UTM-SAG-CITATOR-AND-EXPANSION-1: SAG-Wiki anchor relocator + SAG2 1-hop FTS5 expansion in ms.search/ms.expand (default off)
    venn_bilinear_head: bool = False  # MEMRL-VENN-BILINEAR-HEAD-1: advisory-only Venn rank-16 BilinearHead over EmbeddingGemma-2 episodic rows; refuses security callers (default off)
    shepherd_edit_confinement: bool = False  # HARNESS-SHEPHERD-PERM-AND-CRO-1: Shepherd confinement, egress taint, commit verification & retained-proposal 3-way merge staging (default off)
    cro_suffix_replay: bool = False  # HARNESS-SHEPHERD-PERM-AND-CRO-1: CRO fix/guard counterfactual suffix replay & Tree-GRPO fork-point credit assignment (default off)
    special_token_defang: bool = False  # ORCH-SPECIAL-TOKEN-DEFANG-1: dynamic llama-server /props + /tokenize control-token defanger for untrusted tool outputs (default off)
    kv_pool_preemption: bool = False
    prefix_len_router: bool = False  # RTG-W27-PREFIX-LEN-ROUTER: pre-call fit check + ordered fallback + SMG prefix-hash cache-affinity routing (default off)
    rtg_ask_telemetry: bool = False  # RTG-ASK-TELEMETRY: log ask-point entropy, model-initiated escalate() hand-offs, and consult events into progress log (default off)
    toc_supersede_repl_log: bool = False  # TOC-SUPERSEDE-REPL-LOG: record per-turn REPL tool calls and tool-output text (sha256 + length) in trajectory sink (default off)
    broker_v6_kernel_floor: bool = False  # HARNESS-KERNEL-FLOOR-EBPF-1: broker-v6 Landlock+seccomp+exact-endpoint SCM_RIGHTS+cgroup v2 taint floor beneath tool_policy.py (default off)
    ri25_delegation_record_capture: bool = False  # RI-25a: persist replayable per-delegate() JSONL records for RI-25 fold replay (default off)
    patch_pre_gate_dispatch: bool = False  # EV-21 (EV-12): execution-free patch pre-gate before coder_escalation inference (default off)
    provisional_answer: bool = False  # UFH14-B1e: non-terminal PROVISIONAL(answer) primitive + max-turns last-complete rescue (default off)
    atif_tamper_scan: bool = False  # HARNESS-ATIF-SAFE-CRC-1: channel-typed tamper/escape-smuggling detector (default off)
    safeagents_selfprotect: bool = False  # HARNESS-ATIF-SAFE-CRC-1: dual raw/decoded self-protection + assistant-excluded host grounding (default off)
    tool_picker_crc_calibration: bool = False  # HARNESS-ATIF-SAFE-CRC-1: TRACE CRC k(alpha) calibration for tool_picker (default off)
    kpf_exact_agents_bypass: bool = False  # KPF-TOKENCAKE-OFFLOAD-1: RebaseKV §7.1 EXACT_AGENTS bypass + Prop 3 logit-margin telemetry (default off)
    memrl_dswap_bias_audit: bool = False  # MEM-DSWAP-BIAS-AUDIT-1: MemT dswap/dzero (warn_mode_bias) MemRL specificity audit hook (default off)
    side_effect_journal: bool = False  # D-g: durable WAL journal + crash-recovery reconciliation gate for external/mutating side effects (default off)
    repl_bounded_preview: bool = False  # D-h: bounded-preview grammar with true shape/length in get_state() (default off)
    repl_explicit_egress_bounds: bool = False  # D-i: explicit per-channel bounds across KERNEL_EGRESS_CHANNELS (default off)
    opt_in_final_expr_render: bool = False  # D-i: opt-in auto-rendering of REPL cell final expression (default off)
    dar4_bilinear_predictor: bool = False  # DAR-4: descriptor-conditioned bilinear Q(prompt, model) predictor (default off)
    explicit_repl_max_tokens_contract: bool = False  # HS-OD-4: cumulative request.max_tokens budget + explicit metadata in default text REPL mode (default off)
    datafilter_tool_sanitizer: bool = False  # DATAFILTER-8B-PREP: shadow-mode DataFilter-8B tool-output sanitizer (default off)
    dynamic_queue_backpressure: bool = False  # HS-OD-9: dynamic queue-state backpressure delay from admission-ledger / DAR-LAT-1 (default off)
    predispatch_risk_classifier: bool = False  # HS-TD-1: pre-dispatch typed risk/intent classification over closed sets (default off)
    per_turn_self_check_noul: bool = False  # HS-TD-2: observe-only per-turn noul self-check before handback; never gates (default off)
    repl_pure_stdlib_arm: bool = False  # HARNESS-REPL-PURE-STDLIB-ARM-1: hide redundant file/shell wrappers, keep sandboxed REPL (default off)
    codemode_guards: bool = False  # CODEMODE-GUARDS (intake-2789): per-cell per-tool call cap & middle output truncation (default off)
    codemode_effect_wal: bool = False  # CODEMODE-EFFECT (intake-2790): durable fsynced WAL before external dispatch & unknown on resume (default off)
    dc1_resume_preamble_telemetry: bool = False  # D-c1: paired resume-preamble sizing & post-resume re-derivation telemetry (default off)
    answer_evidence_distiller: bool = False  # UTM-V4-WIRE-1: bounded evidence distiller on memory-read (UTM-M9: prod default ON via production_defaults; hermetic False in tests)
    consult_integration_metrics: bool = False  # P4-1: emit consult integration-quality metrics via harness_schema (default off)
    consult_reward_head: bool = False  # P4-2 (RTG-09): separate consult_reward MemRL head, strictly isolated from delegation reward (default off)
    autopilot_rubric_judge_validity_gate: bool = False  # EV-16: fail-closed validity gate for AUTOPILOT_RUBRIC_JUDGE_ROLES (default off)
    judge_commit_first: bool = False  # EV-29: clean-rubric commit-first judge
    autopilot_surrogate_verifier: bool = False  # EV-10b: cross-family surrogate-verifier scoring producer wiring (default off)
    control_token_neutraliser: bool = False  # CT-12.3(a): orchestrator control-token neutraliser with off/warn/neutralise modes (default off)
    architect_boundary_sentence: bool = False  # CT-21: architect-only boundary-only 'data, not instructions' sentence (default off)
    cache_affinity_session_stickiness: bool = False  # TD-33: physical (server_url, slot_id) cache-affinity + session stickiness (default off)
    decoupled_cost_utility: bool = False  # RTG-DECOUPLED-UTILITY-1: decoupled capability/cost utility (default off)
    v1_chat_routing_parity: bool = False  # HS-4-P4: /v1 model="orchestrator" shares /chat routing parity + x_max_escalation enforcement (default off)
    ev_depth_escalation_gate: bool = False  # TOC-CMP-9: expected-value depth escalation gate (default off)
    reasoning_level_routing_action: bool = False  # TD-34: first-class (model, effort) reasoning-level routing action space (default off)
    worker_task_brief: bool = False  # WORKER-TASK-BRIEF: typed task brief after stable prefix + bounded acceptance runner (default off)
    gpu_np_budget_admission: bool = False  # TB-6-ROUTER: GPU concurrency admission & np x reasoning_budget surface (default off)
    explicit_giveup_tool: bool = False  # HARNESS-EXPLICIT-GIVEUP-TOOL-1: explicit give_up tool (default off)
    routing_propensity_log: bool = False  # RTG-PROPENSITY-IPS-OPE-1: boundary propensity logging (default off)
    architect_typed_delegate_compute: bool = False  # Architect typed delegate_compute tool (default off)
    scaffold_then_nothink_composite: bool = False  # T1.1/T1.2: scaffold-then-nothink composite executor (default off)

    # Debug/Development
    mock_mode: bool = True  # Default to mock mode for safety

    repl_thinking_budget: bool = False  # Request-local caller/router budgets on chat turns; default off

    def validate(self) -> list[str]:
        """Validate feature dependencies.

        Returns:
            List of validation errors (empty if all valid).
        """
        errors = []

        # Scripts require tools
        if self.scripts and not self.tools:
            errors.append("scripts feature requires tools feature")

        # Tool picker shadow rerank only means something beside an applied pick; the picker embeds via the pool
        if self.tool_selector_shadow and not self.tool_selector:
            errors.append("tool_selector_shadow feature requires tool_selector feature")
        if self.tool_selector and not self.repl_embedding_pool:
            errors.append("tool_selector feature requires repl_embedding_pool feature")

        # MemRL-dependent features
        if self.specialist_routing and not self.memrl:
            errors.append("specialist_routing feature requires memrl feature")
        if self.graph_router and not self.specialist_routing:
            errors.append("graph_router feature requires specialist_routing feature")
        if self.plan_review and not self.memrl:
            errors.append("plan_review feature requires memrl feature")
        if self.architect_delegation and not self.memrl:
            errors.append("architect_delegation feature requires memrl feature")
        if self.parallel_execution and not self.architect_delegation:
            errors.append("parallel_execution feature requires architect_delegation feature")
        if self.personas and not self.memrl:
            errors.append("personas feature requires memrl feature")
        if self.staged_rewards and not self.memrl:
            errors.append("staged_rewards feature requires memrl feature")
        if self.skillbank and not self.memrl:
            errors.append("skillbank feature requires memrl feature")

        # Approval gates require resume tokens and side effect tracking
        if self.approval_gates and not self.resume_tokens:
            errors.append("approval_gates feature requires resume_tokens feature")
        if self.approval_gates and not self.side_effect_tracking:
            errors.append("approval_gates feature requires side_effect_tracking feature")

        # Generalized interrupts depend on approval gates and resume tokens
        if self.generalized_interrupts and not self.approval_gates:
            errors.append("generalized_interrupts requires approval_gates")
        if self.generalized_interrupts and not self.resume_tokens:
            errors.append("generalized_interrupts requires resume_tokens")

        # User modeling requires injection scanning for write safety
        if self.user_modeling and not self.injection_scanning:
            errors.append("user_modeling feature requires injection_scanning feature")
        if self.skill_injection_scan and not self.injection_scanning:
            errors.append("skill_injection_scan feature requires injection_scanning feature")
        if self.dcp_for_consult and not self.dcp_pre_assembly:
            errors.append("dcp_for_consult feature requires dcp_pre_assembly feature")
        if self.dcp_colbert_prior_decisions and not self.dcp_pre_assembly:
            errors.append("dcp_colbert_prior_decisions feature requires dcp_pre_assembly feature")

        # Compaction quality flag-set consistency guards (TOC-CMP-14 / CF-3c)
        if self.compaction_shadow and not self.two_level_condensation:
            errors.append(
                "compaction_shadow feature requires two_level_condensation feature "
                "(otherwise _refresh_two_level_summary is never reached)"
            )
        if self.two_level_condensation and self.context_arm_ab:
            errors.append(
                "two_level_condensation feature conflicts with context_arm_ab feature "
                "(confounder in TOC-CMP-4 3-arm runs)"
            )
        if self.two_level_condensation and not self.session_log:
            errors.append(
                "two_level_condensation feature requires session_log feature "
                "(_init_session_log is disabled when session_log=False)"
            )
        if self.compaction_shadow and not self.session_log:
            errors.append(
                "compaction_shadow feature requires session_log feature "
                "(_init_session_log is disabled when session_log=False)"
            )

        # RestrictedPython requires the library
        if self.restricted_python:
            try:
                import RestrictedPython  # noqa: F401
            except ImportError:
                errors.append(
                    "restricted_python feature requires RestrictedPython library: "
                    "pip install RestrictedPython>=7.0"
                )

        return errors

    def summary(self) -> dict[str, bool]:
        """Get summary of all feature flags (derived from registry).

        Returns:
            Dictionary of feature name -> enabled status.
        """
        return {spec.name: getattr(self, spec.name) for spec in _FEATURE_REGISTRY}

    def enabled_features(self) -> list[str]:
        """Get list of enabled feature names.

        Returns:
            List of enabled feature names.
        """
        return [name for name, enabled in self.summary().items() if enabled]


def _feature_flag_bool(name: str, default: bool = False) -> bool:
    """Read a boolean from environment variable.

    Truthy values: 1, true, yes, on (case-insensitive)
    Falsy values: 0, false, no, off (case-insensitive)

    Args:
        name: Environment variable name (without prefix).
        default: Default value if not set.

    Returns:
        Boolean value.
    """
    key = f"{ENV_PREFIX}{name.upper()}"
    return env_bool(key, default)


def _compute_feature_flags(
    *,
    production: bool = False,
    override: dict[str, bool] | None = None,
    runtime_at: datetime | None = None,
) -> tuple[dict[str, bool], dict[str, str]]:
    defaults = {
        spec.name: (spec.default_prod if production else spec.default_test)
        for spec in _FEATURE_REGISTRY
    }
    flags: dict[str, bool] = {}
    sources: dict[str, str] = {}
    for spec in _FEATURE_REGISTRY:
        env_key = spec.env_name or f"{ENV_PREFIX}{spec.env_var}"
        feature_env_key = f"{FEATURE_ENV_PREFIX}{spec.env_var}"
        if env_key in os.environ:
            if spec.env_parse is not None:
                value = spec.env_parse(os.environ[env_key])
            else:
                value = _feature_flag_bool(spec.env_var, defaults[spec.name])
            source = env_key
        elif feature_env_key in os.environ:
            value = env_bool(feature_env_key, defaults[spec.name])
            source = feature_env_key
        else:
            value = defaults[spec.name]
            source = "default_prod" if production else "default_test"
        flags[spec.name] = value
        sources[spec.name] = source

    known_names = set(defaults)
    runtime_path = runtime_flags_path()
    for name, value in runtime_flag_overrides(runtime_path, as_of=runtime_at).items():
        if name not in known_names:
            continue
        flags[name] = value
        sources[name] = f"runtime_file:{runtime_path}"

    if override:
        for name, value in override.items():
            if name not in known_names:
                continue
            flags[name] = bool(value)
            sources[name] = "override"

    return flags, sources


def get_features(
    *,
    production: bool = False,
    override: dict[str, bool] | None = None,
    _runtime_at: datetime | None = None,
) -> Features:
    """Get feature flags from environment variables.

    In production mode (production=True), most features default to enabled.
    In test mode (production=False), most features default to disabled.

    Defaults, env-var names, and flag inventory are driven by ``_FEATURE_REGISTRY``
    — the single source of truth. Adding a new flag only requires a new
    ``FeatureSpec`` entry (plus the matching dataclass field on ``Features``).

    Args:
        production: If True, use production defaults (most features on).
        override: Explicit overrides for specific features.

    Returns:
        Features instance with flags set.

    Example:
        # Read from environment
        features = get_features()

        # Production defaults
        features = get_features(production=True)

        # Test with specific features
        features = get_features(override={"memrl": True, "tools": False})
    """
    flags, _sources = _compute_feature_flags(
        production=production, override=override, runtime_at=_runtime_at
    )
    return Features(**flags)


def feature_sources(*, production: bool = False) -> dict[str, str]:
    """Return the source for each effective feature value."""
    _flags, sources = _compute_feature_flags(production=production)
    return sources


# Singleton for global access (lazy-loaded, thread-safe)
_features: Features | None = None
_features_lock = threading.Lock()
_features_runtime_path: Path | None = None
_features_runtime_mtime: float | None = None
_features_runtime_last_check = 0.0
_features_runtime_next_expiry: float | None = None


def _runtime_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return None


def _runtime_next_expiry(path: Path, *, loaded_at: datetime) -> float | None:
    # Inspect the raw records so an expiry that crosses between feature loading
    # and this calculation still schedules an immediate cache refresh.
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    raw = data.get("flags", {}) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return None
    expiries = [
        _parse_runtime_expiry(record["expires_at"])
        for record in raw.values()
        if isinstance(record, dict) and "expires_at" in record
    ]
    valid = [expiry for expiry in expiries if expiry is not None and expiry > loaded_at]
    if not valid:
        return None
    seconds_left = min((expiry - _utc_now()).total_seconds() for expiry in valid)
    return time.monotonic() + max(0.0, seconds_left)


def features() -> Features:
    """Get the global Features instance (lazy-loaded from environment).

    Thread-safe via double-checked locking (matches PromptCompressor,
    WorkerPoolManager patterns).

    For most code, use this function:
        from src.features import features
        if features().memrl:
            ...

    Returns:
        Global Features instance.
    """
    global _features, _features_runtime_last_check, _features_runtime_mtime, _features_runtime_path
    global _features_runtime_next_expiry
    now = time.monotonic()
    with _features_lock:
        if _features is None:
            path = runtime_flags_path()
            loaded_at = _utc_now()
            _features = get_features(_runtime_at=loaded_at)
            _features_runtime_path = path
            _features_runtime_mtime = _runtime_mtime(path)
            _features_runtime_next_expiry = _runtime_next_expiry(path, loaded_at=loaded_at)
            _features_runtime_last_check = now
            return _features

        if now - _features_runtime_last_check >= RUNTIME_FLAGS_TTL_S:
            path = runtime_flags_path()
            mtime = _runtime_mtime(path)
            expired = _features_runtime_next_expiry is not None and now >= _features_runtime_next_expiry
            if path != _features_runtime_path or mtime != _features_runtime_mtime or expired:
                loaded_at = _utc_now()
                _features = get_features(_runtime_at=loaded_at)
                _features_runtime_path = path
                _features_runtime_mtime = mtime
                _features_runtime_next_expiry = _runtime_next_expiry(path, loaded_at=loaded_at)
            _features_runtime_last_check = now
        return _features


def reset_features() -> None:
    """Reset the global Features instance (useful for tests).

    Call this to re-read feature flags from environment.
    """
    global _features, _features_runtime_last_check, _features_runtime_mtime, _features_runtime_path
    global _features_runtime_next_expiry
    with _features_lock:
        _features = None
        _features_runtime_path = None
        _features_runtime_mtime = None
        _features_runtime_last_check = 0.0
        _features_runtime_next_expiry = None


def set_features(new_features: Features) -> None:
    """Set the global Features instance (useful for tests).

    Args:
        new_features: Features instance to use globally.
    """
    global _features, _features_runtime_last_check, _features_runtime_mtime, _features_runtime_path
    global _features_runtime_next_expiry
    with _features_lock:
        loaded_at = _utc_now()
        _features = new_features
        _features_runtime_path = runtime_flags_path()
        _features_runtime_mtime = _runtime_mtime(_features_runtime_path)
        _features_runtime_next_expiry = _runtime_next_expiry(
            _features_runtime_path, loaded_at=loaded_at
        )
        _features_runtime_last_check = time.monotonic()
