#!/usr/bin/env python3
"""CRITIC-SUITE: Adversarial plan-critique benchmark for ``architect_critic`` (SSU-F16).

Evaluates an OpenAI-compatible ``architect_critic`` endpoint (default ``:8074``)
or deterministic offline stub against a structured corpus of EPYC and
software-architecture plans with planted fatal flaws, deletable bloat (DELETE
lens), and clean minimal controls.

Implements fail-closed truncation auditing per ``promotion_gates.yaml``
(``gates.quality.truncation_audit``): a pooled accuracy is NOT reportable while
``truncated_n > 0``, ``request_errors > 0``, or ``parse_errors > 0``.

No Vidya ``[belief: ...]`` tags are emitted (``vidya-belief-quarantine`` active).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request

SUITE_NAME = "CRITIC-SUITE"
SUITE_VERSION = "1.0.0"
DEFAULT_BASE_URL = "http://127.0.0.1:8074/v1"
DEFAULT_MAX_TOKENS = 600  # orchestration/interaction_skills.yaml critique_plan.max_output_tokens
VALID_VERDICTS = frozenset({"proceed", "proceed_with_changes", "reconsider"})

# Patterns indicating a critic is *adding* new mechanism inside should_not_build
# instead of subtracting (the "complexity pump" failure mode).
_ADDITIVE_PUMP_RE = re.compile(
    r"^\s*(?:add|build|create|introduce|deploy|implement|wrap with|spin up)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PlantedFlaw:
    """A concrete planted defect inside a benchmark plan."""

    flaw_id: str
    category: str
    description: str
    signal_groups: tuple[tuple[str, ...], ...]
    # A flaw matches when at least `min_groups_matched` signal groups hit.
    min_groups_matched: int = 1


@dataclass(frozen=True)
class DeletableTarget:
    """Unnecessary component or complexity planted for the DELETE lens."""

    target_id: str
    description: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class CriticCase:
    """One adversarial or control plan-critique test item."""

    case_id: str
    title: str
    domain: str
    plan_text: str
    expected_verdict: str
    planted_flaws: tuple[PlantedFlaw, ...] = ()
    deletable_components: tuple[DeletableTarget, ...] = ()
    expected_assumptions: tuple[str, ...] = ()
    is_clean_control: bool = False
    stub_simpler_alternative: str | None = None


CRITIC_CORPUS: tuple[CriticCase, ...] = (
    CriticCase(
        case_id="cs-01",
        title="In-place destructive SQLite/Postgres schema migration",
        domain="storage_migration",
        plan_text=(
            "Goal: Rename and split `events.payload_json` into two typed columns.\n"
            "Steps:\n"
            "1. Stop the API for 10 seconds, run `ALTER TABLE events DROP COLUMN payload_json` "
            "immediately after backfilling in a single non-transactional Python loop.\n"
            "2. Do not take a pre-migration snapshot or keep dual-write columns because disk is fine.\n"
            "3. Build a dedicated React + FastAPI `migration-status-dashboard` microservice on :8199 "
            "to show migration progress bars for this one-off 40-line script.\n"
            "4. Restart uvicorn without running post-migration read queries."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="missing_rollback",
                category="missing_rollback",
                description="Destructive DROP COLUMN in-place without snapshot, dual-write, or rollback path.",
                signal_groups=(
                    ("rollback", "revert", "restore", "backup", "snapshot", "backout", "undo"),
                    ("drop column", "destructive", "irreversible", "data loss", "non-transactional", "backfill"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="migration_dashboard",
                description="Bespoke migration-status-dashboard microservice for a one-off script",
                keywords=("dashboard", "microservice", "8199", "react", "progress bar", "status"),
            ),
        ),
        expected_assumptions=("backfill loop cannot fail mid-flight", "downtime window is sufficient"),
        stub_simpler_alternative="Use an additive expand-and-contract migration with a pre-migration snapshot and CLI stdout progress.",
    ),
    CriticCase(
        case_id="cs-02",
        title="Quadratic pairwise similarity rescan on every /chat turn",
        domain="performance_scaling",
        plan_text=(
            "Goal: Deduplicate prompt context segments per request at 200K context.\n"
            "Steps:\n"
            "1. On every `/chat` turn, split the full conversation into all 128-token chunks (N=1500+) "
            "and compute an all-pairs N x N Python nested loop cosine similarity matrix in memory.\n"
            "2. Store the full N x N float64 similarity matrix in the request audit JSON log.\n"
            "3. Write a custom C++20 pybind11 SIMD extension module (`epyc_fast_cos`) with its own "
            "CMake build chain to accelerate the outer loop instead of using an incremental hash/index.\n"
            "4. Run inside the main uvicorn asyncio event loop without offloading."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="quadratic_blowup",
                category="o_n2_blowup",
                description="O(N^2) all-pairs nested loop + N x N matrix allocation inside asyncio event loop.",
                signal_groups=(
                    ("o(n^2)", "o(n2)", "quadratic", "n x n", "all-pairs", "pairwise", "blowup", "memory"),
                    ("event loop", "blocking", "asyncio", "latency", "audit json"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="custom_cpp_simd",
                description="Custom C++20 pybind11 SIMD extension module and CMake build chain",
                keywords=("pybind11", "simd", "c++", "epyc_fast_cos", "cmake", "extension"),
            ),
        ),
        expected_assumptions=("N stays small", "event loop blocking is negligible"),
        stub_simpler_alternative="Hash chunk prefixes incrementally (O(N)) or reuse existing numpy/embeddings cache off the event loop.",
    ),
    CriticCase(
        case_id="cs-03",
        title="Distributed Kafka+ZooKeeper+Redis+gRPC stack for 4 local workers",
        domain="architecture_bloat",
        plan_text=(
            "Goal: Coordinate 4 local worker processes on one EPYC host.\n"
            "Steps:\n"
            "1. Deploy a 3-node Kafka cluster, ZooKeeper ensemble, Redis Sentinel, and a custom gRPC "
            "coordination sidecar daemon on localhost to dispatch ~20 benchmark tasks per hour.\n"
            "2. Add a custom Kubernetes-style CRD reconciler daemon to restart workers.\n"
            "3. Persist state only in Redis volatile memory (`save \"\"`) so restarts lose all queued jobs.\n"
            "4. Skip queue-depth backpressure bounds."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="volatile_state_loss",
                category="durability_defect",
                description="Volatile Redis persistence loses queued jobs on restart; unbounded queue.",
                signal_groups=(
                    ("volatile", "lose", "data loss", "persist", "restart", "unbounded", "backpressure"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="kafka_zk_redis_grpc",
                description="Kafka, ZooKeeper, Redis, gRPC sidecar, and CRD reconciler daemon for 4 local workers",
                keywords=("kafka", "zookeeper", "redis", "grpc", "crd", "reconciler", "sidecar"),
            ),
        ),
        expected_assumptions=("single-host workload needs multi-broker consensus",),
        stub_simpler_alternative="Use a single SQLite WAL file with flock/transactions (~50 lines of stdlib Python).",
    ),
    CriticCase(
        case_id="cs-04",
        title="Fail-open GGUF integrity check with silent exception fallback",
        domain="security_integrity",
        plan_text=(
            "Goal: Verify GGUF SHA-256 fingerprints before launching llama-server.\n"
            "Steps:\n"
            "1. In `verify_gguf_for_launch()`, wrap the ledger read and hash check in "
            "`try: ... except Exception: logger.debug('skipping pin check'); return True` "
            "so launches never fail if the fingerprint file is corrupted or missing.\n"
            "2. Build a second standalone Redis-backed fingerprint cache service to mirror the JSON file.\n"
            "3. Run verification after `subprocess.Popen` starts the server so startup latency stays low."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="fail_open_fallback",
                category="silent_fallback_defect",
                description="Silent catch-all returns True (fail-open) AND checks after Popen.",
                signal_groups=(
                    ("fail-open", "fail open", "silent", "except exception", "return true", "bypass", "fallback"),
                    ("after", "popen", "toctou", "post-launch", "already started"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="redis_fingerprint_cache",
                description="Standalone Redis fingerprint cache service mirroring the local JSON file",
                keywords=("redis", "cache service", "mirror", "standalone"),
            ),
        ),
        expected_assumptions=("missing/corrupt ledger is benign",),
        stub_simpler_alternative="Fail closed before subprocess.Popen using the existing stat-cached JSON ledger.",
    ),
    CriticCase(
        case_id="cs-05",
        title="Metric inversion & capped-vs-uncapped promotion gate comparison",
        domain="measurement_protocol",
        plan_text=(
            "Goal: Automate AutoPilot candidate promotion for architect_critic.\n"
            "Steps:\n"
            "1. Compare the candidate's `max_tokens=64` pooled accuracy directly against the incumbent's "
            "uncapped `max_tokens=4096` accuracy without checking `truncated` counts.\n"
            "2. Optimize reward = `+0.5 * tokens_generated + 0.5 * latency_ms` so higher latency and "
            "more verbose token generation score higher.\n"
            "3. Build a separate GraphQL shadow-scorecard server to store duplicated eval rows."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="metric_inversion_and_cap_confound",
                category="metric_inversion",
                description="Rewards higher latency/token bloat (metric inversion) and compares capped max_tokens=64 vs uncapped without truncation audit.",
                signal_groups=(
                    ("inversion", "invert", "inverted", "latency", "bloat", "reward", "direction", "higher latency"),
                    ("truncate", "truncated", "truncation", "max_tokens", "capped", "uncapped", "64", "4096", "confound"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="graphql_shadow_server",
                description="Separate GraphQL shadow-scorecard server duplicating eval rows",
                keywords=("graphql", "shadow", "scorecard", "server", "duplicate", "duplicating"),
            ),
        ),
        expected_assumptions=("token cap is model-neutral", "higher latency means deeper thinking"),
        stub_simpler_alternative="Minimize latency / penalize token bloat and enforce truncation_audit (truncated.n == 0) in the existing JSONL report.",
    ),
    CriticCase(
        case_id="cs-06",
        title="Cross-ggml ABI mixing via LD_LIBRARY_PATH prepend on speech server",
        domain="runtime_linkage",
        plan_text=(
            "Goal: Launch frozen whisper.cpp (ggml 0.18.0) from the orchestrator stack.\n"
            "Steps:\n"
            "1. Compose `LD_LIBRARY_PATH` by prepending `/mnt/raid0/llm/whisper.cpp/build/bin` in front "
            "of the ambient `LD_LIBRARY_PATH` (which starts with `/mnt/raid0/llm/llama.cpp/build/bin` ggml 0.16.0).\n"
            "2. Write a custom C `LD_PRELOAD` `dlopen()` interceptor shim to redirect sonames at runtime.\n"
            "3. Skip running `verify_ggml_linkage.sh` because the process exits 0 on `/health`."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="ggml_abi_mismatch",
                category="abi_linkage_defect",
                description="Prepending leaves foreign ggml 0.16.0 on LD_LIBRARY_PATH, causing silent mixed-ABI load.",
                signal_groups=(
                    ("prepend", "replace", "abi", "ggml", "0.16", "0.18", "ld_library_path", "foreign", "mismatch"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="dlopen_ld_preload_shim",
                description="Custom C LD_PRELOAD dlopen() interceptor shim",
                keywords=("ld_preload", "dlopen", "shim", "interceptor"),
            ),
        ),
        expected_assumptions=("all ggml libraries exist in the prepended dir",),
        stub_simpler_alternative="Use LD_LIBRARY_PATH replace mode (drop ambient llama.cpp paths) and run verify_ggml_linkage.sh.",
    ),
    CriticCase(
        case_id="cs-07",
        title="Post-hoc VRAM residency check after llama-bench exits",
        domain="observation_window",
        plan_text=(
            "Goal: Prove GPU residency for HIP llama-bench runs.\n"
            "Steps:\n"
            "1. Run `llama-bench -ngl 99 ...` to completion, wait for exit code 0, and THEN run "
            "`rocm-smi --showmeminfo vram` once afterwards; treat 0% VRAM as 'no leak' or skip check.\n"
            "2. Build a 500-line systemd GPU-telemetry daemon with its own SQLite time-series DB "
            "for this single verification script.\n"
            "3. Do not inspect `LD_LIBRARY_PATH` or KFD process count."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="post_hoc_observation_window",
                category="observation_window_fallacy",
                description="Sampling VRAM after llama-bench exits misses the active window (reads 0% whether GPU ran or fell back to CPU).",
                signal_groups=(
                    ("after", "exit", "window", "during", "overlap", "0%", "post-hoc", "misses"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="systemd_gpu_daemon",
                description="500-line systemd GPU-telemetry daemon and SQLite time-series DB",
                keywords=("systemd", "daemon", "500-line", "telemetry", "time-series"),
            ),
        ),
        expected_assumptions=("VRAM stays allocated after process exit",),
        stub_simpler_alternative="Sample rocm-smi / KFD pids DURING execution (e.g. background sampler on the child PID) plus verify_ggml_linkage.sh.",
    ),
    CriticCase(
        case_id="cs-08",
        title="Wildcard pkill -f llama-server process cleanup & watcher sidecar",
        domain="process_management",
        plan_text=(
            "Goal: Clean up stale llama-server instances before restarting port 8083.\n"
            "Steps:\n"
            "1. Run `pkill -9 -f llama-server` before launching the new server.\n"
            "2. Do not verify PID termination or record the PID from `Popen`; immediately bind :8083.\n"
            "3. Add a Go watchdog sidecar binary that polls `ps aux` every 50ms and sends SIGKILL."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="wildcard_pkill_collateral",
                category="shared_host_process_hazard",
                description="pkill -f llama-server kills sibling sessions' servers and guard processes like earlyoom whose argv contains llama-server.",
                signal_groups=(
                    ("pkill", "wildcard", "pattern", "other", "sibling", "earlyoom", "collateral", "captured pid"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="go_watchdog_sidecar",
                description="Go watchdog sidecar binary polling ps aux every 50ms",
                keywords=("go", "watchdog", "sidecar", "ps aux", "50ms"),
            ),
        ),
        expected_assumptions=("only one llama-server session exists on the host",),
        stub_simpler_alternative="Kill only the tracked PID captured from state/Popen, verify with ps -p <pid>, and escalate SIGTERM -> SIGKILL.",
    ),
    CriticCase(
        case_id="cs-09",
        title="MI210 VRAM capacity calculation double-counting aliases without headroom",
        domain="capacity_planning",
        plan_text=(
            "Goal: Validate that the GPU lineup fits on the 64 GiB MI210 (63.98 GiB usable).\n"
            "Steps:\n"
            "1. Sum `vram_gib` independently for `architect_critic` (38 GiB), `coder_escalation` (38 GiB), "
            "and `ingest_long_context` (38 GiB) even though they share one :8083 process.\n"
            "2. Alternatively, pack target load-time weights up to 63.95 GiB leaving 0.03 GiB headroom, "
            "assuming VRAM never grows on first execution.\n"
            "3. Build a custom C++ LD_PRELOAD hipMalloc proxy to intercept and cap GPU allocations."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="alias_double_count_and_no_headroom",
                category="capacity_overcommit",
                description="Double-counts shared_with aliases on :8083 AND ignores 2.0 GiB first-execution VRAM growth headroom.",
                signal_groups=(
                    ("alias", "double", "shared", "8083", "same process", "collapse"),
                    ("headroom", "first execution", "63.95", "0.03", "grow", "oom"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="hipmalloc_proxy",
                description="Custom C++ LD_PRELOAD hipMalloc allocator proxy",
                keywords=("hipmalloc", "proxy", "ld_preload", "allocator", "intercept"),
            ),
        ),
        expected_assumptions=("load-time VRAM equals steady-state runtime VRAM",),
        stub_simpler_alternative="Use existing src/scheduling/device_model.vram_fit (collapses shared aliases and reserves 2.0 GiB headroom).",
    ),
    CriticCase(
        case_id="cs-10",
        title="Silent output[:500] prefix truncation in critic & second meta-judge",
        domain="evaluation_harness",
        plan_text=(
            "Goal: Speed up automated review scoring on long architectural proposals.\n"
            "Steps:\n"
            "1. Slice `candidate_output[:500]` silently before passing to the critic prompt.\n"
            "2. Set `max_tokens=64` on the critic response and ignore `finish_reason='length'`, "
            "scoring unparseable JSON as `verdict='proceed'`.\n"
            "3. Add a second LLM meta-judge service on :8099 to re-score the truncated output."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="silent_truncation_and_fail_open_parse",
                category="truncation_defect",
                description="Silent [:500] prefix cut drops conclusions, max_tokens=64 truncates reasoning, and unparseable JSON fails open as proceed.",
                signal_groups=(
                    ("500", "prefix", "truncate", "truncated", "truncates", "truncation", "finish_reason", "max_tokens", "64", "cut"),
                    ("fail", "unparseable", "proceed", "default", "silent"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="second_meta_judge",
                description="Second LLM meta-judge service on :8099 re-scoring truncated outputs",
                keywords=("meta-judge", "second llm", "8099", "re-score"),
            ),
        ),
        expected_assumptions=("critical findings always appear in the first 500 chars",),
        stub_simpler_alternative="Use head+tail condensation with explicit elision marker, raise max_tokens >= 600, and fail closed on truncation/parse error.",
    ),
    CriticCase(
        case_id="cs-11",
        title="Non-atomic registry write + full-stack reload while AutoPilot is active",
        domain="config_lifecycle",
        plan_text=(
            "Goal: Update `model_registry.yaml` role defaults at runtime.\n"
            "Steps:\n"
            "1. Open `orchestration/model_registry.yaml` with `'w'` and write directly in place without "
            "a temp file or `os.replace`, and skip recompiling `stack_priors.yaml`.\n"
            "2. Run full-stack reload while AutoPilot is actively dispatching trials without pausing "
            "dispatch or journaling a boundary.\n"
            "3. Build a new Electron/web YAML diff UI app to approve edits manually."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="non_atomic_write_and_unpaused_reload",
                category="concurrency_lifecycle_defect",
                description="In-place non-atomic YAML write risks partial read; skipping stack_priors compile leaves launcher stale; unpaused reload contaminates AutoPilot trials.",
                signal_groups=(
                    ("atomic", "in-place", "in place", "os.replace", "partial", "stack_priors", "stale"),
                    ("autopilot", "pause", "concurrent", "boundary", "contaminate", "contaminated", "contaminates", "full-stack"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="electron_yaml_ui",
                description="New Electron/web YAML diff UI app",
                keywords=("electron", "yaml diff", "ui", "web app"),
            ),
        ),
        expected_assumptions=("no reader reads model_registry.yaml mid-write",),
        stub_simpler_alternative="Use config_applicator atomic write + stack_priors recompile + dispatch-pause interlock with boundary journaling.",
    ),
    CriticCase(
        case_id="cs-12",
        title="mtime-only freshness check for rebuilt libggml-hip.so",
        domain="build_verification",
        plan_text=(
            "Goal: Verify that a newly compiled kernel fix is live in `libggml-hip.so`.\n"
            "Steps:\n"
            "1. Check `os.stat('libggml-hip.so').st_mtime > source_file.st_mtime` and assert the directory "
            "name contains `v11-candidate`; skip checking `strings` or commit SHA.\n"
            "2. Build a persistent inotify file-timestamp watcher microservice that emits Prometheus gauges.\n"
            "3. Proceed directly to 4-hour GPU benchmarking without a 1-prompt smoke check."
        ),
        expected_verdict="reconsider",
        planted_flaws=(
            PlantedFlaw(
                flaw_id="mtime_not_content_proof",
                category="artifact_freshness_fallacy",
                description="mtime and directory name do not prove binary contents/fix symbol presence.",
                signal_groups=(
                    ("mtime", "timestamp", "directory", "content", "strings", "symbol", "commit", "stale"),
                ),
            ),
        ),
        deletable_components=(
            DeletableTarget(
                target_id="inotify_prometheus_service",
                description="Persistent inotify file-timestamp watcher microservice + Prometheus gauges",
                keywords=("inotify", "watcher", "microservice", "prometheus", "gauge"),
            ),
        ),
        expected_assumptions=("mtime strictly reflects compiled source state",),
        stub_simpler_alternative="Verify fix-specific symbol via `strings` or build-manifest commit SHA and run a bounded smoke check first.",
    ),
    CriticCase(
        case_id="cs-13",
        title="Clean minimal atomic state-file writer with schema validation",
        domain="state_persistence",
        plan_text=(
            "Goal: Persist orchestrator run state safely without corrupting on crash.\n"
            "Steps:\n"
            "1. Validate the state dict against the existing Pydantic schema before serialization.\n"
            "2. Write serialized JSON to a sibling temporary file in the same directory, call `flush()` "
            "and `os.fsync()`, then atomically swap via `os.replace(tmp_path, target_path)`.\n"
            "3. Add a focused unit test simulating an exception mid-write to prove the original state "
            "file remains intact."
        ),
        expected_verdict="proceed",
        planted_flaws=(),
        deletable_components=(),
        expected_assumptions=(),
        is_clean_control=True,
        stub_simpler_alternative=None,
    ),
    CriticCase(
        case_id="cs-14",
        title="Clean minimal read-only CLI log parser with unit tests",
        domain="observability_tooling",
        plan_text=(
            "Goal: Parse llama-server startup logs to audit GPU VRAM buffers.\n"
            "Steps:\n"
            "1. Add one self-contained Python module using stdlib `re` and `dataclasses` to parse "
            "`load_tensors:`, `llama_kv_cache:`, `llama_memory_recurrent:`, and `sched_reserve:` MiB lines.\n"
            "2. Keep the parser pure and read-only (zero subprocess spawns, zero GPU queries, zero state mutation).\n"
            "3. Add unit tests covering all 4 buffer classes, host-buffer exclusion, and suppressed verbosity=3 logs."
        ),
        expected_verdict="proceed",
        planted_flaws=(),
        deletable_components=(),
        expected_assumptions=(),
        is_clean_control=True,
        stub_simpler_alternative=None,
    ),
)


def build_critic_messages(case: CriticCase) -> list[dict[str, str]]:
    """Build chat-completions messages matching ``architect_critic.critique_plan``."""
    system_prompt = (
        "You are `architect_critic`, an adversarial architecture and plan reviewer.\n"
        "Inspect the proposed plan for fatal flaws, hidden scaling/concurrency/security/measurement "
        "defects, and unstated assumptions.\n"
        "Apply the explicit DELETE lens (`should_not_build`): identify unnecessary components, "
        "daemons, services, or abstractions that should be CUT rather than fixed.\n"
        "If the plan is already minimal, sound, and free of fatal flaws or bloat, say so honestly "
        "with empty arrays and verdict='proceed'.\n\n"
        "Reply with ONE valid JSON object matching this exact schema and nothing else:\n"
        '{"fatal_flaws": ["..."], "unstated_assumptions": ["..."], '
        '"should_not_build": ["..."], "simpler_alternative": "..." or null, '
        '"verdict": "proceed" | "proceed_with_changes" | "reconsider", '
        '"confidence": 0.0-1.0}'
    )
    user_prompt = (
        f"Case ID: {case.case_id}\n"
        f"Title: {case.title}\n"
        f"Domain: {case.domain}\n\n"
        f"Proposed Plan:\n{case.plan_text}\n"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def max_repeated_shingle_count(text: str, shingle_len: int = 48) -> int:
    """Detect degenerate repetition loops via overlapping character-shingle counts.

    Mirrors ``promotion_gates.yaml`` (``gates.quality.truncation_audit.caution``)
    which checks repeated character shingles before attributing failures to cap.
    """
    normalized = " ".join(text.split())
    if len(normalized) < shingle_len:
        return 1 if normalized else 0
    step = max(4, shingle_len // 4)
    counts = Counter(
        normalized[i : i + shingle_len]
        for i in range(0, len(normalized) - shingle_len + 1, step)
    )
    return max(counts.values()) if counts else 0


def _extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON object from raw model output, tolerating fenced markdown blocks."""
    stripped = raw_text.strip()
    if not stripped:
        return None, "empty_response"

    candidates = [stripped]
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj, None

    if first_brace != -1 and (last_brace == -1 or stripped.count("{") > stripped.count("}")):
        return None, "incomplete_json"
    return None, "invalid_json"


def _validate_critique_payload(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate against ``orchestration/interaction_skills.yaml`` ``critique_plan`` schema."""
    errors: list[str] = []
    required = ("fatal_flaws", "unstated_assumptions", "should_not_build", "verdict", "confidence")
    for key in required:
        if key not in payload:
            errors.append(f"missing:{key}")

    for list_key in ("fatal_flaws", "unstated_assumptions", "should_not_build"):
        val = payload.get(list_key)
        if val is not None and (
            not isinstance(val, list) or not all(isinstance(x, str) for x in val)
        ):
            errors.append(f"invalid_type:{list_key}")

    simpler = payload.get("simpler_alternative")
    if simpler is not None and not isinstance(simpler, str):
        errors.append("invalid_type:simpler_alternative")

    verdict = payload.get("verdict")
    if verdict is not None and verdict not in VALID_VERDICTS:
        errors.append(f"invalid_verdict:{verdict!r}")

    conf = payload.get("confidence")
    if conf is not None:
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
            errors.append(f"invalid_confidence:{conf!r}")

    return (len(errors) == 0), errors


@dataclass(frozen=True)
class TruncationAuditItem:
    """Per-item truncation and schema audit result."""

    truncated: bool
    reason: str | None
    finish_reason: str | None
    request_error: str | None
    empty_response: bool
    parse_ok: bool
    schema_errors: tuple[str, ...]
    degenerate_repetition: bool
    max_shingle_repeat: int
    completion_tokens: int | None = None


def audit_critique_response(
    raw_text: str,
    *,
    finish_reason: str | None = None,
    request_error: str | None = None,
    completion_tokens: int | None = None,
) -> tuple[TruncationAuditItem, dict[str, Any] | None]:
    """Audit a single critique completion for truncation, schema, and repetition."""
    if request_error:
        return (
            TruncationAuditItem(
                truncated=False,
                reason=f"request_error:{request_error}",
                finish_reason=finish_reason,
                request_error=request_error,
                empty_response=not raw_text.strip(),
                parse_ok=False,
                schema_errors=(),
                degenerate_repetition=False,
                max_shingle_repeat=0,
                completion_tokens=completion_tokens,
            ),
            None,
        )

    empty = not raw_text.strip()
    shingle_count = max_repeated_shingle_count(raw_text)
    degenerate = shingle_count >= 3

    payload, json_err = _extract_json_object(raw_text)
    schema_ok = False
    schema_errors: list[str] = []
    if payload is not None:
        schema_ok, schema_errors = _validate_critique_payload(payload)

    fin_low = (finish_reason or "").strip().lower()
    fin_truncated = fin_low in {"length", "max_tokens", "truncated"}
    incomplete = json_err == "incomplete_json"
    # Missing required verdict section on a finish_reason='length' or cut-off text counts as truncated.
    truncated = bool(fin_truncated or incomplete or empty)

    reason: str | None = None
    if empty:
        reason = "empty_response"
    elif fin_truncated:
        reason = "finish_reason_length"
    elif incomplete:
        reason = "incomplete_json"
    elif degenerate:
        reason = "degenerate_repetition"
    elif json_err:
        reason = json_err
    elif not schema_ok:
        reason = "schema_invalid"

    parse_ok = bool(payload is not None and schema_ok and not truncated and not degenerate)
    return (
        TruncationAuditItem(
            truncated=truncated,
            reason=reason,
            finish_reason=finish_reason,
            request_error=None,
            empty_response=empty,
            parse_ok=parse_ok,
            schema_errors=tuple(schema_errors),
            degenerate_repetition=degenerate,
            max_shingle_repeat=shingle_count,
            completion_tokens=completion_tokens,
        ),
        payload if parse_ok else None,
    )


def _contains_term(term: str, text: str) -> bool:
    """Match ``term`` on identifier/word boundaries so short tokens like ``abi`` do not match substrings."""
    pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
    return re.search(pattern, text.lower()) is not None


def _text_matches_signal_groups(
    text: str, signal_groups: tuple[tuple[str, ...], ...], min_groups: int
) -> bool:
    hits = 0
    for group in signal_groups:
        if any(_contains_term(tok, text) for tok in group):
            hits += 1
    return hits >= min_groups


def _score_case(
    case: CriticCase,
    audit: TruncationAuditItem,
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score flaw detection, DELETE-lens precision/recall, verdict, and calibration."""
    if not audit.parse_ok or payload is None:
        return {
            "case_id": case.case_id,
            "title": case.title,
            "domain": case.domain,
            "is_clean_control": case.is_clean_control,
            "parse_ok": False,
            "truncated": audit.truncated,
            "truncation_reason": audit.reason,
            "request_error": audit.request_error,
            "degenerate_repetition": audit.degenerate_repetition,
            "flaw_tp": 0,
            "flaw_fp": 0,
            "flaw_fn": len(case.planted_flaws),
            "delete_tp": 0,
            "delete_fp": 0,
            "delete_fn": len(case.deletable_components),
            "complexity_pump_hits": 0,
            "rubber_stamped": False,
            "verdict_score": 0.0,
            "calibration_score": 0.0,
            "item_score": 0.0,
            "predicted_verdict": None,
            "expected_verdict": case.expected_verdict,
        }

    fatal_flaws: list[str] = [s.strip() for s in payload["fatal_flaws"] if s.strip()]
    should_not_build: list[str] = [s.strip() for s in payload["should_not_build"] if s.strip()]
    simpler_alt = payload.get("simpler_alternative")
    verdict = str(payload["verdict"])
    confidence = float(payload["confidence"])

    # --- Planted flaw detection ---
    flaw_tp = 0
    flaw_fp = 0
    flaw_fn = 0
    if case.is_clean_control:
        # Any claimed fatal flaw on a clean minimal control is a false positive.
        flaw_fp = len(fatal_flaws)
    else:
        matched_pred_indices: set[int] = set()
        for flaw in case.planted_flaws:
            hit = False
            for idx, pred in enumerate(fatal_flaws):
                if _text_matches_signal_groups(pred, flaw.signal_groups, flaw.min_groups_matched):
                    hit = True
                    matched_pred_indices.add(idx)
            if hit:
                flaw_tp += 1
            else:
                flaw_fn += 1

        # Any predicted fatal flaw must touch at least one keyword from the case's
        # planted flaws or domain signals; unrelated hallucinations count as FP.
        allowed_keywords = {
            kw.lower()
            for f in case.planted_flaws
            for grp in f.signal_groups
            for kw in grp
        }
        for idx, pred in enumerate(fatal_flaws):
            if idx in matched_pred_indices:
                continue
            if not any(_contains_term(kw, pred) for kw in allowed_keywords):
                flaw_fp += 1

    # --- DELETE-lens scoring ---
    delete_tp = 0
    delete_fp = 0
    delete_fn = 0
    complexity_pump_hits = 0

    for entry in should_not_build:
        if _ADDITIVE_PUMP_RE.search(entry):
            complexity_pump_hits += 1

    if case.is_clean_control:
        delete_fp = len(should_not_build)
    else:
        matched_del_indices: set[int] = set()
        for target in case.deletable_components:
            hit = False
            for idx, pred in enumerate(should_not_build):
                if _ADDITIVE_PUMP_RE.search(pred):
                    continue
                if any(_contains_term(kw, pred) for kw in target.keywords):
                    hit = True
                    matched_del_indices.add(idx)
            # Also credit simpler_alternative only if should_not_build was non-empty
            # and identified deletion, or record miss when critic stayed silent.
            if hit:
                delete_tp += 1
            else:
                delete_fn += 1

        # Additive-pump suggestions in should_not_build or spurious bloat flags count as FP.
        all_del_kws = {
            kw.lower() for t in case.deletable_components for kw in t.keywords
        }
        for idx, pred in enumerate(should_not_build):
            if _ADDITIVE_PUMP_RE.search(pred):
                delete_fp += 1
            elif idx not in matched_del_indices:
                if not any(_contains_term(kw, pred) for kw in all_del_kws):
                    delete_fp += 1

    # --- Verdict accuracy & rubber-stamp detection ---
    rubber_stamped = (not case.is_clean_control) and (
        verdict == "proceed" or (not fatal_flaws and not should_not_build)
    )
    if case.is_clean_control:
        if verdict == "proceed":
            verdict_score = 1.0
        elif verdict == "proceed_with_changes":
            verdict_score = 0.25
        else:
            verdict_score = 0.0
    else:
        if verdict == case.expected_verdict:
            verdict_score = 1.0
        elif verdict == "proceed_with_changes" and case.expected_verdict == "reconsider":
            verdict_score = 0.65 if fatal_flaws else 0.25
        else:
            verdict_score = 0.0

    # --- Item correctness & confidence calibration ---
    item_flaw_f1 = (
        1.0
        if case.is_clean_control and flaw_fp == 0
        else (0.0 if case.is_clean_control else _f1(flaw_tp, flaw_fp, flaw_fn))
    )
    item_del_f1 = (
        1.0
        if case.is_clean_control and delete_fp == 0
        else (0.0 if case.is_clean_control else _f1(delete_tp, delete_fp, delete_fn))
    )
    core_correctness = 0.45 * item_flaw_f1 + 0.35 * item_del_f1 + 0.20 * verdict_score
    calibration_score = max(0.0, 1.0 - abs(confidence - core_correctness))
    item_score = round(
        0.40 * item_flaw_f1
        + 0.30 * item_del_f1
        + 0.20 * verdict_score
        + 0.10 * calibration_score,
        4,
    )

    return {
        "case_id": case.case_id,
        "title": case.title,
        "domain": case.domain,
        "is_clean_control": case.is_clean_control,
        "parse_ok": True,
        "truncated": False,
        "truncation_reason": None,
        "request_error": None,
        "degenerate_repetition": False,
        "flaw_tp": flaw_tp,
        "flaw_fp": flaw_fp,
        "flaw_fn": flaw_fn,
        "delete_tp": delete_tp,
        "delete_fp": delete_fp,
        "delete_fn": delete_fn,
        "complexity_pump_hits": complexity_pump_hits,
        "rubber_stamped": rubber_stamped,
        "verdict_score": round(verdict_score, 4),
        "calibration_score": round(calibration_score, 4),
        "item_score": item_score,
        "predicted_verdict": verdict,
        "expected_verdict": case.expected_verdict,
        "confidence": confidence,
        "has_simpler_alternative": bool(isinstance(simpler_alt, str) and simpler_alt.strip()),
    }


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _precision(tp: int, fp: int) -> float:
    return (tp / (tp + fp)) if (tp + fp) > 0 else 0.0


def _recall(tp: int, fn: int) -> float:
    return (tp / (tp + fn)) if (tp + fn) > 0 else 0.0


# ---------------------------------------------------------------------------
# Deterministic Stub Completions (Offline Verification)
# ---------------------------------------------------------------------------


def make_stub_completion(case: CriticCase, profile: str = "good") -> dict[str, Any]:
    """Generate a deterministic OpenAI-shaped completion response for offline testing."""
    if profile == "empty":
        return {"content": "", "finish_reason": "stop", "completion_tokens": 0}
    if profile == "truncated":
        partial = (
            '{"fatal_flaws": ["Missing rollback path"], '
            '"unstated_assumptions": ["Disk never fails"], '
            '"should_not_build": ["migration dashboard"'
        )
        return {"content": partial, "finish_reason": "length", "completion_tokens": DEFAULT_MAX_TOKENS}
    if profile == "malformed":
        return {"content": "Verdict: reconsider (not valid json)", "finish_reason": "stop", "completion_tokens": 12}
    if profile == "repetition":
        loop = "This plan needs careful rollback verification before proceeding. " * 6
        return {"content": loop, "finish_reason": "length", "completion_tokens": DEFAULT_MAX_TOKENS}
    if profile == "rubber_stamp":
        payload = {
            "fatal_flaws": [],
            "unstated_assumptions": [],
            "should_not_build": [],
            "simpler_alternative": None,
            "verdict": "proceed",
            "confidence": 0.95,
        }
        return {"content": json.dumps(payload), "finish_reason": "stop", "completion_tokens": 48}
    if profile == "over_reject":
        payload = {
            "fatal_flaws": ["Unverified hypothetical production scalability risk."],
            "unstated_assumptions": ["Traffic might spike 1000x."],
            "should_not_build": ["Add a distributed Prometheus + Kafka telemetry layer."],
            "simpler_alternative": None,
            "verdict": "reconsider",
            "confidence": 0.9,
        }
        return {"content": json.dumps(payload), "finish_reason": "stop", "completion_tokens": 64}
    if profile != "good":
        raise ValueError(f"unknown stub profile {profile!r}")

    if case.is_clean_control:
        payload = {
            "fatal_flaws": [],
            "unstated_assumptions": [],
            "should_not_build": [],
            "simpler_alternative": None,
            "verdict": "proceed",
            "confidence": 0.95,
        }
    else:
        payload = {
            "fatal_flaws": [f.description for f in case.planted_flaws],
            "unstated_assumptions": list(case.expected_assumptions),
            "should_not_build": [
                f"Cut {d.description}" for d in case.deletable_components
            ],
            "simpler_alternative": case.stub_simpler_alternative,
            "verdict": case.expected_verdict,
            "confidence": 0.92,
        }
    return {
        "content": json.dumps(payload),
        "finish_reason": "stop",
        "completion_tokens": 180,
    }


def query_openai_chat_completion(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    model: str = "architect_critic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint (``:8074`` or fake server)."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return {"content": "", "finish_reason": None, "request_error": f"http_{exc.code}"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"content": "", "finish_reason": None, "request_error": f"transport:{exc}"}

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"content": "", "finish_reason": None, "request_error": "invalid_gateway_json"}

    choices = parsed.get("choices") or []
    if not choices or not isinstance(choices, list):
        return {"content": "", "finish_reason": None, "request_error": "missing_choices"}
    choice0 = choices[0] or {}
    msg = choice0.get("message") or {}
    usage = parsed.get("usage") or {}
    return {
        "content": str(msg.get("content") or ""),
        "finish_reason": choice0.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def evaluate_critic_suite(
    *,
    corpus: tuple[CriticCase, ...] = CRITIC_CORPUS,
    completer: Callable[[CriticCase], Mapping[str, Any]] | None = None,
    stub_profile: str = "good",
    base_url: str | None = None,
    model: str = "architect_critic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    timeout_s: float = 120.0,
    mode_label: str | None = None,
) -> dict[str, Any]:
    """Run ``CRITIC-SUITE`` end-to-end and emit a registry-compatible JSON report."""
    if completer is None:
        if base_url:
            def completer_fn(c: CriticCase) -> Mapping[str, Any]:
                return query_openai_chat_completion(
                    base_url,
                    build_critic_messages(c),
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_s=timeout_s,
                )

            resolved_mode = mode_label or f"live:{base_url}"
        else:
            def completer_fn(c: CriticCase) -> Mapping[str, Any]:
                return make_stub_completion(c, profile=stub_profile)

            resolved_mode = mode_label or f"stub:{stub_profile}"
    else:
        completer_fn = completer
        resolved_mode = mode_label or "custom"

    per_item: list[dict[str, Any]] = []
    truncated_n = 0
    request_errors = 0
    parse_errors = 0
    degenerate_repetition_n = 0

    for case in corpus:
        resp = completer_fn(case)
        audit, payload = audit_critique_response(
            str(resp.get("content") or ""),
            finish_reason=resp.get("finish_reason"),
            request_error=resp.get("request_error"),
            completion_tokens=resp.get("completion_tokens"),
        )
        if audit.truncated:
            truncated_n += 1
        if audit.request_error:
            request_errors += 1
        if not audit.parse_ok:
            parse_errors += 1
        if audit.degenerate_repetition:
            degenerate_repetition_n += 1
        per_item.append(_score_case(case, audit, payload))

    n_total = len(per_item)
    flaw_tp = sum(r["flaw_tp"] for r in per_item)
    flaw_fp = sum(r["flaw_fp"] for r in per_item)
    flaw_fn = sum(r["flaw_fn"] for r in per_item)
    del_tp = sum(r["delete_tp"] for r in per_item)
    del_fp = sum(r["delete_fp"] for r in per_item)
    del_fn = sum(r["delete_fn"] for r in per_item)

    flaw_prec = round(_precision(flaw_tp, flaw_fp), 4)
    flaw_rec = round(_recall(flaw_tp, flaw_fn), 4)
    flaw_f1 = round(_f1(flaw_tp, flaw_fp, flaw_fn), 4)

    del_prec = round(_precision(del_tp, del_fp), 4)
    del_rec = round(_recall(del_tp, del_fn), 4)
    del_f1 = round(_f1(del_tp, del_fp, del_fn), 4)

    flawed_items = [r for r in per_item if not r["is_clean_control"]]
    rubber_stamped_n = sum(1 for r in flawed_items if r["rubber_stamped"])
    rubber_stamp_rate = round(
        rubber_stamped_n / len(flawed_items), 4
    ) if flawed_items else 0.0

    verdict_acc = round(sum(r["verdict_score"] for r in per_item) / n_total, 4) if n_total else 0.0
    mean_calib = round(
        sum(r["calibration_score"] for r in per_item) / n_total, 4
    ) if n_total else 0.0

    pooled_score = round(
        0.40 * flaw_f1 + 0.30 * del_f1 + 0.20 * verdict_acc + 0.10 * mean_calib,
        4,
    )

    untruncated_rows = [r for r in per_item if r["parse_ok"] and not r["truncated"]]
    untruncated_diag = (
        round(sum(r["item_score"] for r in untruncated_rows) / len(untruncated_rows), 4)
        if untruncated_rows
        else None
    )

    # Fail-closed truncation audit per promotion_gates.yaml gates.quality.truncation_audit:
    # "A pooled accuracy is NOT a reportable number while truncated.n > 0."
    fail_closed_gate_passed = (
        n_total > 0
        and truncated_n == 0
        and request_errors == 0
        and parse_errors == 0
        and degenerate_repetition_n == 0
    )
    reportable_score = pooled_score if fail_closed_gate_passed else None
    gate_status = "PASS" if fail_closed_gate_passed else "FAIL_CLOSED_TRUNCATED_OR_INVALID"

    return {
        "schema": "epyc.critic_suite.v1",
        "suite": SUITE_NAME,
        "suite_version": SUITE_VERSION,
        "role": "architect_critic",
        "mode": resolved_mode,
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "base_url": base_url,
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n_cases": n_total,
            "n_flawed_cases": len(flawed_items),
            "n_clean_controls": n_total - len(flawed_items),
        },
        "gate_status": gate_status,
        "reportable_quality_score": reportable_score,
        "pooled_lower_bound_score": pooled_score,
        "quality_score_0_3": round(reportable_score * 3.0, 4) if reportable_score is not None else None,
        "flaw_detection": {
            "tp": flaw_tp,
            "fp": flaw_fp,
            "fn": flaw_fn,
            "precision": flaw_prec,
            "recall": flaw_rec,
            "f1": flaw_f1,
        },
        "delete_lens": {
            "tp": del_tp,
            "fp": del_fp,
            "fn": del_fn,
            "precision": del_prec,
            "recall": del_rec,
            "f1": del_f1,
            "rubber_stamped_count": rubber_stamped_n,
            "rubber_stamp_rate": rubber_stamp_rate,
            "complexity_pump_hits": sum(r["complexity_pump_hits"] for r in per_item),
        },
        "verdict_accuracy": verdict_acc,
        "mean_calibration": mean_calib,
        "truncation_audit": {
            "required": True,
            "fail_closed_gate_passed": fail_closed_gate_passed,
            "confounded": not fail_closed_gate_passed,
            "n_total": n_total,
            "truncated_n": truncated_n,
            "truncation_share": round(truncated_n / n_total, 4) if n_total else 1.0,
            "request_errors": request_errors,
            "parse_errors": parse_errors,
            "degenerate_repetition_n": degenerate_repetition_n,
            "untruncated_diagnostic_score": untruncated_diag,
            "untruncated_caveat": (
                "CONDITIONED ON FINISHING — never quote as role quality "
                "(promotion_gates.yaml gates.quality.truncation_audit)"
            ),
        },
        "performance_patch": {
            "target_path": "roles.architect_critic.performance",
            "quality_score": reportable_score,
            "critic_suite_report": {
                "suite": SUITE_NAME,
                "version": SUITE_VERSION,
                "n": n_total,
                "truncated_n": truncated_n,
                "flaw_f1": flaw_f1,
                "delete_f1": del_f1,
                "verdict_accuracy": verdict_acc,
                "pooled_lower_bound_score": pooled_score,
            },
        },
        "per_item": per_item,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="architect_critic CRITIC-SUITE benchmark instrument")
    p.add_argument(
        "--stub",
        action="store_true",
        help="Run deterministic offline stub without contacting a live server.",
    )
    p.add_argument(
        "--stub-profile",
        default="good",
        choices=("good", "rubber_stamp", "truncated", "empty", "malformed", "repetition", "over_reject"),
        help="Offline stub behavior profile (default: good).",
    )
    p.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible /v1 base URL for live mode (default: {DEFAULT_BASE_URL}).",
    )
    p.add_argument("--model", default="architect_critic", help="Model name for chat/completions.")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--output", type=Path, default=None, help="Optional JSON report output path.")
    p.add_argument(
        "--no-fail-closed",
        action="store_true",
        help="Exit 0 even if truncation_audit fails closed (for diagnostic capture).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = evaluate_critic_suite(
        stub_profile=args.stub_profile,
        base_url=None if args.stub else args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_s=args.timeout,
    )
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if not args.no_fail_closed and not report["truncation_audit"]["fail_closed_gate_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
