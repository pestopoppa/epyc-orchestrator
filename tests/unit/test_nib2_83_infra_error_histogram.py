"""NIB2-83 unit tests: residual infra error classification, negative controls, and corpus audit.

Verifies:
1. Every newly added structural reason (`INFRA_FAILURE_REASONS`), provenance class
   (`INFRA_PROVENANCE_CLASSES`), and platform error text shape (`INFRA_ERROR_PATTERNS`
   and HTTP refusal regex) classifies as `infra_failed` (never `task_failed`) and
   stays 100% synced with `typed_outcome.classify_error_class`.
2. Genuine agent/model task failures (including every agent-failure template seen in
   the stored post-E17 and historical corpora, plus substring-collision traps) STILL
   classify as `task_failed` — zero false-positive inflation.
3. The deterministic histogram script (`scripts/analysis/nib2_83_error_histogram.py`)
   reproduces exact before-vs-after misclassification deltas on both synthetic post-E17
   fixtures and the real stored corpus.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.analysis.nib2_83_error_histogram import (  # noqa: E402
    E17_ERA_ID,
    E17_POLICY,
    PRE_NIB2_83_INFRA_ERROR_PATTERNS,
    PRE_NIB2_83_INFRA_FAILURE_REASONS,
    PRE_NIB2_83_INFRA_PROVENANCE_CLASSES,
    categorize_error_template,
    classify_pre_nib2_83_disposition,
    discover_default_sources,
    normalize_error_template,
    scan_sources,
)
from src.autopilot_core.measurement_guards import (  # noqa: E402
    DISPOSITION_INFRA_FAILED,
    DISPOSITION_SCORED,
    DISPOSITION_TASK_FAILED,
    INFRA_ERROR_PATTERNS,
    INFRA_FAILURE_REASONS,
    INFRA_PROVENANCE_CLASSES,
    infra_failure_reason,
    measurement_disposition,
)
from src.autopilot_core.typed_outcome import (  # noqa: E402
    ERROR_CLASSES,
    INFRA_REASON_TO_ERROR_CLASS,
    PROVENANCE_CLASS_TO_ERROR_CLASS,
    classify_error_class,
)

# ── 1. Structural reasons & provenance classes + typed_outcome sync ──────────


NEW_INFRA_REASONS = sorted(INFRA_FAILURE_REASONS - PRE_NIB2_83_INFRA_FAILURE_REASONS)
NEW_PROVENANCE_CLASSES = sorted(INFRA_PROVENANCE_CLASSES - PRE_NIB2_83_INFRA_PROVENANCE_CLASSES)


def test_taxonomy_additions_are_nonempty_and_synced_with_typed_outcome() -> None:
    assert NEW_INFRA_REASONS, "NIB2-83 must add empirically grounded structural infra reasons"
    assert NEW_PROVENANCE_CLASSES, "NIB2-83 must add structural provenance classes"
    assert set(INFRA_ERROR_PATTERNS) > set(PRE_NIB2_83_INFRA_ERROR_PATTERNS)

    for reason in INFRA_FAILURE_REASONS:
        assert reason in INFRA_REASON_TO_ERROR_CLASS, f"missing typed_outcome map for {reason!r}"
        mapped = classify_error_class(infra_reason=reason)
        assert mapped in ERROR_CLASSES
        assert mapped != "unknown_error", f"{reason!r} mapped to unknown_error"

    for prov in INFRA_PROVENANCE_CLASSES:
        assert prov in PROVENANCE_CLASS_TO_ERROR_CLASS, f"missing typed_outcome map for {prov!r}"
        mapped = classify_error_class(failure_provenance={"class": prov})
        assert mapped in ERROR_CLASSES
        assert mapped != "unknown_error", f"{prov!r} mapped to unknown_error"


@pytest.mark.parametrize("reason", NEW_INFRA_REASONS)
def test_every_new_infra_failure_reason_classifies_as_infra_failed(reason: str) -> None:
    resp = {"answer": "", "tokens_generated": 0, "failure_reason": reason}
    assert infra_failure_reason(resp, error=f"{reason}: detail") == reason
    assert measurement_disposition(resp, error=f"{reason}: detail") == DISPOSITION_INFRA_FAILED
    # Self-labelled error text without structural resp dict must also preserve exact reason.
    assert infra_failure_reason(None, error=f"{reason}: synthetic detail") == reason
    assert (
        measurement_disposition(None, error=f"{reason}: synthetic detail")
        == DISPOSITION_INFRA_FAILED
    )


@pytest.mark.parametrize("prov_cls", NEW_PROVENANCE_CLASSES)
def test_every_new_provenance_class_classifies_as_infra_failed(prov_cls: str) -> None:
    resp = {
        "answer": "partial text",
        "tokens_generated": 5,
        "failure_provenance": {"schema": "epyc.failure_provenance.v1", "class": prov_cls},
    }
    assert infra_failure_reason(resp, error="unrecognized text") == prov_cls
    assert measurement_disposition(resp, error="unrecognized text") == DISPOSITION_INFRA_FAILED


# ── 2. Platform-caused residual error shapes -> infra_failed ─────────────────


PLATFORM_RESIDUAL_SHAPES: list[tuple[str, str]] = [
    # Eval harness lifecycle / drain / orphan / cancellation (32x real corpus misses + eval_tower emitters)
    (
        "eval_backend_drain_unproven: model-backed scoring not admitted (api_lifecycle_reducer_degraded)",
        "eval_backend_drain_unproven",
    ),
    (
        "some prior error; eval_backend_drain_unproven: serial eval backend lifecycle not certified (degraded)",
        "legacy_error_text_match",
    ),
    (
        "eval_orphan_contamination: request may still be decoding server-side after 30.0s drain",
        "eval_orphan_contamination",
    ),
    (
        "prior failure; eval_orphan_contamination: request may still be decoding server-side after 30.0s drain",
        "legacy_error_text_match",
    ),
    (
        "eval_cancelled_after_backend_drain_failure",
        "eval_cancelled_after_backend_drain_failure",
    ),
    (
        "eval_cancelled_after_no_progress_timeout",
        "eval_cancelled_after_no_progress_timeout",
    ),
    (
        "eval_no_progress_timeout: serial eval question made no progress for 600.0s",
        "eval_no_progress_timeout",
    ),
    # CPU-region lock & contention/admission/parking/wiring (observed post-E17 in serving_calls & filings)
    (
        "region admission deadline exceeded (role=frontdoor, tag=chat-8615faf5)",
        "legacy_error_text_match",
    ),
    (
        "region admission cancelled before acquire (role=frontdoor, tag=chat-1234abcd)",
        "legacy_error_text_match",
    ),
    (
        "region lock deadline exceeded (role=GLOBAL, region=q0, tag=chat-9ac9a376)",
        "legacy_error_text_match",
    ),
    (
        "region lock cancelled before acquire (role=worker_general, region=q1, tag=chat-abcd1234)",
        "legacy_error_text_match",
    ),
    (
        "local region lock deadline exceeded (tag=chat-abcd1234)",
        "legacy_error_text_match",
    ),
    (
        "inference/region lock not acquired for architect_general",
        "legacy_error_text_match",
    ),
    (
        "lock_unavailable: inference/region lock not acquired",
        "lock_unavailable",
    ),
    (
        "contention gate denied role=coder_escalation class=background: slot busy",
        "legacy_error_text_match",
    ),
    (
        "ContentionDenied: placement denied role=frontdoor reason=race_lost",
        "legacy_error_text_match",
    ),
    (
        "Backend queue full for http://localhost:8072",
        "legacy_error_text_match",
    ),
    (
        "admission_denied: queue saturated",
        "admission_denied",
    ),
    (
        "role_parked: gpu lent to autokernel",
        "role_parked",
    ),
    (
        "No backend configured for role 'coder_escalation'. Provide server_urls or model_server.",
        "legacy_error_text_match",
    ),
    (
        "vision_unavailable: RuntimeError: Image not found: /data/img.jpg",
        "vision_unavailable",
    ),
    # HTTP 4xx/5xx refusal / rate-limit / capacity / empty JSON body (58x real corpus misses + 54x latent)
    (
        "Client error '422 Unprocessable Entity' for url 'http://localhost:8000/chat'",
        "legacy_error_text_match",
    ),
    (
        "HTTPStatusError: Client error '429 Too Many Requests' for url 'http://localhost:8000/chat'",
        "legacy_error_text_match",
    ),
    (
        "Client error '400 Bad Request' for url 'http://localhost:8000/chat'",
        "legacy_error_text_match",
    ),
    (
        "Client error '413 Payload Too Large' for url 'http://localhost:8000/chat'",
        "legacy_error_text_match",
    ),
    (
        "Inference failed: llama-server HTTP 400",
        "legacy_error_text_match",
    ),
    (
        "Inference failed: chat_completions HTTP 400",
        "legacy_error_text_match",
    ),
    (
        "Inference failed: chat_completions HTTP 500",
        "legacy_error_text_match",
    ),
    (
        "context overflow (prompt): request (18234 tokens) exceeds the available context size (16384 tokens)",
        "legacy_error_text_match",
    ),
    (
        "prompt exceeds n_ctx (32768)",
        "legacy_error_text_match",
    ),
    (
        "Expecting value: line 1 column 1 (char 0)",
        "legacy_error_text_match",
    ),
    # Transport EOF / protocol / hardware OOM / ROCm / disk full
    (
        "RemoteDisconnected: Remote end closed response stream",
        "legacy_error_text_match",
    ),
    (
        "Unexpected EOF while reading chunked response",
        "legacy_error_text_match",
    ),
    (
        "ReadError: [Errno 104] peer reset stream",
        "legacy_error_text_match",
    ),
    (
        "WriteError: socket write failed",
        "legacy_error_text_match",
    ),
    (
        "LocalProtocolError: malformed chunked encoding",
        "legacy_error_text_match",
    ),
    (
        "CUDA out of memory while allocating KV cache",
        "legacy_error_text_match",
    ),
    (
        "HIP error: hipErrorOutOfMemory on device 0",
        "legacy_error_text_match",
    ),
    (
        "ggml_backend_hip_buffer_type_alloc_buffer: allocation failed",
        "legacy_error_text_match",
    ),
    (
        "amdkfd: GPU reset triggered during kernel launch",
        "legacy_error_text_match",
    ),
    (
        "OSError: [Errno 28] No space left on device",
        "legacy_error_text_match",
    ),
]


@pytest.mark.parametrize(("error_text", "expected_reason"), PLATFORM_RESIDUAL_SHAPES)
def test_platform_residual_shapes_classify_as_infra_failed(
    error_text: str, expected_reason: str
) -> None:
    resp = {"answer": "", "tokens_generated": 12}
    assert infra_failure_reason(resp, error=error_text) == expected_reason
    assert measurement_disposition(resp, error=error_text) == DISPOSITION_INFRA_FAILED
    # Also verify bare-error call shape without resp dict.
    assert measurement_disposition(None, error=error_text) == DISPOSITION_INFRA_FAILED


# ── 3. Negative controls: genuine agent/model failures MUST stay task_failed ─


GENUINE_AGENT_FAILURE_CONTROLS: list[str] = [
    # Exact post-E17 and historical corpus agent failures
    (
        '[FAILED: repeated no-progress nudges at frontdoor: Your output was all comments — '
        'no executable code ran. You already reasoned through the problem. Call FINAL now '
        'with the actual value — e.g. FINAL("B") or FINAL(42).]'
    ),
    (
        "[FAILED: repeated no-progress nudges at coder_escalation: Your output was all comments — "
        "no executable code ran. This turn requires a tool call. Write executable Python now.]"
    ),
    (
        "[FAILED: repeated no-progress nudges at worker_vision: STOP using input(). "
        "It is blocked in the REPL.]"
    ),
    "[FAILED: Terminal role architect_general: NameError: name 'CALL' is not defined]",
    "[FAILED: Terminal role architect_general: NameError: name 'TOOL' is not defined]",
    "[FAILED: Terminal role architect_general: ValueError: Unknown tool: get_eval_secret]",
    "[FAILED: Terminal role architect_general: ValueError: Unknown tool: search_files]",
    "Plan rejected by architect review: Plan truncated mid-sentence; problem incomplete.",
    "Plan rejected by architect review: Constraint conflict makes task impossible to fulfill as requested.",
    "no valid file blocks parsed from model output",
    "RuntimeError: functional verifier failed",
    # Generic model/code/format/assertion failures
    "model declined the task",
    "model produced nonsense",
    "backend busy",  # pinned by test_eval_tower_concurrency_metrics.py
    "Wrong answer: expected 'B', got 'A'",
    "Format violation: missing \\boxed{} final answer",
    "SyntaxError: invalid syntax (solution.py, line 14)",
    "IndentationError: unexpected indent",
    "AssertionError: expected 422, got 400",
    "AssertionError: expected 429, got 200",
    "ZeroDivisionError: division by zero in generated solver",
    "TypeError: '>=' not supported between instances of 'int' and 'NoneType'",
    "no such group",
    # Substring collision traps (oom/hip/kfd/503 inside ordinary words or durations)
    "room temperature calculation off by 1.503s",
    "shipping address validation failed after 0.502s",
    "hippopotamus count mismatch: expected 1503, got 1504",
    "foo503bar took 503s and returned boom",
    "spreaderror in portfolio variance calculation",
    "rewriteerror in AST normalization pass",
]


@pytest.mark.parametrize("error_text", GENUINE_AGENT_FAILURE_CONTROLS)
def test_genuine_agent_failures_and_traps_remain_task_failed(error_text: str) -> None:
    resp = {"answer": "generated answer", "tokens_generated": 24}
    assert infra_failure_reason(resp, error=error_text) is None
    assert measurement_disposition(resp, error=error_text) == DISPOSITION_TASK_FAILED
    assert measurement_disposition(None, error=error_text) == DISPOSITION_TASK_FAILED


def test_clean_scored_and_generated_empty_answers_remain_scored() -> None:
    assert measurement_disposition({"answer": "42", "tokens_generated": 3}) == DISPOSITION_SCORED
    assert measurement_disposition({"answer": "", "tokens_generated": 64}) == DISPOSITION_SCORED


# ── 4. Histogram normalization, synthetic replay & real-corpus verification ──


def test_normalize_error_template_strips_volatile_tokens() -> None:
    long_ref = "1234567" + "8901234"
    raw = (
        "HTTPStatusError: Client error '429 Too Many Requests' for url "
        "'http://localhost:8000/chat' pid=12345 at 2026-11-04T12:34:56Z "
        "after 90.12s tag=chat-8615faf5 id=550e8400-e29b-41d4-a716-446655440000 "
        f"ref={long_ref}"
    )
    norm = normalize_error_template(raw)
    assert "<URL>" in norm
    assert "pid=<PID>" in norm
    assert "<TS>" in norm
    assert "<DUR>s" in norm
    assert "chat-<ID>" in norm
    assert "<UUID>" in norm
    assert "<DIGITS>" in norm
    assert "8000" not in norm
    assert long_ref not in norm
    assert categorize_error_template(norm) == "platform_infra"


def test_histogram_before_after_reclassification_on_synthetic_post_e17_cohort(
    tmp_path: Path,
) -> None:
    journal = tmp_path / "post_e17_journal.jsonl"
    trial = {
        "trial_id": 2001,
        "timestamp": "2026-11-15T10:00:00Z",
        "eval_details": {
            "details": {
                "quality_denominator_policy": E17_POLICY,
                "eval_quality_era": E17_ERA_ID,
            },
            "question_results": [
                # 1. Clean scored pass
                {"qid": "q1", "suite": "math", "correct": True, "tokens_generated": 10},
                # 2. Genuine agent failure -> stays task_failed before & after
                {
                    "qid": "q2",
                    "suite": "code",
                    "correct": False,
                    "error": True,
                    "error_detail": "[FAILED: repeated no-progress nudges at frontdoor: all comments]",
                    "disposition": DISPOSITION_TASK_FAILED,
                },
                # 3. Unrecognized eval drain failure -> reclassified task_failed -> infra_failed
                {
                    "qid": "q3",
                    "suite": "long",
                    "correct": False,
                    "error": True,
                    "error_detail": "eval_backend_drain_unproven: model-backed scoring not admitted (degraded)",
                    "disposition": DISPOSITION_TASK_FAILED,
                },
                # 4. Unrecognized HTTP 422 -> reclassified task_failed -> infra_failed
                {
                    "qid": "q4",
                    "suite": "math",
                    "correct": False,
                    "error": True,
                    "error_detail": "Client error '422 Unprocessable Entity' for url 'http://localhost:8000/chat'",
                    "disposition": DISPOSITION_TASK_FAILED,
                },
                # 5. Unrecognized bare region-lock deadline exceeded -> reclassified task_failed -> infra_failed
                {
                    "qid": "q5",
                    "suite": "math",
                    "correct": False,
                    "error": True,
                    "error_detail": "region admission deadline exceeded (role=frontdoor, tag=chat-deadbeef)",
                    "disposition": DISPOSITION_TASK_FAILED,
                },
                # 6. Pre-existing infra failure -> stays infra_failed before & after
                {
                    "qid": "q6",
                    "suite": "math",
                    "correct": False,
                    "error": True,
                    "error_detail": "ReadTimeout: timed out",
                    "disposition": DISPOSITION_INFRA_FAILED,
                },
            ],
        },
    }
    journal.write_text(json.dumps(trial) + "\n", encoding="utf-8")

    # Verify pre-NIB2-83 vs live classifier directly on q3..q5 and q2.
    assert (
        classify_pre_nib2_83_disposition(
            None, error="region admission deadline exceeded (role=frontdoor, tag=chat-deadbeef)"
        )
        == DISPOSITION_TASK_FAILED
    )
    assert (
        measurement_disposition(
            None, error="region admission deadline exceeded (role=frontdoor, tag=chat-deadbeef)"
        )
        == DISPOSITION_INFRA_FAILED
    )

    report = scan_sources([("synthetic_post_e17", journal)], post_e17_only=True)
    post = report["post_e17_slice"]
    assert report["corpus_totals"]["post_e17_rows_scanned"] == 6
    assert post["error_rows"] == 5
    assert post["pre_nib2_83_dispositions"] == {
        DISPOSITION_INFRA_FAILED: 1,
        DISPOSITION_TASK_FAILED: 4,
    }
    assert post["post_nib2_83_dispositions"] == {
        DISPOSITION_INFRA_FAILED: 4,
        DISPOSITION_TASK_FAILED: 1,
    }
    assert post["reclassified_task_failed_to_infra_failed"] == 3
    assert post["pre_residual_by_category"] == {"agent_task_failure": 1, "platform_infra": 3}
    assert post["post_residual_by_category"] == {"agent_task_failure": 1}


def test_real_stored_corpus_before_after_reclassification_is_reproducible() -> None:
    """Reproduce exact before-vs-after counts over the stored EPYC corpora on disk."""
    research_root = Path("/workspace/repos/epyc-inference-research")
    workspace_root = Path("/workspace")
    sources = discover_default_sources(
        orch_root=_REPO_ROOT,
        research_root=research_root,
        workspace_root=workspace_root,
    )
    if not sources:
        pytest.skip("stored evaluation corpora not present in this checkout")

    report = scan_sources(sources)
    post = report["post_e17_slice"]
    full = report["full_corpus_slice"]

    # Post-E17 slice: zero residual platform_infra, all genuine agent failures preserved.
    assert post["post_residual_by_category"].get("platform_infra", 0) == 0
    assert post["post_residual_by_category"].get("agent_task_failure", 0) == post[
        "pre_residual_by_category"
    ].get("agent_task_failure", 0)
    # Bare-message resilience on post-E17 serving_calls / harness filings:
    # every unwrapped platform error now classifies as infra_failed.
    assert post["bare_message_resilience"]["post_nib2_83_bare_task_failed"] == 0
    if post["bare_message_resilience"]["pre_nib2_83_bare_task_failed"] > 0:
        assert post["bare_message_resilience"]["bare_reclassified_to_infra_failed"] == (
            post["bare_message_resilience"]["pre_nib2_83_bare_task_failed"]
        )

    # Full corpus: all platform_infra direct residuals eliminated, zero genuine agent
    # failures or scorer defects falsely reclassified into infra.
    assert full["post_residual_by_category"].get("platform_infra", 0) == 0
    assert full["post_residual_by_category"].get("agent_task_failure", 0) == full[
        "pre_residual_by_category"
    ].get("agent_task_failure", 0)
    assert full["post_residual_by_category"].get("scorer_or_dataset_defect", 0) == full[
        "pre_residual_by_category"
    ].get("scorer_or_dataset_defect", 0)
    if full["pre_residual_by_category"].get("platform_infra", 0) > 0:
        assert full["reclassified_task_failed_to_infra_failed"] == full[
            "pre_residual_by_category"
        ]["platform_infra"]
