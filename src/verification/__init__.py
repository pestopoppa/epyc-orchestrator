"""Execution-free verification signals (EV-12).

Public API for the Dockerless patch-verdict verifier. See
``patch_verifier`` for the check list, the
``orchestration/verification_report.schema.json`` alignment, and the eval-tower
hook contract consumed by Wave-2 B1.
"""

from __future__ import annotations

from src.verification.deterministic_cascade import (
    DEFAULT_CHECKS,
    CascadeDecision,
    CascadeVerdict,
    CheckResult,
    DeterministicCheck,
    deterministic_cascade_enabled,
    verify_deterministic_cascade,
)
from src.verification.patch_pre_gate import (
    ESCALATE_ON_VERDICT,
    PreGateSignal,
    evaluate_patch_pre_gate,
    should_escalate_patch,
)
from src.verification.patch_verifier import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    Certificate,
    Check,
    PatchParseError,
    VerdictResult,
    parse_unified_diff,
    verify_patch,
)
from src.verification.sherlock_vulnerability import (
    NodeRec,
    WorkflowRec,
    inject_faults,
    receipt_json,
    run_benchmark,
    sherlock_verdict,
    spec_verify_verdict,
    synthetic_wal,
)

__all__ = [
    "verify_patch",
    "VerdictResult",
    "Check",
    "Certificate",
    "PatchParseError",
    "parse_unified_diff",
    "PASS",
    "FAIL",
    "INCONCLUSIVE",
    # EV-12 pre-gate signal (pure static policy over verify_patch)
    "evaluate_patch_pre_gate",
    "should_escalate_patch",
    "PreGateSignal",
    "ESCALATE_ON_VERDICT",
    # RTG-DET-VERIFIER-FIRST-CASCADE-1 sub-10ms deterministic cascade
    "CascadeDecision",
    "CascadeVerdict",
    "CheckResult",
    "DEFAULT_CHECKS",
    "DeterministicCheck",
    "deterministic_cascade_enabled",
    "verify_deterministic_cascade",
    # RTG-SHERLOCK-VULNERABILITY-AND-SPEC-VERIFY-1 offline WAL replay/shadow simulator
    "NodeRec",
    "WorkflowRec",
    "synthetic_wal",
    "inject_faults",
    "sherlock_verdict",
    "spec_verify_verdict",
    "run_benchmark",
    "receipt_json",
]
