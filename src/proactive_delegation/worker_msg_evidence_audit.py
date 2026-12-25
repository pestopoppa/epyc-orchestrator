"""Conservative, zero-training audit of explicitly structured worker messages.

Claims are supplied as a list, not inferred from prose. A source supports a claim
only when its text contains the complete claim (case and whitespace normalized).
This is lexical evidence, not verification of the source's truth or entailment.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.proactive_delegation.worker_task_brief import AcceptanceCheckResult, WorkerTaskBrief

TRACE_DIR = Path("/mnt/raid0/llm/tmp/sprint_c_trajectories")
JOURNAL = Path("/mnt/raid0/llm/epyc-orchestrator/orchestration/autopilot_journal_1.jsonl")
OUTPUT = Path("docs/reports/worker-msg-evidence-audit-20261218.json")


@dataclass(frozen=True)
class PeerVerificationReceipt:
    claim_id: str
    peer_id: str
    discriminating_test_cmd: str
    test_exit_code: int
    test_passed: bool
    candidate_artifact_sha256: str
    schema_valid: bool
    observed_outcome: str
    verified_at_utc: str | None = None


def _valid_artifact_sha256(digest: str | None) -> bool:
    return (
        isinstance(digest, str)
        and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
        and len(set(digest)) > 1
    )


def validate_peer_verification_receipt(
    receipt: PeerVerificationReceipt, expected_artifact_sha256: str | None = None
) -> tuple[bool, list[str]]:
    """Require a passing test report bound to a digest supplied by the caller."""
    errors = []
    for field in ("claim_id", "peer_id", "discriminating_test_cmd", "observed_outcome"):
        value = getattr(receipt, field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field} is required")
    if receipt.schema_valid is not True:
        errors.append("schema validation did not pass")
    if (
        receipt.test_passed is not True
        or type(receipt.test_exit_code) is not int
        or receipt.test_exit_code != 0
    ):
        errors.append("discriminating test did not pass")
    if not _valid_artifact_sha256(receipt.candidate_artifact_sha256):
        errors.append("candidate artifact SHA-256 is missing, malformed, or a placeholder")
    if not _valid_artifact_sha256(expected_artifact_sha256):
        errors.append("expected artifact SHA-256 is missing, malformed, or a placeholder")
    elif receipt.candidate_artifact_sha256 != expected_artifact_sha256:
        errors.append("candidate artifact SHA-256 does not match expected artifact SHA-256")
    return not errors, errors


@dataclass(frozen=True)
class PeerClaimAdoption:
    status: Literal["hypothesis", "verified", "unchecked"]
    adopted: bool
    reason: str


@dataclass(frozen=True)
class Swarms4SciDiscriminatingGate:
    enforce: bool = True

    def evaluate_peer_claim_adoption(
        self,
        claim_id: str,
        receipt: PeerVerificationReceipt | None = None,
        expected_artifact_sha256: str | None = None,
    ) -> PeerClaimAdoption:
        """Check evidence before a caller adopts a claim into shared state."""
        if not self.enforce:
            return PeerClaimAdoption("unchecked", True, "gate disabled")
        if receipt is None:
            return PeerClaimAdoption("hypothesis", False, "peer verification receipt is missing")
        if receipt.claim_id != claim_id:
            return PeerClaimAdoption("hypothesis", False, "receipt belongs to a different claim")
        valid, errors = validate_peer_verification_receipt(receipt, expected_artifact_sha256)
        if not valid:
            return PeerClaimAdoption("hypothesis", False, "; ".join(errors))
        return PeerClaimAdoption("verified", True, "passing test and matching artifact SHA-256")


def estimate_causal_cmr(*args: Any, **kwargs: Any) -> None:
    """Observational message traces cannot identify counterfactual message reward."""
    raise ValueError("Refusing causal CMR estimation from observational traces")


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def audit_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Audit one explicitly annotated trace; missing quality stays unknown."""
    brief = WorkerTaskBrief.from_dict(trace["brief"])
    result = AcceptanceCheckResult(**trace["result"])
    claims = trace["claims"]
    if not isinstance(claims, list) or any(not isinstance(c, str) or not c.strip() for c in claims):
        raise ValueError("claims must be a list of non-empty strings")
    evidence = trace.get("evidence", [])
    if not isinstance(evidence, list) or any(
        not isinstance(e, str) or not e.strip() for e in evidence
    ):
        raise ValueError("evidence must be a list of non-empty strings")
    # Evidence is explicit; a path/citation alone does not substantiate arbitrary claims.
    sources = [brief.approach, result.stdout_tail, result.stderr_tail, *evidence]
    decisions = [any(_normalize(c) in _normalize(s) for s in sources) for c in claims]
    message = trace["message"]
    if not isinstance(message, str):
        raise ValueError("message must be a string")
    count = trace["message_tokens"]
    tokenizer = trace["tokenizer"]
    if (
        type(count) is not int
        or count < 0
        or not isinstance(tokenizer, str)
        or not tokenizer.strip()
    ):
        raise ValueError("message_tokens requires a nonnegative integer and tokenizer provenance")
    quality = trace.get("downstream_quality")
    if quality not in ("correct", "incorrect", "unknown"):
        raise ValueError("downstream_quality must be correct, incorrect or unknown")
    return {
        "task_id": brief.task_id,
        "message": message,
        "claims": claims,
        "claim_supported": decisions,
        "sourced_facts": sum(decisions),
        "unsupported_final_guesses": len(decisions) - sum(decisions),
        "message_tokens": count,
        "tokenizer": tokenizer,
        "downstream_quality": quality,
    }


def fixture_traces() -> list[dict[str, Any]]:
    """Controlled examples, not observations or estimates of real performance."""
    result = dict(
        passed=True,
        returncode=0,
        duration_ms=1.0,
        stdout_tail="Tests passed",
        stderr_tail="",
        refusal_reason=None,
    )
    brief = dict(
        where=["repo:src/example.py"],
        approach="Inspect the example",
        acceptance="pytest",
        task_id="fixture-1",
    )
    return [
        dict(
            brief=brief,
            result=result,
            message="Tests passed",
            claims=["Tests passed"],
            evidence=[],
            message_tokens=2,
            tokenizer="fixture whitespace words (proxy)",
            downstream_quality="correct",
        ),
        dict(
            brief={**brief, "task_id": "fixture-2"},
            result=result,
            message="Tests failed",
            claims=["Tests failed"],
            evidence=[],
            message_tokens=2,
            tokenizer="fixture whitespace words (proxy)",
            downstream_quality="incorrect",
        ),
    ]


def scan_saved(paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read JSONL records with an explicit worker-message audit envelope only."""
    traces: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "files_scanned": 0,
        "records_scanned": 0,
        "invalid_json": 0,
        "invalid_audit_records": 0,
        "read_errors": [],
        "eligible_records": 0,
    }
    for path in paths:
        try:
            with path.open(encoding="utf-8") as stream:
                stats["files_scanned"] += 1
                for line in stream:
                    stats["records_scanned"] += 1
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeError):
                        stats["invalid_json"] += 1
                        continue
                    if (
                        not isinstance(record, dict)
                        or record.get("schema") != "worker_message_audit.v1"
                    ):
                        continue
                    try:
                        audited = audit_trace(record)
                    except (KeyError, TypeError, ValueError):
                        stats["invalid_audit_records"] += 1
                        continue
                    audited["source"] = str(path)
                    traces.append(audited)
        except (OSError, UnicodeError) as exc:
            stats["read_errors"].append({"path": str(path), "error": str(exc)})
    stats["eligible_records"] = len(traces)
    return traces, stats


def summarize(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        groups[(trace["tokenizer"], trace["message_tokens"])].append(trace)
    return [
        {
            "tokenizer": tokenizer,
            "message_tokens": budget,
            "trace_count": len(rows),
            "sourced_facts": sum(r["sourced_facts"] for r in rows),
            "unsupported_final_guesses": sum(r["unsupported_final_guesses"] for r in rows),
            "downstream_quality": {
                k: Counter(r["downstream_quality"] for r in rows)[k]
                for k in ("correct", "incorrect", "unknown")
            },
        }
        for (tokenizer, budget), rows in sorted(groups.items())
    ]


def build_receipt(paths: list[Path]) -> dict[str, Any]:
    observed, scan = scan_saved(paths)
    fixtures = [audit_trace(t) for t in fixture_traces()]
    return {
        "schema": "worker_message_evidence_audit.v1",
        "causal_cmr_estimated": False,
        "training_performed": False,
        "rl_performed": False,
        "limitations": [
            "Lexical exact-phrase support is not truth or entailment verification.",
            "Claims and downstream quality must be explicitly annotated.",
            "Equal budgets group exact counts and identical tokenizer provenance; "
            "no causal comparison is implied.",
            "Fixture whitespace counts are proxies, not model tokens.",
        ],
        "saved_trace_scan": scan,
        "observed_traces": observed,
        "observed_equal_budget_summary": summarize(observed),
        "fixture_traces": fixtures,
        "fixture_equal_budget_summary": summarize(fixtures),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    paths = sorted(TRACE_DIR.glob("*.jsonl")) if TRACE_DIR.is_dir() else []
    if JOURNAL.is_file():
        paths.append(JOURNAL)
    receipt = build_receipt(paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
