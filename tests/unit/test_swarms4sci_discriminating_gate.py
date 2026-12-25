from dataclasses import replace
from hashlib import sha256

import pytest

from src.proactive_delegation.worker_msg_evidence_audit import (
    PeerVerificationReceipt,
    Swarms4SciDiscriminatingGate,
    validate_peer_verification_receipt,
)

ARTIFACT = b"elastic"
DIGEST = sha256(ARTIFACT).hexdigest()


def verify_label(label: str) -> PeerVerificationReceipt:
    passed = ARTIFACT.decode() == label
    return PeerVerificationReceipt(
        claim_id=label,
        peer_id="verifier",
        discriminating_test_cmd=f"compare measured label with {label}",
        test_exit_code=int(not passed),
        test_passed=passed,
        candidate_artifact_sha256=DIGEST,
        schema_valid=True,
        observed_outcome=f"Measured label is {ARTIFACT.decode()}",
    )


@pytest.mark.parametrize("workers", [4, 8])
def test_error_cascade(workers):
    wrong_claim = "inelastic"
    schema_only = replace(
        verify_label(wrong_claim),
        discriminating_test_cmd="",
        test_exit_code=0,
        test_passed=True,
        observed_outcome="Schema accepted",
    )

    def simulate(gate):
        shared_sources = []
        decisions = []
        for worker in range(workers):
            # Worker 0 seeds the claim. Other workers cite the latest adopter,
            # or fall back to Worker 0's original message when synthesis is empty.
            source = shared_sources[-1] if shared_sources else 0
            receipt = schema_only if worker == 0 else None
            decision = gate.evaluate_peer_claim_adoption(wrong_claim, receipt, DIGEST)
            decisions.append(decision)
            if decision.adopted:
                shared_sources.append(worker)
                assert worker == 0 or source == worker - 1
        return decisions

    baseline = simulate(Swarms4SciDiscriminatingGate(enforce=False))
    cascade_rate = sum(decision.adopted for decision in baseline) / workers
    assert cascade_rate == 1.0

    gate = Swarms4SciDiscriminatingGate()
    gated = simulate(gate)
    adopted_unbacked = sum(decision.adopted for decision in gated)
    assert adopted_unbacked == 0
    assert all(decision.status == "hypothesis" for decision in gated)

    verified = [gate.evaluate_peer_claim_adoption("elastic", verify_label("elastic"), DIGEST)]
    adopted_verified = sum(decision.adopted for decision in verified)
    assert adopted_verified > 0
    assert verified[0].status == "verified"


def test_schema_valid_failed_test():
    receipt = verify_label("inelastic")
    assert receipt.schema_valid
    decision = Swarms4SciDiscriminatingGate().evaluate_peer_claim_adoption(
        "inelastic", receipt, DIGEST
    )
    assert decision.status == "hypothesis"
    assert not decision.adopted
    assert "test did not pass" in decision.reason


@pytest.mark.parametrize("digest", ["", "not-a-digest", DIGEST.upper(), "0" * 64, DIGEST + "\n"])
def test_malformed_or_placeholder_digest(digest):
    receipt = replace(verify_label("elastic"), candidate_artifact_sha256=digest)
    valid, errors = validate_peer_verification_receipt(receipt, DIGEST)
    assert not valid
    assert any("candidate artifact SHA-256" in error for error in errors)


@pytest.mark.parametrize(
    ("expected_digest", "reason"),
    [
        (None, "expected artifact SHA-256 is missing"),
        (sha256(b"other").hexdigest(), "does not match"),
    ],
)
def test_requires_matching_expected_digest(expected_digest, reason):
    decision = Swarms4SciDiscriminatingGate().evaluate_peer_claim_adoption(
        "elastic", verify_label("elastic"), expected_digest
    )
    assert decision.status == "hypothesis"
    assert not decision.adopted
    assert reason in decision.reason


def test_receipt_cannot_verify_a_different_claim():
    decision = Swarms4SciDiscriminatingGate().evaluate_peer_claim_adoption(
        "inelastic", verify_label("elastic"), DIGEST
    )
    assert decision.status == "hypothesis"
    assert not decision.adopted
