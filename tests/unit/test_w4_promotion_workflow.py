"""Unit tests for W4 §C.3 Capability Registry Promotion Workflow."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.autopilot import promotion_workflow as pw  # noqa: E402
from src.registry.capability_registry import (  # noqa: E402
    DEFAULT_CAPABILITY_REGISTRY,
    load_capability_registry,
)


def _passing_wiring(
    *,
    hot_swap_features: frozenset[str] = frozenset({"per_role_enable_thinking"}),
    env_params: dict[str, dict[str, str]] | None = None,
    role_restart_knobs: dict[str, Any] | None = None,
    include_ingest_thinking_on: bool = True,
) -> pw.WiringContext:
    descriptors = {
        "frontdoor": [
            {
                "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                "acceleration": {
                    "spec_type": "draft-mtp",
                    "draft_compat": ["qwen3.6-35b-a3b-mtp-q8_0"],
                    "enable_thinking": False,
                    "thinking_control": {
                        "mode": "toggle_off",
                        "source": "chat_template_kwargs.enable_thinking",
                    },
                    "draft_max": 4,
                    "p_split": 0,
                },
            }
        ],
        "coder_escalation": [
            {
                "model_id": "qwen3.8-27b-q8_0",
                "acceleration": {
                    "spec_type": "draft-dflash",
                    "draft_compat": ["qwen3.8-27b-dflash2-q8_0"],
                    "enable_thinking": True,
                    "thinking_control": {
                        "mode": "toggle_on",
                        "source": "chat_template_kwargs.enable_thinking",
                    },
                    "draft_max": 7,
                    "p_split": 0,
                },
            }
        ],
        "architect_critic": [
            {
                "model_id": "qwen3.8-27b-q8_0",
                "acceleration": {
                    "spec_type": "draft-dflash",
                    "draft_compat": ["qwen3.8-27b-dflash2-q8_0"],
                    "enable_thinking": True,
                    "thinking_control": {
                        "mode": "toggle_on",
                        "source": "chat_template_kwargs.enable_thinking",
                    },
                    "draft_max": 7,
                    "p_split": 0,
                },
            }
        ],
    }
    server_mode: dict[str, Any] = {
        "frontdoor": {"compaction_profile": "default"},
        "architect_critic": {"compaction_profile": "default"},
    }
    if include_ingest_thinking_on:
        server_mode["ingest_long_context"] = {
            "chat_template_kwargs": {"enable_thinking": True}
        }
    return pw.WiringContext(
        descriptors_by_role=descriptors,
        model_registry_server_mode=server_mode,
        hot_swap_features=hot_swap_features,
        env_params=(
            env_params
            if env_params is not None
            else {"edit_transaction": {"auto_routing": "ORCHESTRATOR_EDIT_TRANSACTION"}}
        ),
        role_restart_knobs=(
            role_restart_knobs
            if role_restart_knobs is not None
            else {
                "architect_draft_max": {
                    "name": "architect_draft_max",
                    "role": "architect_critic",
                    "registry_path": "server_mode.architect_critic.acceleration.draft_max",
                    "lo": 1,
                    "hi": 8,
                },
                "architect_p_split": {
                    "name": "architect_p_split",
                    "role": "architect_critic",
                    "registry_path": "server_mode.architect_critic.acceleration.p_split",
                    "lo": 0.0,
                    "hi": 1.0,
                },
            }
        ),
        has_hot_swap_applicator=True,
        has_env_restart_applicator=True,
        has_role_restart_applicator=True,
        has_batched_restart_protocol=True,
        known_protocols=frozenset({"P-AB-1", "P-BENCH-4", "P-QUAL-T1"}),
    )


def _synthetic_attestation(
    capability_id: str,
    *,
    restart_class: bool = False,
    protocol_id: str = "P-AB-1",
    **overrides: Any,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema": pw.ATTESTATION_SCHEMA,
        "capability_id": capability_id,
        "receipt_id": f"attest-{capability_id}-001",
        "status": "pass",
        "shadowed": True,
        "synthetic": True,
        "health_gate_passed": True,
        "rollback_verified": True,
        "attested_at": "2026-12-01T16:30:00Z",
        "actor": "test-suite",
        "protocol_id": protocol_id,
    }
    if restart_class:
        receipt.update(
            {
                "smoke_check_passed": True,
                "restored_cleanly": True,
                "exogenous_boundary_journaled": True,
                "affected_roles": ["architect_critic"],
            }
        )
    receipt.update(overrides)
    return receipt


def _write_fixture_registry(tmp_path: Path, capabilities: list[dict[str, Any]]) -> Path:
    path = tmp_path / "capability_registry.yaml"
    doc = {
        "capability_registry_version": 1,
        "schema_status": "scaffold",
        "capabilities": capabilities,
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _operator_ready_edit_routing_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "edit_transaction_auto_routing",
        "kind": "env",
        "surface": "ORCHESTRATOR_EDIT_TRANSACTION",
        "applicator": "env_hotswap",
        "range": {"type": "bool", "values": [True, False]},
        "roles": ["frontdoor", "coder_escalation"],
        "evidence": {
            "measured": "A2 clean-window A/B passed",
            "protocol": "P-AB-1",
            "source": "multi-file-coding-completion-capability.md",
        },
        "risk": "high",
        "actionable_by": "operator",
        "promotion_state": "candidate",
        "kill_condition": "Rollback immediately if any request escapes ORCHESTRATOR_EDIT_ROOT.",
    }
    row.update(overrides)
    return row


def _operator_ready_draft_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "draft_max_p_split",
        "kind": "numeric",
        "surface": "orchestration/model_registry.yaml:server_mode.<role>.draft_max,p_split",
        "applicator": "role_restart",
        "range": {
            "type": "composite",
            "draft_max": {"type": "int", "min": 1, "max": 8},
            "p_split": {"type": "float", "min": 0.0, "max": 1.0},
        },
        "roles": ["architect_critic"],
        "evidence": {
            "measured": "draft_max/p_split sweep validated",
            "protocol": "P-BENCH-4",
            "source": "capability-registry-and-promotion.md",
        },
        "trial_protocol": {
            "class": "batched_restart",
            "min_trials": 5,
            "restore_after_batch": True,
            "boundary_event": "role_restart_boundary",
            "smoke_check": "canned_completion",
            "require_explicit_affected_roles": True,
        },
        "risk": "medium",
        "actionable_by": "operator",
        "promotion_state": "candidate",
        "kill_condition": "Rollback if acceptance drops below 40% or tps regresses >8%.",
    }
    row.update(overrides)
    return row


# ──────────────────────────────────────────────────────────────────────────────
# 1. Real-registry dry-run audit
# ──────────────────────────────────────────────────────────────────────────────


def test_real_registry_dry_run_audit_is_deterministic_and_fail_closed() -> None:
    prod_before = DEFAULT_CAPABILITY_REGISTRY.read_bytes()

    edit_id = "edit_transaction_auto_routing"
    attestations = [_synthetic_attestation(edit_id, protocol_id="CJ-26-A2-V141")]
    report1, rc1 = pw.run_promotion_pass(attestations=attestations)
    report2, rc2 = pw.run_promotion_pass(attestations=attestations)

    assert rc1 == 0
    assert rc2 == 0
    assert json.dumps(report1, sort_keys=True) == json.dumps(report2, sort_keys=True)
    assert report1["schema"] == pw.REPORT_SCHEMA
    assert report1["mode"] == "dry_run"
    assert report1["cohort_ids"] == list(pw.FIRST_COHORT_IDS)
    assert report1["apply_result"] is None

    summary = report1["summary"]
    assert summary["total_evaluated"] == 5
    assert summary["qualified_count"] == 0
    assert summary["already_promoted_count"] == 1
    assert summary["blocked_count"] == 4
    assert summary["promoted_count"] == 0
    assert summary["gate_pass_counts"] == {
        "descriptor_and_applicator_wired": 2,
        "range_validated": 4,
        "kill_condition_written": 5,
        "shadowed_trial_attested": 1,
    }

    rows_by_id = {row["id"]: row for row in report1["rows"]}
    assert set(rows_by_id) == set(pw.FIRST_COHORT_IDS)
    for row in rows_by_id.values():
        assert row["present_in_registry"] is True
        assert row["qualifies_for_promotion"] is False
        if row["id"] == edit_id:
            assert row["status"] == "already_promoted"
            assert row["actionable_by"] == "autopilot"
            assert row["promotion_state"] == "promoted"
            assert row["all_gates_passed"] is True
            assert row["external_gate_cleared"] is True
            continue
        assert row["status"] == "blocked"
        assert row["promotion_state"] == "placeholder"
        assert row["gates"]["shadowed_trial_attested"]["passed"] is False
        assert row["external_gate_cleared"] is False

    moe = rows_by_id["moe_spec_budget"]
    assert moe["roles"] == ["frontdoor"]
    assert moe["gates"]["descriptor_and_applicator_wired"]["passed"] is True
    assert moe["gates"]["range_validated"]["evidence"]["applicator_bounds_checked"][0][
        "applicator_range"
    ] == [8, 128]
    assert rows_by_id["ea_compaction_profiles"]["gates"]["range_validated"]["passed"] is False

    # per_role_enable_thinking validates ingest_long_context exclusion
    thinking_ev = rows_by_id["per_role_enable_thinking"]["gates"]["descriptor_and_applicator_wired"]["evidence"]
    assert thinking_ev["ingest_long_context_protected"] is True

    draft_row = rows_by_id["draft_max_p_split"]
    assert draft_row["roles"] == ["frontdoor"]
    assert draft_row["gates"]["range_validated"]["passed"] is True
    assert draft_row["gates"]["descriptor_and_applicator_wired"]["reasons"] == [
        "draft_p_split requires an active draft-tree launch on frontdoor"
    ]

    assert DEFAULT_CAPABILITY_REGISTRY.read_bytes() == prod_before


# ──────────────────────────────────────────────────────────────────────────────
# 2. All 4 gate failure modes (fail-closed)
# ──────────────────────────────────────────────────────────────────────────────


def test_gate1_descriptor_and_applicator_wired_failures(tmp_path: Path) -> None:
    # 2a. env_hotswap missing ENV_PARAMS target fails closed
    reg_path = _write_fixture_registry(tmp_path, [_operator_ready_edit_routing_row()])
    wiring_no_env = _passing_wiring(env_params={})
    attest = [_synthetic_attestation("edit_transaction_auto_routing")]

    report, _ = pw.run_promotion_pass(
        registry_path=reg_path,
        capability_ids=["edit_transaction_auto_routing"],
        wiring=wiring_no_env,
        attestations=attest,
    )
    row = report["rows"][0]
    assert row["gates"]["descriptor_and_applicator_wired"]["passed"] is False
    assert row["gates"]["range_validated"]["passed"] is True
    assert row["gates"]["kill_condition_written"]["passed"] is True
    assert row["gates"]["shadowed_trial_attested"]["passed"] is True
    assert row["qualifies_for_promotion"] is False

    # 2b. per_role_enable_thinking touching ingest_long_context is rejected fail-closed
    thinking_row = {
        "id": "per_role_enable_thinking",
        "kind": "prompt",
        "surface": "chat_template_kwargs.enable_thinking",
        "applicator": "config_post",
        "range": {"type": "bool", "values": [True, False]},
        "roles": ["frontdoor", "ingest_long_context"],
        "evidence": {
            "measured": "+33pp accuracy",
            "protocol": "P-AB-1",
            "source": "model_registry.yaml",
        },
        "risk": "low",
        "actionable_by": "operator",
        "promotion_state": "candidate",
        "kill_condition": "Rollback if suite accuracy drops >5pp.",
    }
    reg_thinking = _write_fixture_registry(tmp_path, [thinking_row])
    report_think, _ = pw.run_promotion_pass(
        registry_path=reg_thinking,
        capability_ids=["per_role_enable_thinking"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("per_role_enable_thinking")],
    )
    gate1 = report_think["rows"][0]["gates"]["descriptor_and_applicator_wired"]
    assert gate1["passed"] is False
    assert any("ingest_long_context" in r for r in gate1["reasons"])


def test_gate2_range_validated_failures(tmp_path: Path) -> None:
    # 2a. Placeholder protocol "none" fails closed
    row_no_proto = _operator_ready_draft_row(
        evidence={
            "measured": "unvalidated",
            "protocol": "none",
            "source": "capability-registry-and-promotion.md",
        }
    )
    reg1 = _write_fixture_registry(tmp_path, [row_no_proto])
    rep1, _ = pw.run_promotion_pass(
        registry_path=reg1,
        capability_ids=["draft_max_p_split"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("draft_max_p_split", restart_class=True, protocol_id="P-BENCH-4")],
    )
    assert rep1["rows"][0]["gates"]["range_validated"]["passed"] is False
    assert rep1["rows"][0]["qualifies_for_promotion"] is False

    # 2b. Range exceeding applicator bound (draft_max max=64 > hi=8) fails closed
    row_bad_bound = _operator_ready_draft_row(
        range={
            "type": "composite",
            "draft_max": {"type": "int", "min": 1, "max": 64},
            "p_split": {"type": "float", "min": 0.0, "max": 1.0},
        }
    )
    reg2 = _write_fixture_registry(tmp_path, [row_bad_bound])
    rep2, _ = pw.run_promotion_pass(
        registry_path=reg2,
        capability_ids=["draft_max_p_split"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("draft_max_p_split", restart_class=True, protocol_id="P-BENCH-4")],
    )
    g2 = rep2["rows"][0]["gates"]["range_validated"]
    assert g2["passed"] is False
    assert any("exceeds applicator bound" in r for r in g2["reasons"])

    # 2c. Inverted numeric range (min > max) fails closed
    row_inverted = _operator_ready_draft_row(
        range={
            "type": "composite",
            "draft_max": {"type": "int", "min": 6, "max": 2},
            "p_split": {"type": "float", "min": 0.0, "max": 1.0},
        }
    )
    reg3 = _write_fixture_registry(tmp_path, [row_inverted])
    rep3, _ = pw.run_promotion_pass(
        registry_path=reg3,
        capability_ids=["draft_max_p_split"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("draft_max_p_split", restart_class=True, protocol_id="P-BENCH-4")],
    )
    assert rep3["rows"][0]["gates"]["range_validated"]["passed"] is False


def test_gate3_kill_condition_written_failures(tmp_path: Path) -> None:
    for bad_kc in (None, "", "   ", "TBD", "none"):
        row = _operator_ready_edit_routing_row(kill_condition=bad_kc)
        reg = _write_fixture_registry(tmp_path, [row])
        rep, _ = pw.run_promotion_pass(
            registry_path=reg,
            capability_ids=["edit_transaction_auto_routing"],
            wiring=_passing_wiring(),
            attestations=[_synthetic_attestation("edit_transaction_auto_routing")],
        )
        assert rep["rows"][0]["gates"]["kill_condition_written"]["passed"] is False
        assert rep["rows"][0]["qualifies_for_promotion"] is False


def test_gate4_shadowed_trial_attested_failures(tmp_path: Path) -> None:
    reg = _write_fixture_registry(
        tmp_path,
        [_operator_ready_edit_routing_row(), _operator_ready_draft_row()],
    )
    wiring = _passing_wiring()

    # 4a. Missing attestation never fabricates one
    rep_none, _ = pw.run_promotion_pass(
        registry_path=reg,
        capability_ids=["edit_transaction_auto_routing"],
        wiring=wiring,
        attestations=None,
    )
    assert rep_none["rows"][0]["gates"]["shadowed_trial_attested"]["passed"] is False

    # 4b. Failing status / shadowed=False / rollback_verified=False fail closed
    for bad_fields in (
        {"status": "fail"},
        {"shadowed": False},
        {"health_gate_passed": False},
        {"rollback_verified": False},
        {"protocol_id": "P-OTHER"},
    ):
        rep_bad, _ = pw.run_promotion_pass(
            registry_path=reg,
            capability_ids=["edit_transaction_auto_routing"],
            wiring=wiring,
            attestations=[_synthetic_attestation("edit_transaction_auto_routing", **bad_fields)],
        )
        assert rep_bad["rows"][0]["gates"]["shadowed_trial_attested"]["passed"] is False
        assert rep_bad["rows"][0]["qualifies_for_promotion"] is False

    # 4c. Restart-class row requires smoke_check_passed, restored_cleanly, exogenous_boundary_journaled, affected_roles
    rep_restart_incomplete, _ = pw.run_promotion_pass(
        registry_path=reg,
        capability_ids=["draft_max_p_split"],
        wiring=wiring,
        attestations=[_synthetic_attestation("draft_max_p_split", restart_class=False, protocol_id="P-BENCH-4")],
    )
    g4 = rep_restart_incomplete["rows"][0]["gates"]["shadowed_trial_attested"]
    assert g4["passed"] is False
    assert any("smoke_check_passed" in r for r in g4["reasons"])


# ──────────────────────────────────────────────────────────────────────────────
# 3. Passing synthetic attestation flips operator -> autopilot (--apply --out)
# ──────────────────────────────────────────────────────────────────────────────


def test_apply_with_passing_synthetic_attestation_flips_operator_to_autopilot(
    tmp_path: Path,
) -> None:
    gated_row = _operator_ready_draft_row(
        id="moe_spec_budget",
        kind="env",
        surface="LLAMA_ARG_MOE_SPEC_BUDGET",
        range={"type": "int", "min": 0, "max": 128},
        roles=["frontdoor"],
        actionable_by="gated:evidence-plane-ledger.md Phase 1",
        promotion_state="placeholder",
    )
    source_reg = _write_fixture_registry(
        tmp_path,
        [_operator_ready_edit_routing_row(), _operator_ready_draft_row(), gated_row],
    )
    source_bytes_before = source_reg.read_bytes()
    out_reg = tmp_path / "promoted" / "capability_registry.yaml"
    attest_file = tmp_path / "attestations.json"
    attest_file.write_text(
        json.dumps(
            {
                "receipts": [
                    _synthetic_attestation("edit_transaction_auto_routing", protocol_id="P-AB-1"),
                    _synthetic_attestation("draft_max_p_split", restart_class=True, protocol_id="P-BENCH-4"),
                ]
            }
        ),
        encoding="utf-8",
    )

    report, rc = pw.run_promotion_pass(
        registry_path=source_reg,
        capability_ids=["edit_transaction_auto_routing", "draft_max_p_split", "moe_spec_budget"],
        wiring=_passing_wiring(),
        attestations=attest_file,
        apply=True,
        out_path=out_reg,
    )

    assert rc == 0
    assert source_reg.read_bytes() == source_bytes_before
    assert out_reg.exists()
    assert report["summary"]["qualified_count"] == 2
    assert report["summary"]["promoted_count"] == 2
    assert report["apply_result"]["status"] == "applied"
    assert report["apply_result"]["promoted_ids"] == [
        "edit_transaction_auto_routing",
        "draft_max_p_split",
    ]

    promoted_caps = {cap["id"]: cap for cap in load_capability_registry(out_reg)}
    assert promoted_caps["edit_transaction_auto_routing"]["actionable_by"] == "autopilot"
    assert promoted_caps["edit_transaction_auto_routing"]["promotion_state"] == "promoted"
    assert promoted_caps["draft_max_p_split"]["actionable_by"] == "autopilot"
    assert promoted_caps["draft_max_p_split"]["promotion_state"] == "promoted"
    # External gate still blocks gated row from flipping
    assert promoted_caps["moe_spec_budget"]["actionable_by"] == "gated:evidence-plane-ledger.md Phase 1"
    assert promoted_caps["moe_spec_budget"]["promotion_state"] == "placeholder"


def test_apply_refuses_production_in_place_and_rejects_synthetic_for_production(
    tmp_path: Path,
) -> None:
    prod_before = DEFAULT_CAPABILITY_REGISTRY.read_bytes()

    # Without --yes-modify-production: refused immediately
    rep_refused, rc_refused = pw.run_promotion_pass(apply=True)
    assert rc_refused == 2
    assert rep_refused["apply_result"]["status"] == "refused"
    assert DEFAULT_CAPABILITY_REGISTRY.read_bytes() == prod_before

    # Even with allow_production_write=True, synthetic attestation cannot satisfy production gate
    rep_synth, rc_synth = pw.run_promotion_pass(
        capability_ids=["edit_transaction_auto_routing"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("edit_transaction_auto_routing")],
        apply=True,
        allow_production_write=True,
    )
    assert rc_synth == 0
    assert rep_synth["rows"][0]["gates"]["shadowed_trial_attested"]["passed"] is False
    assert rep_synth["apply_result"]["promoted_ids"] == []
    assert DEFAULT_CAPABILITY_REGISTRY.read_bytes() == prod_before


# ──────────────────────────────────────────────────────────────────────────────
# 4. Atomic rollback on validation failure
# ──────────────────────────────────────────────────────────────────────────────


def test_apply_atomic_rollback_on_validation_failure(tmp_path: Path) -> None:
    source_reg = _write_fixture_registry(tmp_path, [_operator_ready_edit_routing_row()])
    out_reg = tmp_path / "target_registry.yaml"
    prior_doc = copy.deepcopy(yaml.safe_load(source_reg.read_text(encoding="utf-8")))
    prior_doc["gating_note"] = "prior sentinel bytes"
    out_reg.write_text(yaml.safe_dump(prior_doc, sort_keys=False), encoding="utf-8")
    prior_bytes = out_reg.read_bytes()

    def failing_validator(_path: Path) -> None:
        raise ValueError("simulated post-write compile failure")

    report, rc = pw.run_promotion_pass(
        registry_path=source_reg,
        capability_ids=["edit_transaction_auto_routing"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("edit_transaction_auto_routing")],
        apply=True,
        out_path=out_reg,
        post_write_validator=failing_validator,
    )

    assert rc == 1
    assert report["apply_result"]["status"] == "rolled_back"
    assert report["apply_result"]["rollback_performed"] is True
    assert report["apply_result"]["promoted_ids"] == []
    assert out_reg.read_bytes() == prior_bytes

    # New target path that did not previously exist is cleaned up on rollback
    brand_new_out = tmp_path / "brand_new_registry.yaml"
    report2, rc2 = pw.run_promotion_pass(
        registry_path=source_reg,
        capability_ids=["edit_transaction_auto_routing"],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation("edit_transaction_auto_routing")],
        apply=True,
        out_path=brand_new_out,
        post_write_validator=failing_validator,
    )
    assert rc2 == 1
    assert report2["apply_result"]["status"] == "rolled_back"
    assert report2["apply_result"]["rollback_performed"] is True
    assert not brand_new_out.exists()


# ──────────────────────────────────────────────────────────────────────────────
# 5. Idempotency & 6. Audit log emission + CLI
# ──────────────────────────────────────────────────────────────────────────────


def test_apply_idempotency_and_audit_log_emission(tmp_path: Path) -> None:
    source_reg = _write_fixture_registry(tmp_path, [_operator_ready_edit_routing_row()])
    out_reg = tmp_path / "out_registry.yaml"
    audit_log = tmp_path / "logs" / "w4_promotion_audit.jsonl"
    attestations = [_synthetic_attestation("edit_transaction_auto_routing")]
    wiring = _passing_wiring()

    # First apply flips operator -> autopilot
    rep1, rc1 = pw.run_promotion_pass(
        registry_path=source_reg,
        capability_ids=["edit_transaction_auto_routing"],
        wiring=wiring,
        attestations=attestations,
        apply=True,
        out_path=out_reg,
        audit_log_path=audit_log,
        audit_timestamp_utc="2026-12-01T17:00:00Z",
    )
    assert rc1 == 0
    assert rep1["apply_result"]["promoted_ids"] == ["edit_transaction_auto_routing"]
    bytes_after_first = out_reg.read_bytes()

    # Second apply against already-promoted registry is an idempotent no-op
    rep2, rc2 = pw.run_promotion_pass(
        registry_path=out_reg,
        capability_ids=["edit_transaction_auto_routing"],
        wiring=wiring,
        attestations=attestations,
        apply=True,
        out_path=out_reg,
        audit_log_path=audit_log,
        audit_timestamp_utc="2026-12-01T17:05:00Z",
    )
    assert rc2 == 0
    assert out_reg.read_bytes() == bytes_after_first
    assert rep2["summary"]["already_promoted_count"] == 1
    assert rep2["summary"]["qualified_count"] == 0
    assert rep2["summary"]["promoted_count"] == 0
    assert rep2["rows"][0]["status"] == "already_promoted"
    assert rep2["apply_result"]["status"] == "no_changes"
    assert rep2["apply_result"]["file_written"] is False

    # Audit log contains both JSONL records with expected schemas
    lines = audit_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1, rec2 = json.loads(lines[0]), json.loads(lines[1])
    assert rec1["schema"] == pw.AUDIT_LOG_SCHEMA
    assert rec1["promoted_ids"] == ["edit_transaction_auto_routing"]
    assert rec1["rows"][0]["actionable_by_before"] == "operator"
    assert rec1["rows"][0]["actionable_by_after"] == "autopilot"
    assert rec2["already_promoted_ids"] == ["edit_transaction_auto_routing"]
    assert rec2["promoted_ids"] == []


def test_operator_external_gate_blocks_promotion_with_all_four_gates_passed(tmp_path: Path) -> None:
    capability = _operator_ready_edit_routing_row(
        external_gate="A2 clean-window A/B and scoped-root attestation",
    )
    report, rc = pw.run_promotion_pass(
        registry_path=_write_fixture_registry(tmp_path, [capability]),
        capability_ids=[capability["id"]],
        wiring=_passing_wiring(),
        attestations=[_synthetic_attestation(capability["id"])],
    )
    assert rc == 0
    row = report["rows"][0]
    assert row["all_gates_passed"] is True
    assert row["external_gate_cleared"] is False
    assert row["qualifies_for_promotion"] is False


def test_cli_dry_run_report_out_and_missing_attestation_fail(tmp_path: Path) -> None:
    report_out = tmp_path / "report.json"
    audit_log = tmp_path / "audit.jsonl"

    rc = pw.main(
        [
            "--dry-run",
            "--report-out",
            str(report_out),
            "--audit-log",
            str(audit_log),
        ]
    )
    assert rc == 0
    payload = json.loads(report_out.read_text(encoding="utf-8"))
    assert payload["schema"] == pw.REPORT_SCHEMA
    assert payload["summary"]["total_evaluated"] == 5
    assert audit_log.exists()

    rc_missing = pw.main(["--attestations", str(tmp_path / "does_not_exist.json")])
    assert rc_missing == 2
