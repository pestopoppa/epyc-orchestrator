"""Unit tests for BEP-2 & DCP-6-AP offline policy, sandbox, replay, and attestation gates."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.autopilot.bep2_dcp6_gates import (
    SCHEMA_VERSION,
    AttestationError,
    InvalidInputError,
    SandboxIsolationError,
    audit_bep2_dcp6_repo_state,
    build_abba_sequence,
    check_json_hygiene,
    compute_bep1c_rates,
    evaluate_bep2_ab_gate,
    evaluate_bep5_patchset_policy,
    evaluate_dcp6_ab_gate,
    evaluate_dcp6_bundle_replay,
    evaluate_dcp6_deploy_attestation,
    main,
    run_bep2_offline_replay,
    run_self_test,
    validate_bep2_arm_config,
    validate_bep2_sandbox_path,
    validate_repl_code_write_policy,
)
from src.batch_edit import EditOperation, FilePatch, Hunk, PatchSet, sha256_text
from src.batch_edit_review import ReviewFailure


def _assert_hygiene_clean(payload: object) -> None:
    violations = check_json_hygiene(payload)
    assert violations == [], f"Unexpected JSON hygiene violations: {violations}"


def _make_clean_attestation(*, api_sha: str = "54ce3d81e577") -> dict:
    return {
        "api_git_sha": api_sha,
        "kernel_store": {
            "status": "pass",
            "backends_declared": 2,
            "backends_resolved": 2,
            "backends_linkage_proven": 2,
            "custody_verified": 2,
            "custody_unattested": 0,
            "resolved_paths": {
                "cpu": "/mnt/raid0/llm/kernels/builds/cpu-20260921-ffc1bac82/bin",
                "gpu": "/mnt/raid0/llm/kernels/builds/gpu-20260921-ffc1bac82/bin",
            },
            "digests": {
                "cpu": "a" * 64,
                "gpu": "b" * 64,
            },
        },
        "ggml_linkage": {
            "exit_code": 0,
            "ggml_libs_inspected": 4,
            "libggml_base_seen": 1,
            "outside_tree_count": 0,
        },
        "feature_flags": {
            "min_workers": 6,
            "workers_seen": 6,
            "errors": {},
            "heterogeneous": {},
            "intent_diffs": [],
            "env_diffs": [],
            "dcp_pre_assembly": False,
        },
        "eval_instrument": {
            "missing_files": [],
            "missing_tool_sentinel_env": [],
        },
        "host_quiet": {
            "host_quiet_confirmed": True,
            "autopilot_running": False,
            "concurrent_inference_count": 0,
        },
        "drift": {"stale_or_error": []},
    }


def _make_bep2_rows(
    *,
    off_lat: float = 10.0,
    on_lat: float = 8.5,
    off_pass: list[bool] | None = None,
    on_pass: list[bool] | None = None,
    on_states: dict[str, int] | None = None,
) -> list[dict]:
    off_q = off_pass if off_pass is not None else [True] * 5
    on_q = on_pass if on_pass is not None else [True] * 5
    states = on_states if on_states is not None else {"applied": 1}
    rows: list[dict] = []
    for idx, qp in enumerate(off_q):
        rows.append(
            {
                "arm": "off",
                "block": idx,
                "latency_s": off_lat,
                "quality_pass": qp,
                "turns": 4,
            }
        )
    for idx, qp in enumerate(on_q):
        rows.append(
            {
                "arm": "on",
                "block": idx,
                "latency_s": on_lat,
                "quality_pass": qp,
                "turns": 1,
                "batch_edit_states": dict(states) if idx == 0 else {},
            }
        )
    return rows


def _make_dcp6_rows(
    *,
    n: int = 3,
    off_lat: float = 20.0,
    on_lat: float = 17.5,
    top_up_observable: bool = True,
    quality_scored: bool = True,
    on_quality_pass: bool = True,
    on_deleg_tokens: int = 120,
    off_deleg_tokens: int = 150,
    on_deleg_success: bool = True,
) -> list[dict]:
    rows: list[dict] = []
    for _ in range(n):
        rows.append(
            {
                "arm": "off",
                "summary": {
                    "status": 200,
                    "elapsed_s": off_lat,
                    "tokens_used": 1000,
                    "tokens_generated": 300,
                    "delegation_event_tokens": off_deleg_tokens,
                    "dcp_seed_status": "disabled",
                    "reactive_search_read_calls": 4,
                    "top_up_observable": top_up_observable,
                    "top_up_count": 1 if top_up_observable else None,
                    "quality_score": 1.0 if quality_scored else None,
                    "quality_pass": True if quality_scored else None,
                    "delegation_success": True,
                },
            }
        )
        rows.append(
            {
                "arm": "on",
                "summary": {
                    "status": 200,
                    "elapsed_s": on_lat,
                    "tokens_used": 950,
                    "tokens_generated": 260,
                    "delegation_event_tokens": on_deleg_tokens,
                    "dcp_seed_status": "succeeded",
                    "dcp_assembly_ms": 11.25,
                    "dcp_render_ms": 2.75,
                    "dcp_total_ms": 14.0,
                    "dcp_seed_tokens": 320,
                    "reactive_search_read_calls": 1,
                    "top_up_observable": top_up_observable,
                    "top_up_count": 0 if top_up_observable else None,
                    "quality_score": (1.0 if on_quality_pass else 0.0) if quality_scored else None,
                    "quality_pass": on_quality_pass if quality_scored else None,
                    "delegation_success": on_deleg_success,
                },
            }
        )
    return rows


# ---------------------------------------------------------------------------
# BEP-2 Policy, Sandbox Isolation & Replay Tests
# ---------------------------------------------------------------------------


def test_abba_sequence_and_invalid_reps() -> None:
    assert build_abba_sequence(1) == ["off", "on"]
    assert build_abba_sequence(2) == ["off", "on", "on", "off"]
    for bad in (0, -1, True, "2"):
        with pytest.raises(InvalidInputError):
            build_abba_sequence(bad)  # type: ignore[arg-type]


def test_bep2_arm_config_positive_and_negative_controls(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    scratch = tmp_path / "scratch"
    repo.mkdir()
    scratch.mkdir()

    ok_on = validate_bep2_arm_config(
        batch_edit_mode=True,
        interleaved_edit_rider=False,
        mode="real",
        mock_mode=False,
        real_mode=True,
        force_mode="repl",
        host_quiet_confirmed=True,
        autopilot_running=False,
        edit_root=scratch,
        repo_root=repo,
        turn_trace_enabled=True,
        pythondontwritebytecode=True,
        orch_head_before="54ce3d81",
        orch_head_after="54ce3d81",
    )
    assert ok_on["passed"] is True
    assert ok_on["arm"] == "on"

    ok_stub_off = validate_bep2_arm_config(
        batch_edit_mode=False,
        interleaved_edit_rider=True,
        mode="stub",
        mock_mode=True,
        real_mode=False,
        force_mode="repl",
    )
    assert ok_stub_off["passed"] is True
    assert ok_stub_off["arm"] == "off"

    # Negative controls: mutual exclusion, direct mode, mock_mode=True in real, checkout mutation
    bad = validate_bep2_arm_config(
        batch_edit_mode=True,
        interleaved_edit_rider=True,
        mode="real",
        mock_mode=True,
        real_mode=False,
        force_mode="direct",
        host_quiet_confirmed=False,
        autopilot_running=True,
        edit_root=repo,
        repo_root=repo,
        turn_trace_enabled=False,
        pythondontwritebytecode=False,
        orch_head_before="abc1234",
        orch_head_after="def5678",
    )
    assert bad["passed"] is False
    for blocker in (
        "arm_flags_not_mutually_exclusive",
        "force_mode_must_be_repl_got:direct",
        "real_mode_requires_mock_false_and_real_true",
        "missing_host_quiet_confirmed",
        "autopilot_running_conflict",
        "edit_root_equals_repo_root",
        "missing_bep_turn_trace",
        "missing_pythondontwritebytecode",
        "orchestrator_checkout_mutated_or_unknown",
    ):
        assert blocker in bad["blockers"]

    with pytest.raises(InvalidInputError):
        validate_bep2_arm_config(
            batch_edit_mode=True,
            interleaved_edit_rider=False,
            mode="invalid",
            mock_mode=False,
            real_mode=True,
            force_mode="repl",
        )


def test_bep2_sandbox_path_and_symlink_escape(tmp_path: Path) -> None:
    edit_root = tmp_path / "edit_root"
    outside = tmp_path / "outside"
    edit_root.mkdir()
    outside.mkdir()
    (edit_root / "src").mkdir()
    (edit_root / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (edit_root / "link_out").symlink_to(outside)

    assert validate_bep2_sandbox_path("src/ok.py", edit_root)["allowed"] is True
    assert (
        validate_bep2_sandbox_path("src/ok.py", edit_root, allowed_prefixes=["src"])["allowed"]
        is True
    )
    assert (
        validate_bep2_sandbox_path("tests/t.py", edit_root, allowed_prefixes=["src"])["allowed"]
        is False
    )
    assert validate_bep2_sandbox_path("../outside/evil.py", edit_root)["allowed"] is False
    assert validate_bep2_sandbox_path("/etc/passwd", edit_root)["allowed"] is False
    assert validate_bep2_sandbox_path("link_out/evil.py", edit_root)["allowed"] is False
    assert validate_bep2_sandbox_path("a\\b.py", edit_root)["allowed"] is False
    assert validate_bep2_sandbox_path("", edit_root)["allowed"] is False


def test_repl_code_write_policy_ast_guards() -> None:
    assert validate_repl_code_write_policy('file_write_safe("a.py", "X = 1\\n")')["allowed"] is True

    open_res = validate_repl_code_write_policy('open("a.py", "w").write("X = 1\\n")')
    assert open_res["allowed"] is False
    assert "forbidden_open_call" in open_res["violations"]

    collision_res = validate_repl_code_write_policy(
        'file_write_safe("a.py", "X = 1\\n")\nFINAL("done")'
    )
    assert collision_res["allowed"] is False
    assert "file_write_safe_and_final_same_turn" in collision_res["violations"]

    assert validate_repl_code_write_policy("def broken(:")["allowed"] is False
    assert validate_repl_code_write_policy("")["allowed"] is False


def test_bep5_patchset_policy_controls(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    orig = "def f():\n    return 1\n"
    (tmp_path / "src" / "a.py").write_text(orig, encoding="utf-8")
    (tmp_path / "src" / "b.py").write_text("x = 1\n", encoding="utf-8")
    sha_a = sha256_text(orig)
    sha_b = sha256_text("x = 1\n")

    # 1. Out-of-scope rejected before staging
    ps_oos = PatchSet(
        files=[
            FilePatch(
                path="scripts/bad.py",
                operation=EditOperation.CREATE,
                new_content="y = 1\n",
            )
        ]
    )
    r_oos = evaluate_bep5_patchset_policy(
        ps_oos,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda _p, _d: True,
        whole_repo_verify=lambda _sb: True,
    )
    assert r_oos["promotable"] is False
    assert ReviewFailure.OUT_OF_SCOPE in r_oos["failure_types"]

    # 2. Stale base hash rejected without rebasing
    ps_stale = PatchSet(
        files=[
            FilePatch(
                path="src/a.py",
                operation=EditOperation.MODIFY,
                base_content_sha256="0" * 64,
                hunks=[Hunk(start_line=2, end_line=2, replacement="    return 2\n")],
            )
        ]
    )
    r_stale = evaluate_bep5_patchset_policy(
        ps_stale,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda _p, _d: True,
        whole_repo_verify=lambda _sb: True,
    )
    assert r_stale["promotable"] is False
    assert r_stale["files"][0]["reason"] == "stale_base"

    # 3. Under-evidenced omitted_context_paths blocked
    ps_under = PatchSet(
        files=[
            FilePatch(
                path="src/a.py",
                operation=EditOperation.MODIFY,
                base_content_sha256=sha_a,
                hunks=[Hunk(start_line=2, end_line=2, replacement="    return 2\n")],
            )
        ],
        omitted_context_paths=["src/a.py"],
    )
    r_under = evaluate_bep5_patchset_policy(
        ps_under,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda _p, _d: True,
        whole_repo_verify=lambda _sb: True,
    )
    assert r_under["promotable"] is False
    assert r_under["files"][0]["reason"] == "under_evidenced"

    # 4. No decide -> fail closed
    ps_valid = PatchSet(
        files=[
            FilePatch(
                path="src/a.py",
                operation=EditOperation.MODIFY,
                base_content_sha256=sha_a,
                hunks=[Hunk(start_line=2, end_line=2, replacement="    return 2\n")],
            ),
            FilePatch(
                path="src/b.py",
                operation=EditOperation.MODIFY,
                base_content_sha256=sha_b,
                hunks=[Hunk(start_line=1, end_line=1, replacement="x = 2\n")],
                depends_on=["src/a.py"],
            ),
        ]
    )
    r_nodecide = evaluate_bep5_patchset_policy(
        ps_valid,
        tmp_path,
        allowed_prefixes=["src"],
        decide=None,
        whole_repo_verify=lambda _sb: True,
    )
    assert r_nodecide["promotable"] is False
    assert r_nodecide["accepted_count"] == 0

    # 5. Dependency rejection cascade when src/a.py is rejected
    r_dep = evaluate_bep5_patchset_policy(
        ps_valid,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda p, _d: p != "src/a.py",
        whole_repo_verify=lambda _sb: True,
    )
    assert r_dep["promotable"] is False
    assert r_dep["files"][1]["reason"] == ReviewFailure.DEPENDENCY_REJECTED

    # 6. Missing whole_repo_verify -> not promotable
    r_unver = evaluate_bep5_patchset_policy(
        ps_valid,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda _p, _d: True,
        whole_repo_verify=None,
    )
    assert r_unver["promotable"] is False
    assert ReviewFailure.WHOLE_REPO_UNVERIFIED in r_unver["failure_types"]

    # 7. Failing whole_repo_verify -> rejects all accepted
    r_wfail = evaluate_bep5_patchset_policy(
        ps_valid,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda _p, _d: True,
        whole_repo_verify=lambda _sb: False,
    )
    assert r_wfail["promotable"] is False
    assert r_wfail["accepted_count"] == 0

    # 8. Passing all checks -> promotable, live files untouched
    r_ok = evaluate_bep5_patchset_policy(
        ps_valid,
        tmp_path,
        allowed_prefixes=["src"],
        decide=lambda _p, _d: True,
        whole_repo_verify=lambda _sb: True,
    )
    assert r_ok["promotable"] is True
    assert r_ok["accepted_count"] == 2
    assert (tmp_path / "src" / "a.py").read_text(encoding="utf-8") == orig
    _assert_hygiene_clean(r_ok)


def test_bep2_offline_replay_real_corpus_and_negatives() -> None:
    res = run_bep2_offline_replay()
    assert res["tasks_total"] == 5
    assert res["tasks_passed"] == 5
    assert res["verification_pass_rate"] == 1.0
    assert res["patch_parse_failure_rate"] == 0.0
    assert res["apply_failure_rate"] == 0.0
    assert res["timing_ms"]["total_apply_ms"] > 0.0
    _assert_hygiene_clean(res)

    # Negative: missing solution & failing verifier
    neg = run_bep2_offline_replay(
        tasks=[
            {"id": "t_missing", "files": {"a.py": "x = 1\n"}, "verifier_cmd": "true"},
            {"id": "t_fail", "files": {"a.py": "x = 1\n"}, "verifier_cmd": "false"},
        ],
        solutions_by_id={"t_fail": {"id": "t_fail", "write": {"a.py": "x = 2\n"}, "delete": []}},
        verify_fn=lambda _root, _cmd: False,
    )
    assert neg["tasks_passed"] == 0
    assert neg["patch_parse_failure_rate"] == 0.5
    assert neg["apply_failure_rate"] == 1.0

    # Negative: unsafe task path traversal
    with pytest.raises(SandboxIsolationError):
        run_bep2_offline_replay(
            tasks=[{"id": "t_bad", "files": {"../leak.py": "x = 1\n"}, "verifier_cmd": "true"}],
            solutions_by_id={"t_bad": {"id": "t_bad", "write": {}, "delete": []}},
        )


def test_bep1c_rates_and_bep2_ab_gate_boundaries() -> None:
    rates = compute_bep1c_rates({"absent": 10, "malformed": 1, "applied": 19})
    assert rates["absent_count"] == 10
    assert rates["patchset_attempts"] == 20
    assert rates["parse_failure_rate"] == 0.05
    assert rates["apply_failure_rate"] == 0.0

    # Exact threshold pass: 15% latency reduction, 0pp quality, 5% parse, 0% apply
    pos = evaluate_bep2_ab_gate(
        _make_bep2_rows(
            off_lat=10.0,
            on_lat=8.5,
            on_states={"absent": 5, "malformed": 1, "applied": 19},
        ),
        meta={"orch_checkout_unchanged": True},
    )
    assert pos["decision"] == "proceed_bep3"
    assert pos["blockers"] == []
    _assert_hygiene_clean(pos)

    # Just below 15% latency reduction -> hold_or_retire
    slow = evaluate_bep2_ab_gate(
        _make_bep2_rows(off_lat=10.0, on_lat=8.51, on_states={"applied": 5})
    )
    assert slow["decision"] == "hold_or_retire"
    assert "latency_reduction_below_threshold" in slow["blockers"]

    # Quality regression > 1pp -> hold_or_retire
    qreg = evaluate_bep2_ab_gate(
        _make_bep2_rows(
            off_lat=10.0,
            on_lat=7.0,
            off_pass=[True] * 5,
            on_pass=[True, True, True, True, False],
            on_states={"applied": 5},
        )
    )
    assert qreg["decision"] == "hold_or_retire"
    assert "quality_delta_below_threshold" in qreg["blockers"]

    # Parse failure > 5% -> rework
    pfail = evaluate_bep2_ab_gate(
        _make_bep2_rows(on_states={"malformed": 2, "applied": 18})
    )
    assert pfail["decision"] == "rework"
    assert "parse_failure_rate_above_threshold" in pfail["blockers"]

    # Apply failure > 2% -> rework
    afail = evaluate_bep2_ab_gate(
        _make_bep2_rows(on_states={"apply_failed": 1, "applied": 19})
    )
    assert afail["decision"] == "rework"
    assert "apply_failure_rate_above_threshold" in afail["blockers"]

    # Absent-only telemetry (no patchset attempts) -> insufficient (not 0% parse error!)
    absent_only = evaluate_bep2_ab_gate(_make_bep2_rows(on_states={"absent": 5}))
    assert absent_only["decision"] == "insufficient"
    assert "missing_patchset_telemetry" in absent_only["blockers"]

    # Non-finite rejection
    with pytest.raises(InvalidInputError):
        evaluate_bep2_ab_gate([{"arm": "off", "latency_s": float("nan"), "quality_pass": True}])


# ---------------------------------------------------------------------------
# DCP-6-AP Deploy Attestation, Bundle Replay & A/B Gate Tests
# ---------------------------------------------------------------------------


def test_dcp6_deploy_attestation_positive_and_negative_controls() -> None:
    att = _make_clean_attestation()
    res = evaluate_dcp6_deploy_attestation(
        att,
        expected_api_git_sha="54ce3d81e577",
        expected_kernel_digests={"cpu": "a" * 64, "gpu": "b" * 64},
        require_dcp_flag_state=False,
    )
    assert res["passed"] is True
    assert res["status"] == "clean"
    assert res["blockers"] == []
    _assert_hygiene_clean(res)

    # Stale pre-v10 SHA
    stale = _make_clean_attestation(api_sha="27e09a1")
    r_stale = evaluate_dcp6_deploy_attestation(stale)
    assert r_stale["passed"] is False
    assert "stale_pre_v10_api_sha:27e09a1" in r_stale["blockers"]

    # API SHA mismatch
    r_mismatch = evaluate_dcp6_deploy_attestation(att, expected_api_git_sha="deadbeef")
    assert "api_git_sha_mismatch" in r_mismatch["blockers"]

    # Legacy in-tree / ik_llama paths & digest mismatch
    bad_ks = _make_clean_attestation()
    bad_ks["kernel_store"]["resolved_paths"]["cpu"] = "/mnt/raid0/llm/llama.cpp/build/bin"
    bad_ks["kernel_store"]["resolved_paths"]["gpu"] = "/mnt/raid0/llm/ik_llama.cpp/build"
    r_ks = evaluate_dcp6_deploy_attestation(
        bad_ks, expected_kernel_digests={"cpu": "f" * 64}
    )
    assert "legacy_in_tree_or_ik_kernel_path:cpu" in r_ks["blockers"]
    assert "legacy_in_tree_or_ik_kernel_path:gpu" in r_ks["blockers"]
    assert "kernel_digest_mismatch:cpu" in r_ks["blockers"]

    # Vacuous ggml check (exit code 2) and outside tree (exit code 1)
    bad_ggml = _make_clean_attestation()
    bad_ggml["ggml_linkage"] = {
        "exit_code": 2,
        "ggml_libs_inspected": 0,
        "libggml_base_seen": 0,
        "outside_tree_count": 0,
    }
    r_ggml = evaluate_dcp6_deploy_attestation(bad_ggml)
    assert "vacuous_ggml_linkage_check" in r_ggml["blockers"]

    outside_ggml = _make_clean_attestation()
    outside_ggml["ggml_linkage"]["exit_code"] = 1
    outside_ggml["ggml_linkage"]["outside_tree_count"] = 2
    r_out = evaluate_dcp6_deploy_attestation(outside_ggml)
    assert "ggml_linkage_failed_rc_1" in r_out["blockers"]
    assert "ggml_libs_resolve_outside_tree" in r_out["blockers"]

    # Intent diffs, heterogeneity, sentinel missing, non-quiet host, stale gitnexus
    bad_ff = _make_clean_attestation()
    bad_ff["feature_flags"]["intent_diffs"] = [{"flag": "dcp_pre_assembly"}]
    bad_ff["feature_flags"]["heterogeneous"] = {"dcp_pre_assembly": {"1": True, "2": False}}
    bad_ff["feature_flags"]["workers_seen"] = 4
    bad_ff["eval_instrument"]["missing_tool_sentinel_env"] = [{"pid": 1}]
    bad_ff["host_quiet"]["host_quiet_confirmed"] = False
    bad_ff["host_quiet"]["autopilot_running"] = True
    bad_ff["host_quiet"]["concurrent_inference_count"] = 1
    bad_ff["drift"]["stale_or_error"] = ["epyc-orchestrator"]
    r_ff = evaluate_dcp6_deploy_attestation(bad_ff, require_dcp_flag_state=True)
    for b in (
        "too_few_api_workers_sampled",
        "heterogeneous_feature_flags",
        "feature_flag_intent_diffs_present",
        "dcp_pre_assembly_flag_mismatch",
        "missing_AUTOPILOT_TOOL_SENTINELS",
        "host_not_quiet",
        "autopilot_running_conflict",
        "concurrent_inference_active",
        "gitnexus_drift_stale_or_error",
    ):
        assert b in r_ff["blockers"]

    with pytest.raises(AttestationError):
        evaluate_dcp6_deploy_attestation({"api_git_sha": "not-hex!"})


def test_dcp6_bundle_replay_and_dcp11_verbatim_guard() -> None:
    good = evaluate_dcp6_bundle_replay(
        [
            {
                "task_id": "t1",
                "budget": 2000,
                "bundle_tokens": 1500,
                "gold_files": ["src/a.py"],
                "packed_files": ["src/a.py"],
                "gold_line_spans": [[1, 10]],
                "packed_line_spans": [[1, 10]],
                "missing_hash_count": 0,
                "edit_site_render_modes": {"src/a.py": "verbatim_ast"},
            }
        ]
    )
    assert good["passed"] is True

    bad = evaluate_dcp6_bundle_replay(
        [
            {
                "task_id": "t2",
                "budget": 500,
                "bundle_tokens": 700,
                "gold_files": ["src/a.py", "src/b.py"],
                "packed_files": ["src/a.py"],
                "gold_line_spans": [[1, 10], [20, 30]],
                "packed_line_spans": [[1, 10]],
                "missing_hash_count": 1,
                "edit_site_render_modes": {"src/a.py": "codemap_only"},
            }
        ]
    )
    assert bad["passed"] is False
    assert bad["budget_overruns"] == 1
    assert bad["total_missing_hashes"] == 1
    assert bad["verbatim_downgrades"] == 1


def test_dcp6_ab_gate_topup_token_overhead_and_success_deltas() -> None:
    clean_att = evaluate_dcp6_deploy_attestation(_make_clean_attestation())
    pos = evaluate_dcp6_ab_gate(_make_dcp6_rows(), deploy_attestation=clean_att)
    assert pos["status"] == "promote_advisory"
    assert pos["blockers"] == []
    assert pos["deltas"]["p50_elapsed_pct"] == 0.125
    assert pos["deltas"]["top_up_rate_delta"] == -1.0
    assert pos["deltas"]["reactive_search_read_calls_delta"] == -3.0
    assert pos["deltas"]["token_overhead"]["avg_tokens_used_delta"] == -50.0
    assert pos["deltas"]["success_deltas"]["quality_delta_pp"] == 0.0
    _assert_hygiene_clean(pos)

    # Checkpoint #55 non-observable top_up_count -> top_up_rate stays None
    unobs = evaluate_dcp6_ab_gate(
        _make_dcp6_rows(top_up_observable=False), deploy_attestation=clean_att
    )
    assert unobs["arms"]["off"]["top_up_rate"] is None
    assert unobs["arms"]["on"]["top_up_rate"] is None
    assert unobs["deltas"]["top_up_rate_delta"] is None

    # Blocked deploy attestation overrides even strong A/B deltas
    blocked_att = evaluate_dcp6_deploy_attestation(_make_clean_attestation(api_sha="27e09a1"))
    att_blk = evaluate_dcp6_ab_gate(_make_dcp6_rows(), deploy_attestation=blocked_att)
    assert att_blk["status"] == "blocked"
    assert "deploy_attestation_blocked" in att_blk["blockers"]

    # Hold on latency regression
    hold = evaluate_dcp6_ab_gate(_make_dcp6_rows(off_lat=20.0, on_lat=25.0))
    assert hold["status"] == "hold"
    assert "latency_not_improved" in hold["blockers"]

    # Insufficient on missing quality scores
    insuff = evaluate_dcp6_ab_gate(_make_dcp6_rows(quality_scored=False))
    assert insuff["status"] == "insufficient"
    assert "quality_not_scored" in insuff["blockers"]

    # Regressions in quality, delegation tokens, delegation failures
    reg = evaluate_dcp6_ab_gate(
        _make_dcp6_rows(
            on_quality_pass=False,
            on_deleg_tokens=200,
            off_deleg_tokens=100,
            on_deleg_success=False,
        )
    )
    assert "quality_failures_regressed" in reg["blockers"]
    assert "delegation_event_tokens_regressed" in reg["blockers"]
    assert "delegation_failures_present" in reg["blockers"]

    with pytest.raises(InvalidInputError):
        evaluate_dcp6_ab_gate(
            [{"arm": "on", "summary": {"elapsed_s": 1.0, "dcp_seed_status": "bogus"}}]
        )


# ---------------------------------------------------------------------------
# Hygiene, Repo Audit & CLI Tests
# ---------------------------------------------------------------------------


def test_json_hygiene_rejects_pii_tmp_belief_and_long_floats() -> None:
    # Construct 14-digit token and /tmp/ string dynamically so source stays clean
    acct = "1234567" + "8901234"
    tmp_str = "/" + "tmp" + "/leak.json"
    belief_str = "[" + "belief: clm_1]"
    assert "contains_12_to_19_digit_token" in check_json_hygiene({"acct": acct})
    assert "contains_/tmp/_path" in check_json_hygiene({"path": tmp_str})
    assert "contains_vidya_belief_tag" in check_json_hygiene({"note": belief_str})
    assert "contains_float_gt6_decimals" in check_json_hygiene({"val": 0.1234567})
    assert "non_finite_json" in check_json_hygiene({"val": float("nan")})[0]


def test_repo_audit_self_test_and_cli(tmp_path: Path) -> None:
    audit = audit_bep2_dcp6_repo_state()
    assert audit["read_only"] is True
    assert audit["bep2_offline_replay"]["tasks_passed"] == 5
    assert audit["runtime_flags_spec_posture"]["batch_edit_mode"] == "baseline"
    assert audit["runtime_flags_spec_posture"]["dcp_pre_assembly"] == "baseline"
    _assert_hygiene_clean(audit)

    st = run_self_test()
    assert st["schema_version"] == SCHEMA_VERSION
    assert st["passed"] is True
    assert st["hygiene_violations"] == []
    _assert_hygiene_clean(st)

    out_path = tmp_path / "gates_self_test.json"
    rc = main(["--self-test", "--out", str(out_path)])
    assert rc == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["passed"] is True
    _assert_hygiene_clean(written)

    # Subprocess CLI --audit-repo smoke
    proc = subprocess.run(
        [sys.executable, "scripts/autopilot/bep2_dcp6_gates.py", "--audit-repo"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    parsed = json.loads(proc.stdout)
    assert parsed["mode"] == "audit_repo"
    _assert_hygiene_clean(parsed)
