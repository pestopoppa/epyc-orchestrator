"""Unit tests for read-only AutoPilot journal staleness audit (AP-JOURNAL-STALENESS-AUDIT)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

import yaml

from scripts.autopilot.audit_journal_staleness import (
    C27R5_SHORT_SHA,
    E22_ERA_ID,
    SCHEMA_VERSION,
    main,
    render_markdown,
    run_audit,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, trailing_garbage: str = "") -> None:
    text = "\n".join(json.dumps(row) for row in rows) + "\n"
    if trailing_garbage:
        text += trailing_garbage
    path.write_text(text, encoding="utf-8")


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _snapshot_tree_digests(root: Path) -> dict[str, tuple[str, int]]:
    snap: dict[str, tuple[str, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[str(p.relative_to(root))] = (digest, p.stat().st_mtime_ns)
    return snap


def _build_synthetic_orchestration(tmp_path: Path) -> Path:
    orch = tmp_path / "orchestration"
    orch.mkdir(parents=True, exist_ok=True)

    _write_yaml(
        orch / "routing_classifier_manifest.yaml",
        {
            "schema": "epyc.routing_classifier_manifest.v1",
            "label_map": {
                0: "qwen3-vl-30b-a3b-q4_k_m",
                1: "qwen3.6-35b-a3b-mtp-q8_0",
                2: "qwen3.8-27b-q8_0",
                3: "qwen3.8-flash-next-ud-iq4_xs",
            },
            "era_window": {
                "era_fence_id": E22_ERA_ID,
                "requires_non_null_model_id": True,
            },
        },
    )
    _write_yaml(
        orch / "model_registry.yaml",
        {
            "roles": {
                "frontdoor": {"model": {"name": "Qwen3.6-35B-A3B-MTP-Q8_0"}},
                "coder_escalation": {"model": {"name": "Qwen3.8-27B-Q8_0"}},
                "architect_general": {"model": {"name": "Qwen3.8-Flash-Next-UD-IQ4_XS"}},
                "architect_critic": {"model": {"name": "Qwen3.8-27B-Q8_0"}},
                "worker_general": {"model": {"name": "Qwen3.6-35B-A3B-MTP-Q8_0"}},
                "vision_escalation": {"model": {"name": "Qwen3-VL-30B-A3B-Instruct"}},
            },
            "deprecated_models": [
                {"model": "gemma-4-26B-A4B-it"},
                {"model": "cerebras_Qwen3-Coder-REAP-25B-A3B-Q4_K_M"},
            ],
        },
    )
    _write_yaml(
        orch / "autopilot_speed_ceilings.yaml",
        {
            "schema": "epyc.autopilot_speed_ceilings",
            "version": 1,
            "computed_on": "2026-11-19",
            "margin": 0.10,
            "bound_enabled_default": False,
            "models": {
                "qwen3.8-27b-q8_0": {
                    "roofline_tps": 47.79,
                    "slots": 4,
                    "ceiling_tps": 210.276,
                    "roles": ["architect_critic", "coder_escalation"],
                },
                "qwen3.6-35b-a3b-mtp-q8_0": {
                    "roofline_tps": 40.22,
                    "slots": 4,
                    "ceiling_tps": 176.968,
                    "roles": ["frontdoor", "worker_general"],
                },
                "qwen3.8-flash-next-ud-iq4_xs": {
                    "roofline_tps": 52.7,
                    "slots": 1,
                    "ceiling_tps": 57.97,
                    "roles": ["architect_general"],
                },
                "qwen3-vl-30b-a3b-q4_k_m": {
                    "roofline_tps": 112.2,
                    "slots": 1,
                    "ceiling_tps": 123.42,
                    "roles": ["vision_escalation"],
                },
            },
        },
    )
    _write_yaml(
        orch / "autopilot_baseline.yaml",
        {
            "captured_at": "2026-04-04",
            "quality": 1.16,
            "speed": 18.0,
            "frontdoor_speed": 12.7,
        },
    )
    (orch / "derived").mkdir(parents=True, exist_ok=True)
    (orch / "derived" / "duration_baselines_by_role.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-09-24T08:47:20+00:00",
                "roles": {"frontdoor": {"n": 100}, "architect_coding": {"n": 50}},
            }
        ),
        encoding="utf-8",
    )

    # Multi-shard journal with gap (_1 absent, _2 and _10 present) + torn tail line
    shard0_rows = [
        {
            "trial_id": 10,
            "timestamp": "2026-06-01T12:00:00+00:00",
            "species": "seeder",
            "action_type": "seed_batch",
            "tier": 1,
            "quality": 1.5,
            "speed": 25.0,
            "pareto_status": "frontier",
            "outcome_status": "ok",
            "keep_revert_decision": "keep",
            "metric_schema_version": 1,
            "eval_details": {
                "routing_distribution": {"frontdoor": 0.6, "worker": 0.4},
                "details": {
                    "eval_execution_instrument_id": "resource_lanes_v7_physical_cohort_exclusion",
                    "harness_layer": "L1",
                    "trace_replay_precheck": {"would_not_fire": True},
                },
            },
            "config_snapshot": {"flags": {"langgraph_architect_coding": False}},
            "failure_analysis": "Quality regression: 1.500 vs baseline 3.400",
        },
        {
            "trial_id": 11,
            "timestamp": "2026-07-10T12:00:00+00:00",
            "species": "numeric_swarm",
            "action_type": "numeric_trial",
            "tier": 1,
            "quality": 1.8,
            "speed": 220.0,
            "pareto_status": "dominated",
            "outcome_status": "ok",
            "keep_revert_decision": "revert",
            "metric_schema_version": 1,
            "eval_details": {
                "routing_distribution": {"frontdoor": 1.0},
                "details": {},
            },
            "config_snapshot": {"flags": {}},
        },
    ]
    shard2_rows = [
        {
            "type": "supersession",
            "timestamp": "2026-07-11T00:00:00+00:00",
            "actor": "scrub_journal.py",
            "target_trial_ids": [11],
            "fields": {
                "bug_corrupted_by": "fe64fc37",
                "bug_corrupted_reason": "contention gate disabled",
            },
        },
        {
            "type": "journal_snapshot",
            "timestamp": "2026-07-12T00:00:00+00:00",
            "through_trial_id": 11,
            "snapshot": {"archive": {"frontier": [{"trial_id": 10}], "all_entries": [{"trial_id": 10}]}},
        },
    ]
    shard10_rows = [
        {
            "trial_id": 1505,
            "timestamp": "2026-08-09T19:29:35+00:00",
            "species": "(killed)",
            "action_type": "deep_eval",
            "tier": 1,
            "quality": 0.0,
            "speed": 0.0,
            "pareto_status": "dominated",
            "outcome_status": "ok",
            "deficiency_category": "autopilot_killed_mid_trial",
            "bug_corrupted_by": "autopilot_killed_mid_trial",
            "metric_schema_version": 1,
            "eval_details": {},
            "config_snapshot": {},
        },
        {
            "trial_id": 1506,
            "timestamp": "2026-12-01T18:00:00+00:00",
            "species": "numeric_swarm",
            "action_type": "numeric_trial",
            "tier": 1,
            "quality": 2.0,
            "speed": 50.0,
            "pareto_status": "frontier",
            "outcome_status": "ok",
            "keep_revert_decision": "keep",
            "metric_schema_version": 2,
            "infra_fingerprint": {"kernel_sha": C27R5_SHORT_SHA, "llama_version": 10855},
            "eval_details": {
                "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                "routing_distribution": {"frontdoor": 1.0},
                "details": {"descriptor_v3_model_id": "qwen3.6-35b-a3b-mtp-q8_0"},
            },
            "config_snapshot": {},
        },
    ]
    _write_jsonl(orch / "autopilot_journal.jsonl", shard0_rows)
    _write_jsonl(orch / "autopilot_journal_2.jsonl", shard2_rows)
    _write_jsonl(orch / "autopilot_journal_10.jsonl", shard10_rows, trailing_garbage='{"torn": ')

    # autopilot_state.json
    (orch / "autopilot_state.json").write_text(
        json.dumps(
            {
                "trial_counter": 1507,
                "paused": True,
                "pause_owner": "operator",
                "active_instrument_eras": {
                    "autopilot_speed": "E16-autopilot-history-scoped-quiescence-v10-speed",
                    "cpu_bench": "E9-cpu-kernel",
                },
                "baseline_state": {"frontdoor_speed": 23.89, "baselines_by_tier": {"1": 1.5}},
                "contrastive_trace_bank": [{"trial_id": 10, "trace_hash": "abc"}],
                "seeder_state": {"question_results": [{"roles_tested": ["frontdoor", "worker_explore"]}]},
            }
        ),
        encoding="utf-8",
    )

    # SQLite strategy store
    strat_dir = orch / "repl_memory" / "strategies"
    strat_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(strat_dir / "strategies.db")
    conn.execute(
        "CREATE TABLE strategies (id TEXT, description TEXT, insight TEXT, source_trial_id TEXT, species TEXT, created_at TEXT)"
    )
    conn.execute("CREATE TABLE strategy_conventions (id TEXT)")
    conn.execute("CREATE TABLE strategy_validity (strategy_id TEXT)")
    conn.execute(
        "INSERT INTO strategies VALUES (?, ?, ?, ?, ?, ?)",
        ("s1", "worker_explore routing", "reap_25b fallback", "10", "seeder", "2026-06-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    return orch


def test_audit_multi_shard_supersessions_and_categories(tmp_path: Path) -> None:
    orch = _build_synthetic_orchestration(tmp_path)
    before = _snapshot_tree_digests(orch)

    serving_cfg = Path("/workspace/docs/reference/kernel-manifests/serving-configs/C27-r5.serving-config.json")
    report = run_audit(
        orchestration_dir=orch,
        serving_config_path=serving_cfg if serving_cfg.is_file() else None,
    )

    # Read-only immutability: zero file modifications, zero sidecars created
    after = _snapshot_tree_digests(orch)
    assert after == before

    assert report["schema"] == SCHEMA_VERSION
    assert report["read_only"] is True
    assert report["journal_shards"]["shard_count"] == 3
    assert [s["batch_index"] for s in report["journal_shards"]["shards"]] == [0, 2, 10]
    assert report["journal_shards"]["shards"][2]["malformed_line_count"] == 1

    ta = report["trial_audit"]
    assert ta["total_trials"] == 4
    assert ta["trial_id_range"] == {"min": 10, "max": 1506}

    cats = ta["categories"]
    # Trials 10, 11, 1505 are pre-E22; trial 1506 is post-E22 (2026-12-01)
    assert cats["1_pre_e22_cpu_membw_era"]["count"] == 3
    # Trial 10 has v7; trials 10, 11, 1505 lack C27-r5 sha; trial 1506 has C27R5_SHORT_SHA
    assert cats["2_superseded_kernel_version"]["explicit_legacy_kernel_count"] == 1
    assert cats["2_superseded_kernel_version"]["unpinned_pre_c27r5_count"] == 3
    # Trial 10 has bare `worker` in routing_distribution + `architect_coding` in flags
    assert cats["3_retired_model_or_role"]["unknown_or_ambiguous_routing_role_trials"] == 1
    assert cats["3_retired_model_or_role"]["unknown_or_ambiguous_routing_roles"] == {"worker": 1}
    assert cats["3_retired_model_or_role"]["retired_name_mention_trials"] == 1
    assert cats["3_retired_model_or_role"]["missing_descriptor_v3_model_id_trials"] == 3

    # Trial 11 speed=220 exceeds frontdoor old ceiling 176.968
    assert cats["4_outdated_speed_ceilings_and_baselines"]["speed_exceeding_old_role_ceiling_count"] == 1

    # Killed tail (1505), supersession folded onto trial 11 (raw=1, folded=2), legacy schema on 3 trials
    c5 = cats["5_corrupted_killed_or_legacy_schema"]
    assert c5["killed_mid_trial_count"] == 1
    assert c5["killed_tail_trial_ids"] == [1505]
    assert c5["bug_corrupted_raw_count"] == 1
    assert c5["bug_corrupted_folded_count"] == 2
    assert c5["metric_schema_version_lt2_count"] == 3
    assert c5["legacy_scale_failure_analysis_count"] == 1

    # AP-LH trace fields
    assert ta["ap_lh_trace_fields"]["harness_layer_present_count"] == 1
    assert ta["ap_lh_trace_fields"]["trace_replay_precheck_present_count"] == 1
    assert ta["ap_lh_trace_fields"]["would_not_fire_count"] == 1

    # Speed ceilings audit
    ceil = report["speed_ceilings_audit"]
    assert ceil["pre_e22_computed_on"] is True
    assert set(ceil["stale_models"]) == {
        "qwen3.8-27b-q8_0",
        "qwen3.6-35b-a3b-mtp-q8_0",
        "qwen3.8-flash-next-ud-iq4_xs",
    }
    assert ceil["unverified_c27r5_models"] == ["qwen3-vl-30b-a3b-q4_k_m"]
    assert len(ceil["missing_ttft_floor_models"]) == 4
    assert len(ceil["missing_tpot_floor_models"]) == 4

    # Derived artifacts
    der = report["derived_artifacts_audit"]
    assert der["autopilot_state"]["trial_counter_consistent_with_journal"] is True
    assert der["autopilot_state"]["contrastive_trace_bank_missing_complete"] == 1
    assert der["autopilot_state"]["contrastive_trace_bank_missing_source"] == 1
    assert der["autopilot_state"]["seeder_unknown_roles"] == {"worker_explore": 1}
    assert der["strategy_store"]["pre_e22_strategies"] == 1
    assert der["strategy_store"]["retired_role_or_model_hits"] == {"reap_25b": 1, "worker_explore": 1}
    assert der["duration_baselines_by_role"]["retired_or_non_registry_roles"] == ["architect_coding"]
    assert der["journal_pareto_snapshot"]["latest_through_trial_id"] == 11


def test_clean_post_e22_trial_is_not_flagged_stale(tmp_path: Path) -> None:
    orch = tmp_path / "orchestration"
    orch.mkdir(parents=True, exist_ok=True)
    _write_yaml(
        orch / "routing_classifier_manifest.yaml",
        {"label_map": {0: "qwen3.6-35b-a3b-mtp-q8_0"}, "era_window": {"requires_non_null_model_id": True}},
    )
    _write_yaml(orch / "model_registry.yaml", {"roles": {"frontdoor": {}}})
    _write_yaml(
        orch / "autopilot_speed_ceilings.yaml",
        {
            "computed_on": "2026-12-01",
            "margin": 0.10,
            "models": {
                "qwen3.6-35b-a3b-mtp-q8_0": {
                    "roofline_tps": 52.23,
                    "slots": 4,
                    "ceiling_tps": 229.812,
                    "ttft_floor_ms": 15.0,
                    "tpot_floor_ms": 16.7,
                    "roles": ["frontdoor"],
                }
            },
        },
    )
    _write_jsonl(
        orch / "autopilot_journal.jsonl",
        [
            {
                "trial_id": 1,
                "timestamp": "2026-12-01T18:30:00+00:00",
                "species": "numeric_swarm",
                "action_type": "numeric_trial",
                "tier": 1,
                "quality": 2.1,
                "speed": 55.0,
                "pareto_status": "frontier",
                "outcome_status": "ok",
                "keep_revert_decision": "keep",
                "metric_schema_version": 2,
                "infra_fingerprint": {"kernel_sha": C27R5_SHORT_SHA},
                "eval_details": {
                    "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                    "routing_distribution": {"frontdoor": 1.0},
                    "details": {},
                },
                "config_snapshot": {},
            }
        ],
    )

    report = run_audit(orchestration_dir=orch, serving_config_path=None)
    ta = report["trial_audit"]
    assert ta["any_stale_trial_count"] == 0
    assert report["speed_ceilings_audit"]["missing_ttft_floor_models"] == []
    assert report["speed_ceilings_audit"]["missing_tpot_floor_models"] == []


def test_cli_outputs_and_report_hygiene(tmp_path: Path) -> None:
    orch = _build_synthetic_orchestration(tmp_path)
    out_json = tmp_path / "out" / "audit.json"
    out_md = tmp_path / "out" / "audit.md"

    rc = main(
        [
            "--orchestration-dir",
            str(orch),
            "--serving-config",
            "/nonexistent/serving-config.json",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    raw_text = out_json.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    assert parsed["schema"] == SCHEMA_VERSION
    assert "markdown_summary" in parsed
    assert render_markdown(parsed) == out_md.read_text(encoding="utf-8")

    # Hygiene checks: no /tmp/, no 12-19 digit tokens, no [belief: tags, floats <= 6 decimals
    assert "/tmp/" not in raw_text
    assert "[belief:" not in raw_text.lower()
    assert "[no-belief:" not in raw_text.lower()
    assert re.search(r"(?<!\d)\d{12,19}(?!\d)", raw_text) is None
    for match in re.finditer(r"-?\d+\.\d+", raw_text):
        frac = match.group(0).split(".", 1)[1]
        assert len(frac) <= 6, f"float has >6 decimals: {match.group(0)}"


def test_superseded_kernel_variants_and_non_ok_outcomes(tmp_path: Path) -> None:
    orch = tmp_path / "orchestration"
    orch.mkdir(parents=True, exist_ok=True)
    _write_yaml(orch / "model_registry.yaml", {"roles": {"frontdoor": {}}})
    _write_yaml(
        orch / "routing_classifier_manifest.yaml",
        {"label_map": {0: "qwen3.6-35b-a3b-mtp-q8_0"}, "era_window": {"requires_non_null_model_id": True}},
    )
    _write_jsonl(
        orch / "autopilot_journal.jsonl",
        [
            {
                "trial_id": 1,
                "timestamp": "2026-12-01T01:00:00+00:00",
                "species": "numeric_swarm",
                "action_type": "numeric_trial",
                "tier": 1,
                "quality": 1.0,
                "speed": 20.0,
                "outcome_status": "skipped",
                "keep_revert_decision": "excluded",
                "metric_schema_version": 2,
                "eval_details": {
                    "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                    "routing_distribution": {"frontdoor": 1.0},
                    "details": {"eval_execution_instrument_id": "resource_lanes_v10_history_scoped_quiescence"},
                },
                "config_snapshot": {},
            },
            {
                "trial_id": 2,
                "timestamp": "2026-12-01T02:00:00+00:00",
                "species": "seeder",
                "action_type": "seed_batch",
                "tier": 1,
                "quality": 0.0,
                "speed": 0.0,
                "outcome_status": "invalid",
                "keep_revert_decision": "",
                "metric_schema_version": 2,
                "git_tag": "0db32c06e",
                "eval_details": {
                    "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                    "routing_distribution": {"frontdoor": 1.0},
                    "details": {},
                },
                "config_snapshot": {},
            },
        ],
    )

    report = run_audit(orchestration_dir=orch, serving_config_path=None)
    ta = report["trial_audit"]
    c2 = ta["categories"]["2_superseded_kernel_version"]
    c5 = ta["categories"]["5_corrupted_killed_or_legacy_schema"]
    assert c2["explicit_legacy_kernel_count"] == 2
    assert c2["explicit_legacy_kernel_tags"] == {"v10": 1, "v9": 1}
    assert c5["non_ok_outcome_count"] == 2
    assert c5["excluded_keep_revert_count"] == 1
    assert report["speed_ceilings_audit"]["present"] is False
    assert report["derived_artifacts_audit"]["autopilot_state"]["present"] is False
    assert report["derived_artifacts_audit"]["strategy_store"]["present"] is False
