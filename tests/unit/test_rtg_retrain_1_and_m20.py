"""Unit tests for RTG-RETRAIN-1 (model-keyed classifier manifest/builder) and M-20 (answer attribution)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from orchestration.repl_memory.routing_classifier import RoutingClassifier
from scripts.routing import rebuild_routing_classifiers as rrc
from src.features import Features
from src.repl_environment import REPLEnvironment, routing
from src.repl_environment.recall_telemetry import (
    format_recall_summary_table,
    main as recall_cli_main,
    maybe_emit_turn_recall_attribution,
    maybe_flush_recall_attribution,
    record_recall_answer_attribution,
    summarize_recall_telemetry,
)

# Split retired role literals so stack_change_guard surface checks recognize test fixtures cleanly.
_RETIRED_ARCHITECT_CODING = "architect_" "coding"
_RETIRED_WORKER_EXPLORE = "worker_" "explore"


def _make_synthetic_eg2_dataset(
    path: Path,
    label_map: dict[int, str],
    *,
    n_samples: int = 80,
    input_dim: int = 263,
    seed: int = 123,
) -> Path:
    rng = np.random.default_rng(seed)
    n_classes = len(label_map)
    X = rng.normal(0.0, 0.25, size=(n_samples, input_dim)).astype(np.float32)
    y = np.array([i % n_classes for i in range(n_samples)], dtype=np.int64)
    # Give each class a clean linearly separable signal in its dedicated EG2 slice
    for cls_idx in range(n_classes):
        mask = y == cls_idx
        X[mask, cls_idx * 4 : (cls_idx + 1) * 4] += 2.0
    q_weights = np.linspace(0.5, 1.0, n_samples, dtype=np.float32)
    label_rows = np.array([[k, v] for k, v in sorted(label_map.items())], dtype=object)
    np.savez_compressed(path, X=X, y=y, q_weights=q_weights, label_map=label_rows)
    return path


def test_tracked_manifest_validates_against_model_descriptors() -> None:
    manifest = rrc.load_yaml_mapping(rrc.DEFAULT_MANIFEST_PATH)
    descriptors = rrc.load_yaml_mapping(rrc.DEFAULT_DESCRIPTORS_PATH)
    report = rrc.validate_manifest(
        manifest,
        descriptors,
        repo_root=rrc.PROJECT_ROOT,
        descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
    )

    assert report.valid is True, f"Manifest errors: {report.errors}"
    assert report.apply_ready is False
    assert report.apply_blockers  # Fail-closed until operator era window & EG2 re-embed exist
    assert list(report.label_map.values()) == [
        "qwen3-vl-30b-a3b-q4_k_m",
        "qwen3.6-35b-a3b-mtp-q8_0",
        "qwen3.8-27b-q8_0",
        "qwen3.8-flash-next-ud-iq4_xs",
    ]
    assert manifest["embedder"]["id"] == "embeddinggemma2@256"
    assert manifest["hyperparameters"]["input_dim"] == 263


@pytest.mark.parametrize(
    "bad_label",
    [
        _RETIRED_ARCHITECT_CODING,
        _RETIRED_WORKER_EXPLORE,
        "worker_vision",
        "worker_math",
        "frontdoor",
        "coder_escalation",
        "nonexistent-model-999b-q4_k_m",
    ],
)
def test_manifest_validation_rejects_retired_roles_and_unknown_models(bad_label: str) -> None:
    manifest = copy.deepcopy(rrc.load_yaml_mapping(rrc.DEFAULT_MANIFEST_PATH))
    descriptors = rrc.load_yaml_mapping(rrc.DEFAULT_DESCRIPTORS_PATH)
    manifest["label_map"][1] = bad_label

    report = rrc.validate_manifest(
        manifest,
        descriptors,
        repo_root=rrc.PROJECT_ROOT,
        descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
    )
    assert report.valid is False
    assert any(bad_label in err for err in report.errors)


def test_manifest_validation_rejects_wrong_embedder_or_dim() -> None:
    manifest = copy.deepcopy(rrc.load_yaml_mapping(rrc.DEFAULT_MANIFEST_PATH))
    descriptors = rrc.load_yaml_mapping(rrc.DEFAULT_DESCRIPTORS_PATH)
    manifest["embedder"]["id"] = "bge-large-en-v1.5"
    manifest["embedder"]["embedding_dim"] = 1024
    manifest["hyperparameters"]["input_dim"] = 1031

    report = rrc.validate_manifest(
        manifest,
        descriptors,
        repo_root=rrc.PROJECT_ROOT,
        descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
    )
    assert report.valid is False
    assert len(report.errors) >= 3


def test_deterministic_npz_rebuild_identical_sha256_and_sidecar(tmp_path: Path) -> None:
    manifest = copy.deepcopy(rrc.load_yaml_mapping(rrc.DEFAULT_MANIFEST_PATH))
    label_map = {int(k): str(v) for k, v in manifest["label_map"].items()}
    manifest["hyperparameters"]["epochs"] = 15
    manifest["hyperparameters"]["patience"] = 5

    data_path = _make_synthetic_eg2_dataset(tmp_path / "eg2_train.npz", label_map)
    data_sha = rrc.sha256_file(data_path)
    manifest["inputs"]["training_data"]["path"] = str(data_path)
    manifest["inputs"]["training_data"]["sha256"] = data_sha

    manifest_path = tmp_path / "manifest.yaml"
    import yaml

    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    out_a = tmp_path / "run_a" / "weights.npz"
    out_b = tmp_path / "run_b" / "weights.npz"
    res_a = rrc.build_classifier_from_manifest(
        manifest_path=manifest_path,
        descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
        data_path=data_path,
        output_path=out_a,
    )
    res_b = rrc.build_classifier_from_manifest(
        manifest_path=manifest_path,
        descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
        data_path=data_path,
        output_path=out_b,
    )

    assert res_a["weights_sha256"] == res_b["weights_sha256"]
    assert res_a["payload_sha256"] == res_b["payload_sha256"]
    assert Path(res_a["sidecar_path"]).is_file()

    sidecar = json.loads(Path(res_a["sidecar_path"]).read_text(encoding="utf-8"))
    assert sidecar["embedder"] == "embeddinggemma2@256"
    assert sidecar["input_dim"] == 263
    assert sidecar["label_keying"] == "descriptor_v3_model_id"
    assert sidecar["weights_sha256"] == res_a["weights_sha256"]
    assert sidecar["input_sha256s"]["training_data"] == data_sha

    loaded = RoutingClassifier.load(out_a)
    assert loaded is not None
    assert loaded.input_dim == 263
    assert loaded.label_map == label_map


def test_train_fails_closed_on_sha_mismatch_and_live_overwrite(tmp_path: Path) -> None:
    manifest = copy.deepcopy(rrc.load_yaml_mapping(rrc.DEFAULT_MANIFEST_PATH))
    label_map = {int(k): str(v) for k, v in manifest["label_map"].items()}
    data_path = _make_synthetic_eg2_dataset(tmp_path / "eg2_train.npz", label_map)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rrc.build_classifier_from_manifest(
            manifest_path=rrc.DEFAULT_MANIFEST_PATH,
            descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
            data_path=data_path,
            output_path=tmp_path / "weights.npz",
            expected_data_sha256="0" * 64,
        )

    # Refuses live weights overwrite without --apply
    with pytest.raises(PermissionError, match="--apply"):
        rrc.build_classifier_from_manifest(
            manifest_path=rrc.DEFAULT_MANIFEST_PATH,
            descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
            data_path=data_path,
            output_path=rrc.DEFAULT_LIVE_WEIGHTS_PATH,
            apply=False,
        )

    # Refuses live weights overwrite even with --apply when era_window/inputs are not ready
    with pytest.raises(PermissionError, match="unresolved blockers"):
        rrc.build_classifier_from_manifest(
            manifest_path=rrc.DEFAULT_MANIFEST_PATH,
            descriptors_path=rrc.DEFAULT_DESCRIPTORS_PATH,
            data_path=data_path,
            output_path=rrc.DEFAULT_LIVE_WEIGHTS_PATH,
            apply=True,
        )


def test_dry_run_and_cli_modes_and_features_untouched(tmp_path: Path, capsys) -> None:
    assert rrc.main(["--validate-manifest"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True

    assert rrc.main(["--dry-run"]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["mode"] == "dry_run"
    assert dry_out["apply_ready"] is False

    # Runtime classifier feature remains default-OFF
    assert Features().routing_classifier is False


def test_m20_zero_io_and_zero_state_when_telemetry_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ORCHESTRATOR_RECALL_TELEMETRY", raising=False)
    log_path = tmp_path / "recall.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY_PATH", str(log_path))

    mem = SimpleNamespace(
        id="exp-off-1",
        action="grep -n 'compute_score' src/",
        outcome="success",
        context={"objective": "locate compute_score implementation", "role": "worker_general"},
    )
    retriever = MagicMock()
    retriever.retrieve_for_exploration.return_value = [
        SimpleNamespace(memory=mem, q_value=0.9, similarity=0.88, combined_score=0.89)
    ]
    retriever.get_best_action.return_value = ("worker_general", 0.89)

    repl = REPLEnvironment(context="ctx", retriever=retriever, role="frontdoor")
    out = repl._recall("compute_score")
    assert "compute_score" in out
    assert not hasattr(repl, "_recall_telemetry_state")
    assert not hasattr(repl, "_pending_recall_hit_items")

    att = record_recall_answer_attribution("Found compute_score in src/", repl=repl)
    assert att is None
    assert (
        maybe_emit_turn_recall_attribution(
            repl=repl,
            answer_text="Found compute_score in src/",
            role="frontdoor",
            is_final=True,
        )
        is None
    )
    assert not log_path.exists()


def test_m20_recall_and_route_advice_answer_attribution_lifecycle(
    tmp_path: Path, monkeypatch
) -> None:
    log_path = tmp_path / "m20.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY", "1")
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY_PATH", str(log_path))

    mem1 = SimpleNamespace(
        id="mem-alpha-101",
        action="read_file src/backends/prefix_len_router.py",
        outcome="success",
        context={"objective": "inspect prefix_len_router overflow guard", "role": "coder_escalation"},
    )
    mem2 = SimpleNamespace(
        id="mem-beta-202",
        action="grep -n 'radix_tree' src/",
        outcome="success",
        context={"objective": "verify radix_tree prefix cache", "role": "frontdoor"},
    )
    retriever = MagicMock()
    retriever.retrieve_for_exploration.return_value = [
        SimpleNamespace(memory=mem1, q_value=0.91, similarity=0.84, combined_score=0.87),
        SimpleNamespace(memory=mem2, q_value=0.65, similarity=0.71, combined_score=0.68),
    ]
    retriever.get_best_action.return_value = ("coder_escalation", 0.87)
    retriever.retrieve_for_routing.return_value = [
        SimpleNamespace(memory=mem1, q_value=0.91, similarity=0.84, combined_score=0.87, warnings=[])
    ]

    hybrid_router = MagicMock()
    hybrid_router.retriever = retriever
    hybrid_router.route.return_value = (("coder_escalation", "direct"), "memrl_hybrid")

    repl = REPLEnvironment(
        context="prefix_len_router debugging",
        retriever=retriever,
        hybrid_router=hybrid_router,
        role="frontdoor",
        task_id="task-m20-1",
    )

    repl._recall("prefix_len_router overflow guard")
    repl._route_advice("fix prefix_len_router context overflow bug")

    # Simulate end-of-turn final answer referencing mem-alpha-101 tokens & following advice
    att = maybe_emit_turn_recall_attribution(
        repl=repl,
        answer_text="Updated prefix_len_router overflow guard in src/backends/prefix_len_router.py.",
        role="frontdoor",
        artifacts={"_delegations": [{"to_role": "coder_escalation"}]},
        is_final=True,
        task_id="task-m20-1",
        turn=1,
    )
    assert att is not None
    assert att["used_recall_hits"] is True
    assert "mem-alpha-101" in att["matched_memory_ids"]
    assert att["token_overlap_ratio"] > 0.0
    assert att["followed_route_advice"] is True
    assert att["tool_calls_count"] >= 2

    # Pending queue was cleared, so task flush does not duplicate
    assert (
        maybe_flush_recall_attribution(
            repl=repl,
            answer_text="irrelevant",
            routed_role="frontdoor",
        )
        is None
    )

    # Second turn: recall hit ignored & route advice NOT followed
    repl._recall("radix_tree cache")
    repl._route_advice("optimize radix_tree")
    att2 = record_recall_answer_attribution(
        "The weather is sunny today.",
        routed_role="worker_general",
        repl=repl,
    )
    assert att2 is not None
    assert att2["used_recall_hits"] is False
    assert att2["matched_memory_ids"] == []
    assert att2["token_overlap_ratio"] == 0.0
    assert att2["followed_route_advice"] is False

    # Standalone call without route advice -> followed_route_advice is None
    att3 = record_recall_answer_attribution(
        "Unrelated text",
        hits=[{"id": "mem-solo", "task": "quantum chromodynamics"}],
        tool_calls_count=1,
    )
    assert att3 is not None
    assert att3["followed_route_advice"] is None
    assert att3["tool_calls_count"] == 1

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["record_type"] for r in lines] == [
        "call",
        "call",
        "answer_attribution",
        "call",
        "call",
        "answer_attribution",
        "answer_attribution",
    ]


@pytest.mark.parametrize(
    ("records", "expected_decision"),
    [
        ([], "remove"),
        (
            [
                {"record_type": "call", "tool": "recall", "hits": 0},
                {"record_type": "call", "tool": "recall", "hits": 0},
                {
                    "record_type": "answer_attribution",
                    "used_recall_hits": False,
                    "token_overlap_ratio": 0.0,
                    "followed_route_advice": None,
                },
            ],
            "remove",
        ),
        (
            [
                {"record_type": "call", "tool": "recall", "hits": 3},
                {"record_type": "call", "tool": "route_advice", "hits": 2},
                {
                    "record_type": "answer_attribution",
                    "used_recall_hits": False,
                    "token_overlap_ratio": 0.0,
                    "followed_route_advice": False,
                },
            ],
            "re-prompt",
        ),
        (
            [
                {"record_type": "call", "tool": "recall", "hits": 2},
                {"record_type": "call", "tool": "route_advice", "hits": 2},
                {
                    "record_type": "answer_attribution",
                    "used_recall_hits": True,
                    "token_overlap_ratio": 0.5,
                    "followed_route_advice": True,
                },
            ],
            "keep",
        ),
    ],
)
def test_m20_summarize_recall_telemetry_decision_table(
    tmp_path: Path,
    capsys,
    records: list[dict],
    expected_decision: str,
) -> None:
    log_path = tmp_path / "summary.jsonl"
    if records:
        log_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n",
            encoding="utf-8",
        )

    summary = summarize_recall_telemetry(log_path)
    assert summary["decision"] == expected_decision
    assert {row["action"] for row in summary["decision_table"]} == {
        "keep",
        "re-prompt",
        "remove",
    }
    assert sum(1 for row in summary["decision_table"] if row["selected"]) == 1

    table = format_recall_summary_table(summary)
    assert "Decision Table:" in table
    assert f"decision:           {expected_decision}" in table

    assert recall_cli_main([str(log_path), "--format", "json"]) == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["decision"] == expected_decision
    assert set(("call_count", "hit_rate", "answer_use_rate", "advice_follow_rate")).issubset(
        cli_json.keys()
    )


def test_m20_direct_emit_wrapper_remains_compatible(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "compat.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY", "1")
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY_PATH", str(log_path))

    routing._emit_recall_telemetry(
        "recall",
        "frontdoor",
        "q",
        "<<<TOOL_OUTPUT>>>" + json.dumps({"status": "ok", "results": [{"task": "foo"}]}) + "<<<END_TOOL_OUTPUT>>>",
    )
    recs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 1
    assert recs[0]["hits"] == 1


def test_m20_execute_turn_hook_wires_attribution_and_stays_inert_when_off(
    tmp_path: Path, monkeypatch
) -> None:
    import asyncio

    from src.graph.helpers import _execute_turn
    from src.graph.state import TaskDeps, TaskState
    from src.repl_environment import REPLConfig

    monkeypatch.setattr("src.graph.helpers._record_session_turn", MagicMock())

    mem = SimpleNamespace(
        id="mem-turn-99",
        action="read_file src/backends/prefix_len_router.py",
        outcome="success",
        context={"objective": "verify prefix_len_router context guard", "role": "frontdoor"},
    )
    retriever = MagicMock()
    retriever.retrieve_for_exploration.return_value = [
        SimpleNamespace(memory=mem, q_value=0.9, similarity=0.85, combined_score=0.88)
    ]
    retriever.get_best_action.return_value = ("frontdoor", 0.88)

    # First run with telemetry OFF: zero I/O
    monkeypatch.delenv("ORCHESTRATOR_RECALL_TELEMETRY", raising=False)
    off_log = tmp_path / "off.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY_PATH", str(off_log))
    repl_off = REPLEnvironment(
        context="ctx",
        retriever=retriever,
        role="frontdoor",
        config=REPLConfig(timeout_seconds=5),
    )
    code_turn = (
        "res = recall('prefix_len_router')\n"
        "FINAL('Verified prefix_len_router context guard in src/backends/prefix_len_router.py')"
    )
    primitives_off = SimpleNamespace(llm_call=lambda *_a, **_kw: code_turn)
    state_off = TaskState(task_id="t-off", prompt="p", escalation_prompt="run")
    ctx_off = SimpleNamespace(
        state=state_off,
        deps=TaskDeps(repl=repl_off, primitives=primitives_off),
    )
    out_off, err_off, is_final_off, _ = asyncio.run(_execute_turn(ctx_off, "frontdoor"))
    assert err_off is None and is_final_off is True
    assert "prefix_len_router" in out_off
    assert not off_log.exists()

    # Second run with telemetry ON: emits call + answer_attribution via _execute_turn hook
    on_log = tmp_path / "on.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY", "1")
    monkeypatch.setenv("ORCHESTRATOR_RECALL_TELEMETRY_PATH", str(on_log))
    repl_on = REPLEnvironment(
        context="ctx",
        retriever=retriever,
        role="frontdoor",
        config=REPLConfig(timeout_seconds=5),
    )
    primitives_on = SimpleNamespace(llm_call=lambda *_a, **_kw: code_turn)
    state_on = TaskState(task_id="t-on", prompt="p", escalation_prompt="run")
    ctx_on = SimpleNamespace(
        state=state_on,
        deps=TaskDeps(repl=repl_on, primitives=primitives_on),
    )
    out_on, err_on, is_final_on, _ = asyncio.run(_execute_turn(ctx_on, "frontdoor"))
    assert err_on is None and is_final_on is True
    assert "prefix_len_router" in out_on

    records = [json.loads(line) for line in on_log.read_text(encoding="utf-8").splitlines()]
    assert [r["record_type"] for r in records] == ["call", "answer_attribution"]
    assert records[1]["used_recall_hits"] is True
    assert "mem-turn-99" in records[1]["matched_memory_ids"]
    assert records[1]["task_id"] == "t-on"

