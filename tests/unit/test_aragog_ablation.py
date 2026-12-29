import json
from itertools import product

import pytest

from src.routing.aragog_ablation import (
    ARMS,
    CallOption,
    WorkflowTrace,
    audit_role_ladder,
    compare_wal,
    main,
)
from src.routing.cache_affinity import SlotPrefixSnapshot
from src.routing.decoupled_utility import CapabilityEstimate, HardwareCostModel, select_aragog_role


def _snapshot(port, busy):
    return SlotPrefixSnapshot(f"http://localhost:{port}", 0, busy, "", 0, 0, (), 0, 0.0)


def test_selector_gates_accuracy_and_uses_live_slots():
    capabilities = {
        "frontdoor": CapabilityEstimate(0.90, 100),
        "worker_fast": CapabilityEstimate(0.88, 100),
        "coder_escalation": CapabilityEstimate(0.87, 0),
    }
    cost = HardwareCostModel().with_role("worker_fast", total_slots=1)
    kwargs = dict(prompt_tokens=0, cost_model=cost)
    slots = {
        "frontdoor": [_snapshot(8070, False)],
        "worker_fast": [_snapshot(8102, False)],
        "coder_escalation": [_snapshot(8083, False)],
    }
    assert select_aragog_role(capabilities, slot_snapshots_by_role=slots, **kwargs) == "frontdoor"
    assert (
        select_aragog_role(capabilities, slot_snapshots_by_role=slots, enabled=True, **kwargs)
        == "worker_fast"
    )
    slots["worker_fast"] = [_snapshot(8102, True)]
    assert (
        select_aragog_role(capabilities, slot_snapshots_by_role=slots, enabled=True, **kwargs)
        == "frontdoor"
    )
    assert select_aragog_role(capabilities, enabled=True, **kwargs) == "frontdoor"


def test_selector_ties_and_deadline():
    capabilities = {
        "coder_escalation": CapabilityEstimate(0.9),
        "architect_critic": CapabilityEstimate(0.9),
        "architect_general": CapabilityEstimate(0.91),
    }
    slots = {
        "coder_escalation": [_snapshot(8083, False)],
        "architect_critic": [_snapshot(8083, False)],
    }
    kwargs = dict(
        prompt_tokens=0, cost_model=HardwareCostModel(), enabled=True, slot_snapshots_by_role=slots
    )
    assert select_aragog_role(capabilities, **kwargs) == "architect_critic"
    ticks = iter([0.0, 0.0, 0.002])
    assert (
        select_aragog_role(capabilities, deadline_ema_ms=1, clock=lambda: next(ticks), **kwargs)
        == "architect_general"
    )
    assert select_aragog_role({}, **kwargs) is None


_CONFIG = {
    "role_ladder": ("a", "b", "c"),
    "static_latency_ms": {"a": 5, "b": 10, "c": 20},
    "fixed_roles": ("c", "c"),
}


def _traces(b_score=0.99):
    call = {"a": CallOption(0.99, 5, 6), "b": CallOption(1, 10, 4), "c": CallOption(1, 1, 30)}
    outcomes = {roles: b_score if "b" in roles else 1.0 for roles in product(call, repeat=2)}
    return tuple(WorkflowTrace(i * 5, (call, call), outcomes) for i in range(4))


@pytest.mark.parametrize(("b_score", "freeze"), [(0.99, True), (0.95, False)])
def test_comparator_arms_load_and_stop_rule(b_score, freeze):
    traces = _traces(b_score)
    receipt = compare_wal(traces, **_CONFIG)
    assert receipt == compare_wal(traces, **_CONFIG)
    assert receipt["stop_rule"]["freeze_per_call_adaptation"] is freeze
    light = receipt["loads"]["light"]["arms"]
    contended = receipt["loads"]["contended"]["arms"]
    assert tuple(light) == tuple(contended) == ARMS
    assert light["hw_router"]["role_calls"] == {"a": 8}
    assert light["per_input_flops"]["role_calls"] == {"c": 8}
    assert light["per_workflow_fixed"]["role_calls"] == {"c": 8}
    assert light["per_input_plus"]["role_calls"] == {"b": 8}
    assert contended["per_input_plus_plus"] != contended["per_input_plus"]
    assert contended["jsq"] != contended["hw_router"]
    assert (
        contended["hw_router"]["mean_workflow_latency_ms"]
        > light["hw_router"]["mean_workflow_latency_ms"]
    )


@pytest.mark.parametrize(
    ("count", "drop", "license_pruning"), [(20, 0.02, True), (19, 0.02, False), (20, 0.03, False)]
)
def test_audit_thresholds(count, drop, license_pruning):
    call = {"a": CallOption(1, 1, 1), "b": CallOption(1, 1, 1)}
    traces = [
        WorkflowTrace(i, (call, call), {("a", "a"): 1, ("b", "a"): 1 - drop if i == 0 else 1})
        for i in range(count)
    ]
    audit = audit_role_ladder(traces, ("a", "b"))
    assert audit["comparisons"] == count
    assert audit["violation_rate"] == 1 / count
    assert audit["mean_drop_pp"] == pytest.approx(drop * 100)
    assert audit["license_monotone_pruning"] is license_pruning


def test_audit_ignores_multi_call_changes_and_requires_evidence():
    trace = _traces()[0]
    sparse = WorkflowTrace(0, trace.calls, {("a", "a"): 1, ("b", "b"): 0})
    audit = audit_role_ladder([sparse], _CONFIG["role_ladder"])
    assert audit["comparisons"] == 0
    assert audit["license_monotone_pruning"] is False
    with pytest.raises(ValueError, match="no outcome"):
        compare_wal([sparse], **_CONFIG)


def test_json_receipt_from_frozen_wal(tmp_path, monkeypatch, capsys):
    from dataclasses import asdict

    wal = tmp_path / "frozen.jsonl"
    traces = _traces()
    with wal.open("w") as stream:
        print(json.dumps(_CONFIG), file=stream)
        for trace in traces:
            print(
                json.dumps(
                    {
                        "arrival_ms": trace.arrival_ms,
                        "calls": [
                            {role: asdict(option) for role, option in call.items()}
                            for call in trace.calls
                        ],
                        "outcomes": [
                            {"roles": roles, "score": score}
                            for roles, score in trace.outcomes.items()
                        ],
                    }
                ),
                file=stream,
            )
    monkeypatch.setattr("sys.argv", ["aragog_ablation", str(wal)])
    main()
    assert json.loads(capsys.readouterr().out) == compare_wal(traces, **_CONFIG)
