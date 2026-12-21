"""Wave CK-1: DM LoRA ingress alignment and native transition gates."""

import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate
from src.typed_decisions import transition_gates as tg


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in (
        "ORCHESTRATOR_DM_LORA_ENABLED",
        "ORCHESTRATOR_DM_LORA_TEMPERATURE",
        "ORCHESTRATOR_DM_POST_FRONTDOOR_GATE",
        "ORCHESTRATOR_DM_POST_SPECIALIST_GATE",
        "ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD",
        "ORCHESTRATOR_DM_POST_SPECIALIST_THRESHOLD",
    ):
        monkeypatch.delenv(k, raising=False)


def _fake_client():
    return SimpleNamespace(tokenize=lambda t: [1])


def _patch_native(monkeypatch, probs, label="x"):
    res = SimpleNamespace(
        failures=(),
        decisions=[SimpleNamespace(question_id="decision", value=label, probabilities=probs)],
    )
    run = Mock(return_value=res)
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    return run


def test_calibration_softens_monotonically():
    probs = {"a": 0.97, "b": 0.02, "c": 0.01}
    cal = gate.calibrate_probs_temperature(probs, 2.6)
    assert math.isclose(sum(cal.values()), 1.0)
    assert cal["a"] < probs["a"]
    assert cal["b"] > probs["b"]
    assert cal["a"] > cal["b"] > cal["c"]
    prev = 1.0
    for t in (1.0, 1.5, 2.6, 5.0):
        cur = gate.calibrate_probs_temperature(probs, t)["a"]
        assert cur <= prev + 1e-12
        prev = cur
    assert gate.calibrate_probs_temperature({"a": 0.0, "b": 1.0}, 2.6)["a"] >= 0.0


def test_env_helpers(monkeypatch):
    assert gate._dm_lora_enabled() is False
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_ENABLED", "On")
    assert gate._dm_lora_enabled() is True
    assert gate._dm_lora_temperature() == 2.12
    assert tg.dm_lora_temperature() == 2.12
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "99")
    assert gate._dm_lora_temperature() == 10.0
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "0.1")
    assert tg.dm_lora_temperature() == 0.5


def _route_answer(tier_probs):
    return SimpleNamespace(
        failures=(),
        decisions=[
            SimpleNamespace(
                question_id="route_tier",
                value="simple_worker",
                probabilities={"simple_worker": 0.9},
                confidence=0.9,
            ),
            SimpleNamespace(
                question_id="thinking_tier",
                value="none",
                probabilities=tier_probs,
                confidence=0.9,
            ),
        ],
    )


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_classifier_header_only_knowline(monkeypatch, enabled):
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_ENABLED", enabled)
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    run = Mock(return_value=_route_answer({"none": 0.9, "concise": 0.07, "deep": 0.03}))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("hello?", "")
    assert result["decision_model_used"]
    first = run.call_args_list[0].kwargs
    cat = result["decision_model_gate"]["catalogues"][0]
    if enabled == "1":
        assert first["header"] is False
        assert cat["dm_lora_enabled"] is True
        assert cat["dm_lora_temperature"] == 2.12
        assert math.isclose(sum(cat["thinking_tier_probs_cal"].values()), 1.0)
        assert cat["thinking_tier_probs_cal"]["none"] < 0.9
    else:
        assert "header" not in first
        assert "dm_lora_enabled" not in cat
    for call in run.call_args_list[1:]:  # elephant never gets header=False
        assert "header" not in call.kwargs


def test_gates_off_returns_none():
    assert tg.evaluate_post_frontdoor_gate(request_text="q", candidate_answer="a") is None
    assert tg.evaluate_post_specialist_gate(request_text="q", candidate_answer="a") is None


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_frontdoor_modes_and_state(monkeypatch, mode):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", mode)
    run = _patch_native(monkeypatch, {"accept": 0.1, "escalate": 0.9})
    r = tg.evaluate_post_frontdoor_gate(
        request_text="R" * 3000,
        candidate_answer="C" * 1000,
        uncertainty_score=0.4,
        client=_fake_client(),
    )
    assert r.mode == mode and r.edge == "post_frontdoor"
    assert r.should_escalate and r.decision == "escalate"
    assert r.raw_p_escalate == 0.9 and r.p_escalate < 0.9
    kw = run.call_args.kwargs
    assert kw["header"] is False
    assert kw["questions"] is tg.POST_FRONTDOOR_QUESTIONS
    state = json.loads(kw["state"])
    assert state["answer_chars"] == 1000
    assert len(state["request"]) == 400 + 5 + 400
    assert " ... " in state["candidate_answer"]
    assert "mean_logprob" not in state
    assert list(state) == sorted(state)


def test_frontdoor_threshold_boundary(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", "enforce")
    _patch_native(monkeypatch, {"accept": 0.3, "escalate": 0.7})
    cal = gate.calibrate_probs_temperature({"accept": 0.3, "escalate": 0.7}, 2.6)["escalate"]
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD", repr(cal))
    kw = dict(request_text="q", candidate_answer="a", client=_fake_client())
    assert tg.evaluate_post_frontdoor_gate(**kw).should_escalate
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD", "0.99")
    assert not tg.evaluate_post_frontdoor_gate(**kw).should_escalate
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD", "5")
    assert tg.post_frontdoor_threshold() == 0.99


def test_temperature_changes_result(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPECIALIST_GATE", "shadow")
    _patch_native(monkeypatch, {"finalize": 0.1, "reinvestigate": 0.9})
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "1.0")
    hot = tg.evaluate_post_specialist_gate(
        request_text="q", candidate_answer="a", client=_fake_client()
    )
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "5.0")
    cool = tg.evaluate_post_specialist_gate(
        request_text="q", candidate_answer="a", client=_fake_client()
    )
    assert hot.p_escalate > cool.p_escalate
    assert hot.edge == "post_specialist" and hot.decision == "reinvestigate"
    assert cool.decision == "finalize" and not cool.should_escalate
    assert tg.POST_SPECIALIST_QUESTIONS[0].options == ("finalize", "reinvestigate")


def test_specialist_state_includes_specialist(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPECIALIST_GATE", "enforce")
    run = _patch_native(monkeypatch, {"finalize": 0.5, "reinvestigate": 0.5})
    tg.evaluate_post_specialist_gate(request_text="q", candidate_answer="a", client=_fake_client())
    assert json.loads(run.call_args.kwargs["state"])["specialist"] == "coder_escalation"


@pytest.mark.parametrize(
    ("fn", "env", "safe"),
    [
        (tg.evaluate_post_frontdoor_gate, "ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", "accept"),
        (tg.evaluate_post_specialist_gate, "ORCHESTRATOR_DM_POST_SPECIALIST_GATE", "finalize"),
    ],
)
def test_fail_open(monkeypatch, fn, env, safe):
    monkeypatch.setenv(env, "enforce")
    monkeypatch.setattr(native, "run_typed_decisions_native", Mock(side_effect=RuntimeError("boom")))
    r = fn(request_text="q", candidate_answer="a", client=_fake_client())
    assert r.decision == safe and not r.should_escalate
    assert r.reason == "error_fail_open" and r.error == "boom"


def test_head_tail():
    assert tg._head_tail("abc", 10) == "abc"
    assert tg._head_tail("a" * 20, 10) == "aaaaa ... aaaaa"


def test_render_binary_native_prompt():
    q = tg.POST_FRONTDOOR_QUESTIONS[0]
    p = tg._render_binary_native_prompt('{"a":1}', q)
    assert "STATE:\n" in p and "QUESTION SEQUENCE:\n" in p
    assert "A = accept | B = escalate" in p
    assert p.endswith("\ndecision: ")


def test_softmax_binary_logprobs():
    raw, cal = tg._softmax_binary_logprobs(-5.297, -0.005, 2.60)
    assert raw == pytest.approx(0.9950, abs=1e-3)
    assert cal == pytest.approx(0.8845, abs=1e-3)


def _gate_kw():
    return dict(request_text="q", candidate_answer="a")


@pytest.mark.parametrize("thr,esc", [("0.90", False), ("0.80", True)])
def test_gate_direct_logprobs_threshold(monkeypatch, thr, esc):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", "enforce")
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD", thr)
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "2.60")
    monkeypatch.setattr(tg, "_query_direct_binary_logprobs", lambda *a, **k: (-5.297, -0.005))
    r = tg.evaluate_post_frontdoor_gate(**_gate_kw())
    assert r.should_escalate is esc
    assert r.p_escalate == pytest.approx(0.8845, abs=1e-3)


def test_direct_missing_class_floor(monkeypatch):
    resp = Mock()
    resp.json.return_value = {
        "completion_probabilities": [
            {"top_logprobs": [{"token": " A", "logprob": -0.1}, {"token": "x", "logprob": -7.0}]}
        ]
    }
    import httpx

    monkeypatch.setattr(httpx, "post", lambda *a, **k: resp)
    assert tg._query_direct_binary_logprobs("http://h", "p", 1.0) == (-0.1, -9.0)


def test_direct_none_falls_back(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", "enforce")
    monkeypatch.setattr(tg, "_query_direct_binary_logprobs", lambda *a, **k: None)
    run = _patch_native(monkeypatch, {"escalate": 0.7, "accept": 0.3})
    monkeypatch.setattr(native, "PrefixCachedSidecar", lambda *a, **k: _fake_client())
    tg.evaluate_post_frontdoor_gate(**_gate_kw())
    assert run.called


def test_post_frontdoor_arch_threshold(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", raising=False)
    assert tg.post_frontdoor_arch_threshold() == 0.99
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", "0.1")
    assert tg.post_frontdoor_arch_threshold() == 0.50
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", "5")
    assert tg.post_frontdoor_arch_threshold() == 0.99
    monkeypatch.delenv("ORCHESTRATOR_DM_POST_SPECIALIST_THRESHOLD", raising=False)
    assert tg.post_specialist_threshold() == 0.78


def test_post_specialist_max_busy(monkeypatch):
    key = "ORCHESTRATOR_DM_POST_SPECIALIST_MAX_BUSY"
    monkeypatch.delenv(key, raising=False)
    assert tg.post_specialist_max_busy() == 3
    for value, expected in [("0", 1), ("9", 5), ("invalid", 3)]:
        monkeypatch.setenv(key, value)
        assert tg.post_specialist_max_busy() == expected
