"""Opt-in MOBIUS-1 Flash llama.cpp 2-to-1 DM backend tests."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.typed_decisions import mobius_client as mc
from src.typed_decisions.mobius_client import (
    MobiusDecisionClient,
    MobiusDecisionError,
    active_dm_backend,
    mobius_llamacpp_backend_active,
    resolve_mobius_adapted_flag,
    resolve_mobius_dm_url,
)
from src.typed_decisions.types import Question, QuestionKind

Q = Question(id="decision", kind=QuestionKind.CHOICE, text="t", options=("accept", "escalate"))


class _Resp:
    def __init__(self, body, status=200, bad_json=False):
        self._b, self.status_code, self._bad = body, status, bad_json

    def json(self):
        if self._bad:
            raise ValueError("bad")
        return self._b


def _client(body, status=200, bad_json=False, sink=None):
    def post(url, json=None, timeout=None):
        if sink is not None:
            sink.append((url, json))
        return _Resp(body, status, bad_json)

    return MobiusDecisionClient("http://x:8198/", http_post=post)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in (
        "ORCHESTRATOR_DM_BACKEND", "ORCHESTRATOR_MOBIUS_A2_ADAPTED", "ORCHESTRATOR_MOBIUS_DM_URL",
        "ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_SIDECAR_URL", "ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_URL",
        "ORCHESTRATOR_DM_LORA_PROFILE", "ORCHESTRATOR_MOBIUS_TEMPERATURES_JSON",
        "ORCHESTRATOR_DM_POST_SPECIALIST_THRESHOLD", "ORCHESTRATOR_DM_FAST_WORKER_GATE",
        "ORCHESTRATOR_DM_ROUTE_TIER_TEMPERATURE",
        mc.ENV_MOBIUS_CALIBRATION_PATH,
        mc.ENV_MOBIUS_ABSTENTION_MAX_P,
        mc.ENV_MOBIUS_ABSTENTION_MAX_P_JSON,
    ):
        monkeypatch.delenv(n, raising=False)


def test_default_is_legacy(monkeypatch):
    assert active_dm_backend() == "llama_chat"
    assert not mobius_llamacpp_backend_active()
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "llama_chat")
    assert not mobius_llamacpp_backend_active()
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "bogus")
    assert active_dm_backend() == "llama_chat"
    from src.typed_decisions.predispatch_classifier import active_dm_lora_temperatures
    assert dict(active_dm_lora_temperatures()) == {}


def test_adapted_flag_resolution(monkeypatch):
    for r in ("routing_decider_priority", "triage", "route_tier", "post_specialist"):
        assert resolve_mobius_adapted_flag(r) is True
    assert resolve_mobius_adapted_flag("routing_decider_domain") is False
    monkeypatch.setenv("ORCHESTRATOR_MOBIUS_A2_ADAPTED", "yes")
    assert resolve_mobius_adapted_flag("routing_decider_domain") is True
    assert resolve_mobius_adapted_flag("coherence") is True


def test_url_fallback_order(monkeypatch):
    assert resolve_mobius_dm_url() == "http://127.0.0.1:8198"
    monkeypatch.setenv("ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_URL", "http://p:1")
    assert resolve_mobius_dm_url() == "http://p:1"
    monkeypatch.setenv("ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_SIDECAR_URL", "http://s:2/")
    assert resolve_mobius_dm_url() == "http://s:2"
    monkeypatch.setenv("ORCHESTRATOR_MOBIUS_DM_URL", "http://m:3")
    assert resolve_mobius_dm_url() == "http://m:3"


def test_request_shape_and_dict_logits():
    sink = []
    c = _client({"results": {"decision": {"logits": {"accept": 0.0, "escalate": 2.0}, "latency_ms": 3}}}, sink=sink)
    out = c.decide_raw("S", [Q], True, {"decision": 2.0})["decision"]
    url, body = sink[0]
    assert url == "http://x:8198/v1/mobius/decide"
    assert body == {
        "state": "S",
        "questions": [{"id": "decision", "prompt": "t", "options": ["accept", "escalate"]}],
        "adapted": True,
        "temperatures": {"decision": 2.0},
    }
    raw_e = 1 / (1 + math.exp(-2.0))
    cal_e = 1 / (1 + math.exp(-1.0))
    assert out.raw_probabilities["escalate"] == pytest.approx(raw_e)
    assert out.calibrated_probabilities["escalate"] == pytest.approx(cal_e)
    assert out.answer == "escalate"


def test_list_probs_not_double_scaled():
    c = _client({"results": {"decision": {"probabilities": [0.3, 0.7], "answer": "escalate"}}})
    out = c.decide_raw("S", [Q], False, {"decision": 5.0})["decision"]
    assert out.raw_probabilities == pytest.approx({"accept": 0.3, "escalate": 0.7})
    assert out.calibrated_probabilities == out.raw_probabilities


def test_decide_returns_decisions():
    c = _client({"results": {"decision": {"logits": [0.0, 1.0]}}})
    res = c.decide("S", [Q], True)
    d = res.decisions[0]
    assert d.value == "escalate" and d.mode == "mobius_llamacpp" and d.confidence == max(d.probabilities.values())
    assert not res.failures


@pytest.mark.parametrize(
    "body,status,bad",
    [
        ({"results": {}}, 200, False),
        ({"results": {"decision": {"logits": [0.0, 1.0], "answer": "zzz"}}}, 200, False),
        ({"results": {"decision": {"logits": [0.0, float("nan")]}}}, 200, False),
        ({"results": {"decision": {"logits": [0.0]}}}, 200, False),
        ({"results": {"decision": {}}}, 200, False),
        ({}, 500, False),
        (None, 200, True),
    ],
)
def test_fail_closed(body, status, bad):
    with pytest.raises(MobiusDecisionError):
        _client(body, status, bad).decide_raw("S", [Q], True)


def test_max_p_abstains_using_calibrated_probabilities(monkeypatch):
    question = replace(Q, options=(*Q.options, "unknown"))
    client = _client({"results": {Q.id: {"logits": [0.0, 2.0, 0.0]}}})
    monkeypatch.setenv(mc.ENV_MOBIUS_ABSTENTION_MAX_P_JSON, '{"decision": 0.5}')
    kwargs = {"temperatures": {Q.id: 2.0}, "abstention_thresholds": {Q.id: 0.7}}

    raw = client.decide_raw("S", [question], True, **kwargs)[Q.id]
    assert max(raw.calibrated_probabilities.values()) < 0.7 < max(raw.raw_probabilities.values())
    assert raw.answer == "unknown"
    assert raw.abstained_by_max_p is True
    assert raw.abstention_threshold == 0.7
    assert client.decide("S", [question], True, **kwargs).decisions[0].value == "unknown"


@pytest.mark.parametrize(
    ("options", "probabilities", "threshold"),
    [
        (("yes", "no", "unknown"), [0.625, 0.25, 0.125], 0.625),
        (("yes", "no", "unknown"), [0.625, 0.25, 0.125], 0.5),
        (("yes", "no"), [0.6, 0.4], 0.7),
    ],
)
def test_max_p_keeps_argmax(options, probabilities, threshold):
    question = replace(Q, options=options)
    client = _client({"results": {Q.id: {"probabilities": probabilities}}})
    raw = client.decide_raw(
        "S", [question], True, abstention_thresholds={"*": threshold}
    )[Q.id]
    assert raw.answer == "yes"
    assert raw.abstained_by_max_p is False


def test_calibration_file_and_environment_precedence(monkeypatch, tmp_path):
    path = tmp_path / "validation_calibration.json"
    path.write_text(
        json.dumps(
            {
                "temperatures": {"route_tier": 2.5},
                "abstention_max_p_threshold": 0.65,
                "abstention_max_p_thresholds": {"route_tier": 0.7, "invalid": 2},
                "per_head": {
                    "thinking_tier": {"temperature": 3.0, "abstention_max_p_threshold": 0.75}
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(mc.ENV_MOBIUS_CALIBRATION_PATH, str(path))

    assert mc.mobius_temperatures()["route_tier"] == 2.5
    assert mc.mobius_temperatures()["thinking_tier"] == 3.0
    assert mc.mobius_abstention_thresholds() == {
        "*": 0.65,
        "route_tier": 0.7,
        "thinking_tier": 0.75,
    }

    monkeypatch.setenv(mc.ENV_MOBIUS_TEMPERATURES_JSON, '{"route_tier": 3.5}')
    monkeypatch.setenv(mc.ENV_MOBIUS_ABSTENTION_MAX_P_JSON, '{"route_tier": 0.8, "*": 0.85}')
    monkeypatch.setenv(mc.ENV_MOBIUS_ABSTENTION_MAX_P, "0.9")
    assert mc.mobius_temperatures()["route_tier"] == 3.5
    assert mc.mobius_abstention_thresholds() == {
        "*": 0.9,
        "route_tier": 0.8,
        "thinking_tier": 0.75,
    }


def test_temperature_overrides(monkeypatch):
    assert mc.mobius_temperatures()["route_tier"] == 1.2240
    monkeypatch.setenv("ORCHESTRATOR_MOBIUS_TEMPERATURES_JSON", '{"route_tier": 3.5}')
    assert mc.mobius_temperatures()["route_tier"] == 3.5
    monkeypatch.setenv("ORCHESTRATOR_DM_ROUTE_TIER_TEMPERATURE", "4.0")
    assert mc.mobius_temperatures()["route_tier"] == 4.0


def test_transition_gate_mobius_exact_and_fail_open(monkeypatch):
    from src.typed_decisions import transition_gates as tg

    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    assert tg._fast_worker_gate_defaults() == ("enforce", 0.78)
    assert tg.post_specialist_threshold() == 0.68
    assert tg.post_specialist_temperature() == 2.1504
    sink = []

    def post(url, json=None, timeout=None):
        sink.append((url, json))
        return _Resp({"results": {"decision": {"logits": [0.0, 2.0]}}})

    monkeypatch.setattr(mc.MobiusDecisionClient, "__init__", _init_with(post))
    r = tg._run_gate(
        edge="post_frontdoor", mode="enforce", questions=tg.POST_FRONTDOOR_QUESTIONS, state={"a": 1},
        esc_label="escalate", safe_label="accept", threshold=0.5, timeout_s=1.0, client=None, temperature=2.0,
    )
    assert sink[0][1]["adapted"] is True and sink[0][1]["temperatures"] == {"decision": 2.0}
    assert r.raw_p_escalate == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert r.p_escalate == pytest.approx(1 / (1 + math.exp(-1.0)))
    assert r.should_escalate and r.error is None

    def boom(url, json=None, timeout=None):
        raise OSError("down")

    monkeypatch.setattr(mc.MobiusDecisionClient, "__init__", _init_with(boom))
    r = tg._run_gate(
        edge="post_frontdoor", mode="enforce", questions=tg.POST_FRONTDOOR_QUESTIONS, state={},
        esc_label="escalate", safe_label="accept", threshold=0.5, timeout_s=1.0, client=None,
    )
    assert r.reason == "error_fail_open" and not r.should_escalate and r.decision == "accept"


def _init_with(post):
    def init(self, base_url=None, timeout_s=5.0, http_post=None):
        self.base_url = (base_url or "http://x").rstrip("/")
        self.timeout_s = timeout_s
        self._http_post = post

    return init


def test_sidecar_profile_url_single_port(monkeypatch):
    from src.typed_decisions.sidecar_profiles import ELEPHANT1_PROFILE, KNOWLINE4B_PROFILE

    legacy = (ELEPHANT1_PROFILE.resolved_url({}), KNOWLINE4B_PROFILE.resolved_url({}))
    assert ":8198" not in legacy[0]
    env = {"ORCHESTRATOR_DM_BACKEND": "mobius_llamacpp"}
    assert ELEPHANT1_PROFILE.resolved_url(env) == "http://127.0.0.1:8198"
    assert KNOWLINE4B_PROFILE.resolved_url(env) == "http://127.0.0.1:8198"
    env2 = {**env, ELEPHANT1_PROFILE.url_env: "http://explicit:9"}
    assert ELEPHANT1_PROFILE.resolved_url(env2) == "http://explicit:9"


def _gate_patch(monkeypatch, calls, fail_at=None):
    from src.typed_decisions import predispatch_classifier as pc

    def decide(self, state, questions, adapted, temperatures=None):
        calls.append((adapted, dict(temperatures or {}), [q.id for q in questions]))
        if fail_at is not None and len(calls) == fail_at:
            raise MobiusDecisionError("boom")
        from src.typed_decisions.types import Decision
        decs = []
        for q in questions:
            first = "simple_worker" if q.id == "route_tier" else q.options[0]
            probs = {o: (0.55 if o == first else 0.45 / (len(q.options) - 1)) for o in q.options}
            decs.append(Decision(q.id, q.kind, first, probs, 0.55, "mobius_llamacpp"))
        return SimpleNamespace(decisions=tuple(decs), failures=())

    monkeypatch.setattr(MobiusDecisionClient, "decide", decide)
    return pc


def test_pre_routing_gate_two_pass_single_port(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    calls = []
    pc = _gate_patch(monkeypatch, calls)
    out = pc.run_pre_routing_gate("hello world", "", timeout_s=5.0)
    assert out["decision_model_used"] is True
    assert len(calls) == 2  # borderline simple_worker (0.55 < tiebreak) -> A2 tiebreak
    assert calls[0][0] is True and calls[1][0] is False
    assert calls[0][1]["route_tier"] == 1.2240
    assert {c["role"] for c in out["decision_model_gate"]["catalogues"]} == {
        "routing_decider_priority", "routing_decider_domain"}
    assert "elephant_invoked" in out["decision_model_telemetry"]


def test_pre_routing_gate_a2_error_preserves_a1(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    pc = _gate_patch(monkeypatch, [], fail_at=2)
    out = pc.run_pre_routing_gate("hello world", "", timeout_s=5.0)
    assert out["decision_model_gate"]["tiebreak_fallback"] == "knowline_preserved"


def test_pre_routing_gate_a1_error_opens(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    pc = _gate_patch(monkeypatch, [], fail_at=1)
    out = pc.run_pre_routing_gate("hello world", "", timeout_s=5.0)
    assert out["decision_model_used"] is False
    assert out["decision_model_fallback_reason"] == "MobiusDecisionError"


# ---- stack topology -------------------------------------------------------

def _stack():
    import scripts.server.orchestrator_stack as st
    return st


def test_stack_retirement_only_when_active(monkeypatch):
    st = _stack()
    assert not st.is_aux_service_retired("routing_decider_domain")
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    assert st.is_aux_service_retired("routing_decider_domain")
    assert not st.is_aux_service_retired("routing_decider_priority")
    assert st.start_aux_service("routing_decider_domain") is None


def test_stack_launch_mobius_and_legacy(monkeypatch):
    st = _stack()
    svc = st.AUX_SERVICES["routing_decider_priority"]
    legacy_argv, _, _ = st._resolve_aux_launch(svc)
    assert "KnowLine" in " ".join(legacy_argv)
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    svc = svc._replace(argv=(*svc.argv, "--batch-size=512", "--ubatch-size", "256"))
    argv, _, _ = st._resolve_aux_launch(svc)
    assert argv[argv.index("-m") + 1].endswith("mobius-1-flash-BF16.gguf")
    assert argv[argv.index("--lora") + 1].endswith("mobius-1-flash-dm-v6.1-lora-f16.gguf")
    assert argv.count("-c") == 1 and argv[argv.index("-c") + 1] == "4096"
    for redundant in ("-b", "--batch-size", "-ub", "--ubatch-size"):
        assert redundant not in argv
    assert "--batch-size=512" not in argv
    assert "--ubatch-size" not in argv
    assert "KnowLine" not in " ".join(argv)
    env = st._build_aux_env(svc, [])
    assert "LLAMA_QWEN35_EULER_LOOP" not in env
    monkeypatch.undo()
    assert "LLAMA_QWEN35_EULER_LOOP" in st._build_aux_env(svc, [])


def test_stack_zero_gemma_enforced(monkeypatch):
    from src.registry.registry_validator import ZeroGemmaViolationError

    st = _stack()
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    monkeypatch.setenv("ORCHESTRATOR_MOBIUS_MODEL_PATH", "/m/gemma-4-26b.gguf")
    with pytest.raises(ZeroGemmaViolationError):
        st._resolve_aux_launch(st.AUX_SERVICES["routing_decider_priority"])


# ---- live lineup ----------------------------------------------------------

def test_live_lineup_2to1_no_drift(monkeypatch):
    from pathlib import Path
    from src.runtime import live_lineup as ll

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    mp = "/m/mobius_1_flash/gguf/mobius-1-flash-Q4_K_M.gguf"
    out = ll.build_live_lineup(
        root, progress_dir=root / "nonexistent_progress",
        probe_fn=lambda p: {"model_path": mp} if p == 8198 else None,
        proc_fn=lambda: {8198: {"model_path": mp, "pid": 1}},
        now_ts=1.0,
    )
    assert out["dm_backend"] == "mobius_llamacpp" and out["retired_ports"] == [8197]
    assert set(out["ports"]["8198"]["roles"]) >= {"routing_decider_priority", "routing_decider_domain"}
    assert out["roles"]["routing_decider_domain"]["shared_2to1"] is True
    assert not [d for d in out["drift"] if d["port"] in (8197, 8198)]
