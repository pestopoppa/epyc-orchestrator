"""Wave A routing and prefix-cache contracts; all inference is mocked."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.autopilot.north_star_telemetry import compute_north_star_metrics
from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as routing
from src.features import Features, set_features
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate


@pytest.fixture(autouse=True)
def reset_features():
    set_features(Features())
    yield
    set_features(None)


def answer(tier="easy", abstention="known"):
    choice = {"easy": "simple_worker", "medium": "hard_code_math", "hard": "architect_consult"}.get(
        tier, tier
    )
    if abstention == "unknown":
        choice = "uncertain"
    return SimpleNamespace(
        failures=(),
        decisions=[SimpleNamespace(question_id="route_tier", value=choice)],
    )


def test_flags_default_off_and_env(monkeypatch):
    from src.features import get_features

    assert not Features().decision_model_pre_routing
    assert not Features().decision_model_prefix_cache
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_PRE_ROUTING", "1")
    assert get_features().decision_model_pre_routing


def test_prefix_stability_and_legacy_bytes():
    questions = gate._ROUTING_GATE_QUESTIONS
    legacy = native.build_native_prompt("one", questions)
    assert legacy == native.build_native_prompt("one", questions, prefix_stable=False)
    assert legacy.index("STATE:") < legacy.index("QUESTION SEQUENCE:")
    first = native.build_native_prompt("one", questions, prefix_stable=True)
    second = native.build_native_prompt("x" * 5000, questions, prefix_stable=True)
    assert first.split("STATE:")[0] == second.split("STATE:")[0]
    assert first.index("candidates:") < first.index("STATE:")
    assert len(second.split("STATE:\n")[1].rstrip("\n")) == 1500


@pytest.mark.parametrize("port", [8197, 8198])
def test_native_transport_pins_cache_and_slot(monkeypatch, port):
    post = Mock(return_value={"content": "ok", "completion_probabilities": []})
    client = native.PrefixCachedSidecar(f"http://localhost:{port}", timeout_s=0.6)
    monkeypatch.setattr(client, "_post", post)
    assert client.llm_call("prompt", role="ignored", n_tokens=2, grammar="g") == "ok"
    path, payload = post.call_args.args
    assert path == "/completion"
    assert payload["cache_prompt"] is True
    assert payload["id_slot"] == 0
    assert payload["n_predict"] == 2
    assert "role" not in payload


@pytest.mark.parametrize("tier,target", [("easy", "frontdoor"), ("medium", "coder_escalation")])
def test_fast_gate_single_native_catalogue(monkeypatch, tier, target):
    run = Mock(return_value=answer(tier))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("question")
    assert result["decision_model_used"]
    assert result["decision_model_gate"]["role"] == target
    assert run.call_count == 1
    assert run.call_args.kwargs["role"] == "routing_decider_priority"
    assert run.call_args.kwargs["questions"] == gate._ROUTING_GATE_QUESTIONS
    assert len(run.call_args.kwargs["state"]) <= 1500


@pytest.mark.parametrize("tier,abstention", [("hard", "known"), ("easy", "unknown")])
def test_hard_or_abstain_uses_elephant_tiebreak(monkeypatch, tier, abstention):
    run = Mock(side_effect=[answer(tier, abstention), answer("medium")])
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("question")
    assert result["decision_model_gate"]["role"] == "coder_escalation"
    assert run.call_args.kwargs["role"] == "routing_decider_domain"
    assert result["decision_model_decisions"] == 2


def test_persistent_abstention_consults_architect(monkeypatch):
    monkeypatch.setattr(
        native, "run_typed_decisions_native", Mock(return_value=answer("easy", "unknown"))
    )
    assert gate.run_pre_routing_gate("q")["decision_model_gate"]["role"] == "architect_general"


@pytest.mark.parametrize(
    "response",
    [
        answer("bad"),
        SimpleNamespace(failures=("parse",)),
        SimpleNamespace(failures=(), decisions=[]),
    ],
)
def test_malformed_native_fails_open(monkeypatch, response):
    monkeypatch.setattr(native, "run_typed_decisions_native", Mock(return_value=response))
    result = gate.run_pre_routing_gate("q")
    assert not result["decision_model_used"]
    assert result["decision_model_fallback_reason"] == "ValueError"


def test_transport_error_fails_open(monkeypatch):
    monkeypatch.setattr(native, "run_typed_decisions_native", Mock(side_effect=OSError))
    assert gate.run_pre_routing_gate("q")["decision_model_fallback_reason"] == "OSError"


def test_whole_gate_timeout_and_busy_fail_open(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        release.wait(1)
        return answer()

    monkeypatch.setattr(native, "run_typed_decisions_native", slow)
    try:
        result = gate.run_pre_routing_gate("q", timeout_s=0.02)
        assert entered.is_set()
        assert result["decision_model_fallback_reason"] == "timeout"
        assert result["decision_model_elapsed_ms"] < 300
        assert gate.run_pre_routing_gate("q")["decision_model_fallback_reason"] == "busy"
    finally:
        release.set()
        # Synchronize with the worker's finally before another test starts.
        assert gate._ROUTING_GATE_LOCK.acquire(timeout=1)
        gate._ROUTING_GATE_LOCK.release()


def route(monkeypatch, **request_kwargs):
    monkeypatch.setattr(routing, "_needs_long_context", lambda *a: (False, "fits"))
    request = ChatRequest(prompt="hello", **request_kwargs)
    task_ir = {}
    telemetry = {}
    result = routing.select_initial_route(
        request,
        SimpleNamespace(hybrid_router=None),
        task_ir,
        False,
        {},
        classify_and_route=lambda *a, **k: ("frontdoor", "rules"),
        decision_model_telemetry=telemetry,
    )
    assert "decision_model_telemetry" not in task_ir
    return result, telemetry


def test_disabled_gate_never_called(monkeypatch):
    run = Mock(side_effect=AssertionError("gate called"))
    monkeypatch.setattr(gate, "run_pre_routing_gate", run)
    assert route(monkeypatch)[0][1] == "rules"
    run.assert_not_called()


def test_gate_applies_before_incumbent_classifier(monkeypatch):
    set_features(Features(decision_model_pre_routing=True))
    meta = {"decision_model_used": True, "decision_model_gate": {"role": "coder_escalation"}}
    monkeypatch.setattr(gate, "run_pre_routing_gate", Mock(return_value=meta))
    result, task_ir = route(monkeypatch)
    assert result[:2] == (["coder_escalation"], "decision_model_pre_routing")
    assert task_ir == meta


def test_gate_failure_preserves_incumbent(monkeypatch):
    set_features(Features(decision_model_pre_routing=True))
    monkeypatch.setattr(gate, "run_pre_routing_gate", lambda *a, **k: {"decision_model_used": False})
    assert route(monkeypatch)[0][:2] == (["frontdoor"], "rules")


def test_forced_role_bypasses_gate(monkeypatch):
    set_features(Features(decision_model_pre_routing=True))
    run = Mock(side_effect=AssertionError("gate called"))
    monkeypatch.setattr(gate, "run_pre_routing_gate", run)
    assert route(monkeypatch, force_role="coder_escalation")[0][1] == "forced"
    run.assert_not_called()


def test_live_metadata_reaches_north_star():
    metadata = {"decision_model_decisions": 1, "total_orchestration_decisions": 1}
    for payload in (
        {"routing_meta": metadata},
        {"question_results": [{"details": {"routing_meta": metadata}}]},
    ):
        assert compute_north_star_metrics(payload).decision_model_coverage_pct == 100
    metadata["decision_model_decisions"] = 0
    assert compute_north_star_metrics({"routing_meta": metadata}).decision_model_coverage_pct == 0


def test_real_native_gate_uses_prefix_layout_and_probability_rows(monkeypatch):
    requests = []
    vocab = {}

    def post(client, path, payload):
        if path == "/tokenize":
            text = payload["content"]
            return {"tokens": [vocab.setdefault(text, len(vocab) + 10)]}
        requests.append(payload)
        layout = client._last_native_layout
        rows = [{} for _ in range(layout["n_tokens"])]
        for position in layout["positions"]:
            candidate = position["candidates"][0]
            token_id = candidate["token_ids"][0]
            rows[position["row_index"]] = {
                "id": token_id,
                "top_probs": [{"id": token_id, "prob": 1.0}],
            }
        return {"content": "ok", "completion_probabilities": rows}

    monkeypatch.setattr(native.PrefixCachedSidecar, "_post", post)
    result = gate.run_pre_routing_gate("question")
    assert result["decision_model_used"]
    assert result["decision_model_gate"]["role"] == "frontdoor"
    assert len(requests) == 1
    assert requests[0]["prompt"].index("QUESTION SEQUENCE:") < requests[0]["prompt"].index("STATE:")
    assert requests[0]["cache_prompt"] is True
    assert requests[0]["id_slot"] == 0


def test_routing_log_includes_live_gate_counts():
    state = SimpleNamespace(
        progress_logger=Mock(), llm_primitives=None, hybrid_router=None, registry=None
    )
    task_ir = {
        "decision_model_telemetry": {
            "decision_model_decisions": 1,
            "total_orchestration_decisions": 1,
        }
    }
    routing.log_routing_start(
        ChatRequest(prompt="hello"),
        state,
        "task",
        task_ir,
        ["frontdoor"],
        "decision_model_pre_routing",
        {},
        0,
        "low",
        "",
        0,
        "low",
        0,
        "worker",
        decision_model_telemetry=task_ir["decision_model_telemetry"],
    )
    metadata = state.progress_logger.log_task_started.call_args.kwargs["routing_meta"]
    assert compute_north_star_metrics({"routing_meta": metadata}).decision_model_coverage_pct == 100


@pytest.mark.parametrize("role", ["routing_decider_priority", "routing_decider_domain"])
def test_opt_in_native_option_c_routes_use_cached_prefix(monkeypatch, role):
    set_features(Features(decision_model_prefix_cache=True))
    captured = []
    observer = SimpleNamespace(llm_call=Mock(side_effect=AssertionError("uncached call")))
    vocab = {}

    def tokenize(text):
        return [vocab.setdefault(text, len(vocab) + 10)]

    def post(client, path, payload):
        captured.append(payload)
        layout = client._last_native_layout
        rows = [{} for _ in range(layout["n_tokens"])]
        for position in layout["positions"]:
            token_id = position["candidates"][0]["token_ids"][0]
            rows[position["row_index"]] = {
                "id": token_id,
                "top_probs": [{"id": token_id, "prob": 1.0}],
            }
        return {"content": "ok", "completion_probabilities": rows}

    monkeypatch.setattr(native.PrefixCachedSidecar, "_post", post)
    result = native.run_typed_decisions_native(
        observer,
        state="x" * 5000,
        questions=gate._ROUTING_GATE_QUESTIONS,
        role=role,
        tokenize_fn=tokenize,
    )
    assert not result.failures
    assert len(captured) == 1
    assert captured[0]["cache_prompt"] is True
    assert captured[0]["id_slot"] == 0
    assert len(captured[0]["prompt"].split("STATE:\n")[1].rstrip("\n")) == 1500
    assert observer._last_native_layout["prompt"] == captured[0]["prompt"]
