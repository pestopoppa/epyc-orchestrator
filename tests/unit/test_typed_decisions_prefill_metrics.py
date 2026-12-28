"""TD-31: prefix-stable ordering is enforced on the real prompt builder; per-kind rollup."""

import json
from unittest.mock import Mock, patch

import httpx
import pytest

from src.backends.llama_server import LlamaServerBackend, ServerConfig, _apply_pinned_slot
from src.inference.prefix_cache import CachingBackend
from src.llm_primitives import LLMPrimitives
from src.model_server import InferenceRequest, InferenceResult
from src.registry_loader import (
    AccelerationConfig,
    MemoryConfig,
    ModelConfig,
    PerformanceMetrics,
    RoleConfig,
)
from src.typed_decisions.call_recorder import record_llm_calls
from src.typed_decisions.prefill_metrics import (
    prefix_ordering_violations,
    rollup_by_kind,
    shared_prefix_chars,
)
from src.typed_decisions.runner import _build_prompt, run_typed_decisions
from src.typed_decisions.schema import build_response_schema
from src.typed_decisions.types import Question, QuestionKind


def _q(text):
    return Question(id="q1", kind=QuestionKind.NOUL, text=text)


def _prompt(state, text):
    qs = [_q(text)]
    return _build_prompt(state, qs, build_response_schema(qs))


def test_real_builder_orders_head_state_then_questions():
    p = _prompt("shared state", "is it ready?")
    assert prefix_ordering_violations(p) == []
    assert prefix_ordering_violations("STATE:\nx\nQUESTION CATALOG:\ny") != []


def test_question_text_change_keeps_head_and_state_in_the_shared_prefix():
    a, b = _prompt("same state", "first question"), _prompt("same state", "second question")
    cut = shared_prefix_chars(a, b)
    assert cut >= a.index("QUESTION CATALOG:")
    c = _prompt("other state", "first question")
    assert shared_prefix_chars(a, c) < a.index("STATE:") + len("STATE:\nsame state")


def test_rollup_keeps_unknown_unknown_and_splits_by_kind():
    calls = [
        {"kind": "choice", "prompt_ms": 10.0, "prompt_n": 20, "cache_n": 80},
        {"kind": "choice", "prompt_ms": 30.0, "prompt_n": 100, "cache_n": 0},
        {"kind": "noul", "prompt_ms": None, "prompt_n": None, "cache_n": None},
    ]
    out = rollup_by_kind(calls)
    assert out["choice"]["prefix_reuse_rate"] == 80 / 200 and out["choice"]["prompt_ms_total"] == 40.0
    assert out["noul"]["prefix_reuse_rate"] is None and out["noul"]["cache_n_total"] is None


def _role_config():
    return RoleConfig(
        name="test_role", tier="C", description="t",
        model=ModelConfig(name="m", path="m.gguf", quant="Q4_K_M", size_gb=1.0),
        acceleration=AccelerationConfig(type="baseline", temperature=0.0),
        performance=PerformanceMetrics(baseline_tps=10.0),
        memory=MemoryConfig(residency="hot"),
    )


def _run_raw(stream, body):
    """Drive the real /completion lane over a mock transport; return InferenceResult."""
    backend = LlamaServerBackend(config=ServerConfig(base_url="http://test:8080"))
    role_config = _role_config()
    request = InferenceRequest(role="test_role", prompt="hello")

    def reply(http_request):
        assert http_request.url.path == "/completion"
        if stream:
            chunks = [{"content": "o", "stop": False}, dict(body, content="k", stop=True)]
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            return httpx.Response(200, text=text)
        return httpx.Response(200, json=dict(body, content="ok", stop=True))

    with (
        httpx.Client(base_url="http://test:8080", transport=httpx.MockTransport(reply)) as client,
        patch.object(backend, "client", client),
    ):
        result = (
            backend.infer_stream_text(role_config, request) if stream
            else backend.infer(role_config, request)
        )
    assert result.success
    return result


def _record(result):
    prims = LLMPrimitives(mock_mode=False)
    backend = Mock(spec=[])
    backend.infer = Mock(return_value=result)
    prims._backends["test_role"] = backend
    with record_llm_calls(prims) as log:
        prims.llm_call("fixed fixture prompt", role="test_role")
    return log


@pytest.mark.parametrize("stream", [False, True])
def test_known_server_timings_give_exact_counts_end_to_end(stream):
    body = {
        "tokens_predicted": 2, "tokens_evaluated": 999, "tokens_cached": 555,
        "timings": {"prompt_n": 7, "cache_n": 3, "prompt_ms": 12.5,
                    "predicted_ms": 4.0, "predicted_per_second": 500.0},
    }
    result = _run_raw(stream, body)
    assert result.prompt_tokens == 10
    assert result.cached_prompt_tokens == 3
    assert result.prompt_eval_ms == 12.5
    assert result.timings["prompt_n"] == 7
    log = _record(result)
    call = log.calls[0]
    assert (call["prompt_n"], call["cache_n"], call["prompt_ms"]) == (7.0, 3.0, 12.5)
    assert call["prompt_tokens"] == 10.0
    summary = log.summary() if hasattr(log, "summary") else None
    if isinstance(summary, dict) and "prompt_n_total" in summary:
        assert summary["prompt_n_total"] == 7.0 and summary["cache_n_total"] == 3.0


@pytest.mark.parametrize("stream", [False, True])
def test_zero_cache_hit_is_known_zero_not_unknown(stream):
    result = _run_raw(stream, {"timings": {"prompt_n": 5, "cache_n": 0, "prompt_ms": 1.0}})
    call = _record(result).calls[0]
    assert (call["prompt_n"], call["cache_n"]) == (5.0, 0.0)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("timings", [{}, None, {"predicted_ms": 3.0}])
def test_missing_timings_stay_unknown_never_tokens_cached(stream, timings):
    body = {"tokens_predicted": 2, "tokens_evaluated": 42, "tokens_cached": 41}
    if timings is not None:
        body["timings"] = timings
    else:
        body["timings"] = None
    result = _run_raw(stream, body)
    assert result.cached_prompt_tokens is None
    assert result.prompt_tokens is None
    call = _record(result).calls[0]
    assert call["prompt_n"] is None
    assert call["cache_n"] is None
    assert call["prompt_ms"] is None
    assert call["prompt_tokens"] is None


@pytest.mark.parametrize("stream", [False, True])
def test_partial_timings_do_not_fabricate_totals(stream):
    result = _run_raw(
        stream, {"tokens_evaluated": 42, "tokens_cached": 41, "timings": {"prompt_n": 4}}
    )
    call = _record(result).calls[0]
    assert call["prompt_n"] == 4.0
    assert call["cache_n"] is None
    assert call["prompt_tokens"] is None


def test_recorder_reports_kind_rollup_including_retries_and_unknowns():
    class Primitives:
        def llm_call(self, prompt, **kwargs):
            self._last_inference_meta = (
                {"prompt_n": 7, "cache_n": 3, "prompt_ms": 12.5}
                if prompt == "first" else {}
            )
            return "ok"

    primitives = Primitives()
    with record_llm_calls(primitives, kind="noul") as log:
        primitives.llm_call("first")
        primitives.llm_call("retry")
    assert log.prefill_by_kind() == {"noul": {
        "calls": 2, "calls_with_counts": 1, "prompt_ms_total": 12.5,
        "prompt_n_total": 7.0, "cache_n_total": 3.0, "prefix_reuse_rate": 0.3,
    }}


@pytest.mark.parametrize("pin_slot", [False, True])
def test_runner_forwards_pin_slot_only_when_opted_in(pin_slot):
    primitives = Mock()
    primitives.llm_call.return_value = '{"answers":{"q1":{"noul":true}}}'
    run_typed_decisions(
        primitives, state="state", questions=[_q("ready?")], role="worker",
        value_only=True, pin_slot=pin_slot,
    )
    kwargs = primitives.llm_call.call_args.kwargs
    assert kwargs.get("pin_slot") is (True if pin_slot else None)


def test_native_pinning_fails_explicitly():
    with pytest.raises(ValueError, match="native runner"):
        run_typed_decisions(
            Mock(), state="state", questions=[_q("ready?")], role="worker",
            mode="native", pin_slot=True,
        )


@pytest.mark.parametrize("pin_slot", [False, True])
def test_runner_pinning_reaches_real_primitives_backend(pin_slot, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PREFIX_ROUTER_PIN_SLOTS", "0")
    monkeypatch.setenv("ORCHESTRATOR_PREFIX_INDEX_PIN", "off")

    class Backend:
        def infer(self, role_config, request):
            self.request = request
            return InferenceResult(
                role=request.role,
                success=True,
                output='{"answers":{"q1":{"noul":true}}}',
                tokens_generated=1,
                generation_speed=1.0,
                elapsed_time=1.0,
            )

    backend = Backend()
    primitives = LLMPrimitives(mock_mode=False)
    primitives._backends["test_role"] = CachingBackend(backend)

    result = run_typed_decisions(
        primitives,
        state="state",
        questions=[_q("ready?")],
        role="test_role",
        value_only=True,
        pin_slot=pin_slot,
        max_retries=0,
    )

    assert not result.failures
    assert len(result.decisions) == 1
    assert backend.request.pin_slot is pin_slot
    assert backend.request.slot_id == (0 if pin_slot else None)
    payload = {}
    _apply_pinned_slot(payload, backend.request)
    assert payload == ({"id_slot": 0} if pin_slot else {})
    if pin_slot:
        assert backend.request.cache_prompt is True
