import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import binom

from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.model_server import InferenceRequest
from src.routing import stitch_realtrace_detector as stitch
from src.routing.stopharm_certifier import (
    CalibrationRequest,
    Checkpoint,
    StopHarmStreamHook,
    audit_stitch_causal_inputs,
    certify_stopping,
    exact_binomial_ucb,
)


def test_exact_bound():
    bounds = [exact_binomial_ucb(k, 100, 0.05) for k in range(101)]
    assert all(a < b for a, b in zip(bounds, bounds[1:]))
    for k in (0, 1, 25, 99):
        assert binom.cdf(k, 100, bounds[k]) == pytest.approx(0.05)
    assert exact_binomial_ucb(0, 58, 0.05) > 0.05
    assert exact_binomial_ucb(0, 59, 0.05) < 0.05
    assert exact_binomial_ucb(0, 0, 0.05) == bounds[-1] == 1


def test_cumulative_envelope_and_selection():
    normal = CalibrationRequest(True, (Checkpoint(0.3, True, 30), Checkpoint(0.1, True, 10)))
    first = CalibrationRequest(
        True, (Checkpoint(0.3, True, 30), Checkpoint(0.2, False, 20), Checkpoint(0.1, True, 10))
    )
    second = CalibrationRequest(True, (Checkpoint(0.3, False, 30), Checkpoint(0.1, True, 10)))
    cert = certify_stopping(
        [normal] * 98 + [first, second], [0.1, 0.2, 0.3], alpha=0.05, delta=0.05
    )
    assert cert is not None
    assert cert.threshold == 0.2
    assert cert.envelope_losses == 1
    assert cert.mean_tokens_saved == pytest.approx(10.1)
    assert cert.upper_bound <= 0.05


@pytest.mark.parametrize(
    "bad", [[], [None], [CalibrationRequest(True, (Checkpoint(float("nan"), True, 1),))]]
)
def test_invalid_calibration(bad):
    assert certify_stopping(bad, [0.1], alpha=0.05, delta=0.05) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_backend_stream_closes_at_certified_checkpoint(enabled):
    request = CalibrationRequest(True, (Checkpoint(0.1, True, 10),) * 2)
    certificate = certify_stopping([request] * 59, [0.1], alpha=0.05, delta=0.05, confirmation=2)
    assert certificate is not None
    seen = []

    def score(chunk):
        seen.append(chunk)
        return 0.1

    hook = StopHarmStreamHook(certificate, score, **({"enabled": True} if enabled else {}))
    stream = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            stream.append("closed")

        def raise_for_status(self):
            pass

        def iter_lines(self):
            for field, value in (
                ("reasoning_content", "first"),
                ("reasoning_content", "second"),
                ("content", "answer"),
            ):
                stream.append(value)
                yield "data: " + json.dumps({"choices": [{"delta": {field: value}}]})
            yield "data: [DONE]"

    backend = LlamaServerBackend(ServerConfig(base_url="http://localhost:8080"))
    role = SimpleNamespace(name="test_role")
    inference = InferenceRequest(
        role=role.name,
        prompt="ignored",
        n_tokens=64,
        chat_payload={"messages": [{"role": "user", "content": "question"}]},
    )
    chunks = []
    with (
        patch.object(backend.client, "stream", return_value=Response()),
        patch(
            "src.backends.llama_server.build_chat_payload", return_value=({"stream": True, "max_tokens": 64}, "", {})
        ),
    ):
        result = backend.infer_stream_text(role, inference, chunks.append, stopharm_hook=hook)
    assert stream == (
        ["first", "second", "closed"] if enabled else ["first", "second", "answer", "closed"]
    )
    if enabled:
        assert seen == ["first", "second"]
        assert (
            result.partial and result.completion_reason == hook.stop_reason == "stopharm_certified"
        )
        assert result.reasoning_content == "firstsecond"
        assert hook.tokens_saved is None
        hook.record_token_usage(reference_tokens=40, stopped_tokens=28)
        assert hook.tokens_saved == 12
    else:
        assert not seen and hook.stop_reason is None
        assert result.success and chunks == ["answer"]


def test_stitch_causal_prefix_invariance(monkeypatch):
    events = [
        {"event_type": "task_started", "data": {"objective": "alpha beta"}},
        {"event_type": "exploration_completed", "data": {"tokens_spent": 0}},
        {"event_type": "routing_fallback", "data": {"reason": "error"}},
    ]
    altered = [*events[:2], {"event_type": "plan_reviewed", "data": {"novel": "gamma"}}, *events]
    assert audit_stitch_causal_inputs(events, altered)
    np.testing.assert_array_equal(
        stitch.extract_step_features(events)[1], stitch.extract_step_features(altered)[1]
    )
    original = stitch.extract_step_features

    def leaky(trajectory):
        features = original(trajectory)
        features[:, -1] = len(trajectory)
        return features

    monkeypatch.setattr(stitch, "extract_step_features", leaky)
    assert not audit_stitch_causal_inputs(events, altered)


def test_sse_line_interceptor_fails_closed_after_nonfinite_score():
    request = CalibrationRequest(True, (Checkpoint(0.1, True, 10),))
    certificate = certify_stopping([request] * 59, [0.1], alpha=0.05, delta=0.05)
    assert certificate is not None
    line = 'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}'
    scores = iter((float("inf"), 0.1))
    hook = StopHarmStreamHook(certificate, lambda _: next(scores), enabled=True)
    assert not hook.intercept_line(": keep-alive")
    assert not hook.intercept_line("data: malformed")
    assert not hook.intercept_line(line)
    assert not hook.intercept_line(line)
    assert hook.stop_reason is None
    assert next(scores) == 0.1

    hook = StopHarmStreamHook(certificate, lambda _: 0.1, enabled=True)
    assert hook.intercept_line(line)
