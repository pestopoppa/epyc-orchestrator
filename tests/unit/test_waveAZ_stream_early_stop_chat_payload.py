"""Plain chat payloads must stream when a caller needs chunk observation."""

from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import pytest

from src.llm_primitives import LLMPrimitives
from src.llm_primitives.call_helpers import ChunkObserver
from src.model_server import InferenceResult


@pytest.fixture(params=[(False, False), (True, False), (True, True)])
def dispatch(request, monkeypatch):
    tap_active, tap_stream_role = request.param
    prims = LLMPrimitives(mock_mode=True)
    prims.server_urls = {"architect_general": "http://localhost:18080"}
    prims.health_tracker = None
    monkeypatch.setattr(prims, "_acquire_admissions", lambda *a, **kw: None)
    monkeypatch.setattr(prims, "_stage_serving_caller", lambda *a, **kw: None)
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.cpu_region_lock_for_instance",
        lambda *a, **kw: nullcontext(),
    )
    monkeypatch.setattr("src.inference_tap.is_active", lambda: tap_active)
    monkeypatch.setattr("src.inference_tap.should_stream_role", lambda role: tap_stream_role)
    tap = Mock()

    @contextmanager
    def tap_section(*args, **kwargs):
        yield tap

    monkeypatch.setattr("src.inference_tap.tap_section", tap_section)
    result = InferenceResult(
        role="architect_general",
        output="done",
        tokens_generated=1,
        generation_speed=1.0,
        elapsed_time=0.01,
        success=True,
    )
    backend = Mock(spec=[])
    backend.infer = Mock(return_value=result)

    def stream(role_config, request, on_chunk):
        try:
            on_chunk("done")
            on_chunk("unwanted continuation")
        except StopIteration:
            pass
        return result

    backend.infer_stream_text = Mock(side_effect=stream)
    return prims, backend, tap, tap_active, tap_stream_role


@pytest.mark.parametrize(
    ("tools", "early_stop", "chunk_sink", "n_probs", "streamed"),
    [
        (None, True, False, None, True),
        (None, False, True, None, True),
        ([], True, False, None, True),
        ([{"type": "function", "function": {"name": "lookup"}}], True, False, None, False),
        ([{"type": "function", "function": {"name": "lookup"}}], True, True, None, False),
        (None, True, False, 2, False),
        (None, False, False, None, False),
    ],
)
def test_chat_payload_dispatch(dispatch, tools, early_stop, chunk_sink, n_probs, streamed):
    prims, backend, tap, tap_active, tap_stream_role = dispatch
    stop = Mock(spec=[], return_value=True) if early_stop else None
    prims._early_stop_check = stop
    sink = Mock() if chunk_sink else None
    payload = {"messages": [{"role": "user", "content": "hello"}]}
    if tools is not None:
        payload["tools"] = tools
    token = prims._chat_payload_ctx.set(payload)
    try:
        assert (
            prims._call_caching_backend(
                backend,
                "hello",
                "architect_general",
                n_probs=n_probs,
                on_chunk=sink,
            )
            == "done"
        )
    finally:
        prims._chat_payload_ctx.reset(token)

    if streamed:
        backend.infer.assert_not_called()
        backend.infer_stream_text.assert_called_once()
        observer = backend.infer_stream_text.call_args.kwargs["on_chunk"]
        assert isinstance(observer, ChunkObserver)
        assert observer._early_stop is stop
        if stop is not None:
            stop.assert_called_once_with("done")
    else:
        backend.infer.assert_called_once()
        backend.infer_stream_text.assert_not_called()
    call = (backend.infer_stream_text if streamed else backend.infer).call_args
    assert call.args[1].chat_payload == payload
    assert prims._last_inference_meta["transport"] == ("stream" if streamed else "batch")
    if tap_active:
        if streamed and tap_stream_role:
            tap.write_response.assert_not_called()
            assert tap.write_chunk.call_args_list[0].args == ("done",)
        else:
            tap.write_chunk.assert_not_called()
            tap.write_response.assert_called_once_with("done")
    else:
        tap.write_response.assert_not_called()
        tap.write_chunk.assert_not_called()


def test_plain_chat_stream_observer_checks_cancellation(dispatch, monkeypatch):
    prims, backend, *_ = dispatch
    prims._early_stop_check = Mock(spec=[], return_value=False)
    cancel = Mock(return_value=True)
    monkeypatch.setattr(prims, "get_request_cancel_check", lambda: cancel)
    token = prims._chat_payload_ctx.set({"messages": [{"role": "user", "content": "hi"}]})
    try:
        prims._call_caching_backend(backend, "hi", "architect_general")
    finally:
        prims._chat_payload_ctx.reset(token)
    backend.infer.assert_not_called()
    observer = backend.infer_stream_text.call_args.kwargs["on_chunk"]
    assert observer._cancel_check is cancel
    cancel.assert_called_once_with()
    prims._early_stop_check.assert_not_called()
