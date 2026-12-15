"""Frozen deterministic monitor and OFF parity regression tests."""

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from src.api.routes.chat_pipeline import stream_adapter
from src.api.routes.chat_pipeline.verify_monitor import (
    CompositeVerifyMonitor,
    ExtractedStep,
    JsonSchemaVerifier,
    PythonSyntaxVerifier,
    PytestVerifier,
    ToolPolicyVerifier,
    VerifyMonitorRunner,
    is_verify_monitor_enabled,
    monitor_stream,
)


def collect(stream):
    async def run():
        return [event async for event in stream]

    return asyncio.run(run())


def test_default_off(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_INTERWHEN_VERIFY_MONITOR", raising=False)
    with patch("src.api.routes.chat_pipeline.verify_monitor.features", return_value=object()):
        assert not is_verify_monitor_enabled()
        monkeypatch.setenv("ORCHESTRATOR_INTERWHEN_VERIFY_MONITOR", "true")
        assert not is_verify_monitor_enabled()
        monkeypatch.setenv("ORCHESTRATOR_INTERWHEN_VERIFY_MONITOR", "1")
        assert is_verify_monitor_enabled()
    with patch(
        "src.api.routes.chat_pipeline.verify_monitor.features",
        return_value=MagicMock(interwhen_verify_monitor=True),
    ):
        monkeypatch.delenv("ORCHESTRATOR_INTERWHEN_VERIFY_MONITOR")
        assert is_verify_monitor_enabled()


def test_adapter_off_parity():
    request = MagicMock(
        prompt="hello",
        context=None,
        thinking_budget=0,
        permission_mode="normal",
        force_role=None,
        real_mode=False,
    )
    state = MagicMock(progress_logger=None)
    routing = MagicMock(use_mock=True, task_id="frozen")
    with (
        patch.object(stream_adapter, "_route_request_async", return_value=routing),
        patch.object(stream_adapter, "_preprocess"),
        patch.object(stream_adapter.time, "perf_counter", return_value=1.0),
        patch(
            "src.api.routes.chat_pipeline.verify_monitor.is_verify_monitor_enabled",
            return_value=False,
        ),
        patch(
            "src.api.routes.chat_pipeline.verify_monitor.VerifyMonitorRunner",
            side_effect=AssertionError("OFF allocated runner"),
        ),
    ):
        baseline = collect(stream_adapter.generate_stream.__wrapped__(request, state))
        actual = collect(stream_adapter.generate_stream(request, state))
    assert json.dumps(actual) == json.dumps(baseline)


@pytest.mark.parametrize(
    "verifier,good,bad",
    [
        (PythonSyntaxVerifier(), "x = 1", "def broken(:"),
        (JsonSchemaVerifier(("x",), {"x": int}), '{"x": 1}', '{"x": true}'),
        (JsonSchemaVerifier(("x",)), '{"x": 1}', "{}"),
        (JsonSchemaVerifier(), "[]", "{"),
        (
            ToolPolicyVerifier(("read",), {"read": {"path": str}}),
            '{"name":"read","arguments":{"path":"file"}}',
            '{"name":"read","arguments":{"path":1}}',
        ),
        (
            ToolPolicyVerifier(("shell",)),
            '{"name":"shell","arguments":{"command":"echo hi"}}',
            '{"name":"shell","arguments":{"command":"sudo reboot"}}',
        ),
        (
            ToolPolicyVerifier(("read",)),
            '{"name":"read","arguments":{}}',
            '{"name":"exec","arguments":{}}',
        ),
    ],
)
def test_verifiers(verifier, good, bad):
    monitor = CompositeVerifyMonitor([verifier])
    assert monitor.verify(ExtractedStep(verifier.kind, good)).passed
    result = monitor.verify(ExtractedStep(verifier.kind, bad))
    assert not result.passed and result.elapsed_ms >= 0
    assert monitor.fix(ExtractedStep(verifier.kind, bad), result)


def test_pytest():
    verifier = PytestVerifier(
        enabled=True, trusted_test_source="def test_value():\n    assert x == 1"
    )
    verifier.check("x = 1")
    with pytest.raises(ValueError):
        verifier.check("x = 2")
    with pytest.raises(ValueError):
        verifier.check("__import__('os').system('false')")
    with pytest.raises(ValueError):
        PytestVerifier().check("x = 1")
    with patch(
        "src.api.routes.chat_pipeline.verify_monitor.subprocess.run", side_effect=TimeoutError
    ):
        result = CompositeVerifyMonitor([verifier]).verify(ExtractedStep("pytest", "x = 1"))
        assert not result.passed


def test_chunks_caps_and_duplicates():
    runner = VerifyMonitorRunner(max_interventions=1)
    assert runner.feed(None) == []
    assert runner.feed("```python\ndef broken(:") == []
    assert len(runner.feed("\n```")) == 1
    assert runner.feed("") == []
    assert len(runner.feed("\n```json\n{\n```")) == 1
    assert len(runner.results) == 2 and len(runner.feedback) == 1
    assert all(value >= 0 for value in runner.latencies_ms)
    assert VerifyMonitorRunner(max_buffer_chars=1).feed("xx") == []
    assert CompositeVerifyMonitor().step_extractor("```python\nCALL {}\n") == []
    assert len(CompositeVerifyMonitor().step_extractor("TOOL {}\n")) == 1


def test_enabled_stream_and_malformed_events():
    events = [
        None,
        {},
        {"event": "token", "data": "{"},
        {"event": "token", "data": json.dumps({"content": "```python\nx =\n```"})},
    ]

    @monitor_stream
    async def source():
        for event in events:
            yield event

    runner = VerifyMonitorRunner()
    result = collect(source(monitor=runner))
    assert result[:4] == events
    assert result[4]["event"] == "verification"
    assert len(runner.feedback) == 1


def test_explicit_monitor_on_adapter():
    request = MagicMock(
        prompt="```json\n{\n```",
        context=None,
        thinking_budget=0,
        permission_mode="normal",
        force_role=None,
        real_mode=False,
    )
    runner = VerifyMonitorRunner()
    with (
        patch.object(stream_adapter, "_route_request_async", return_value=MagicMock(use_mock=True)),
        patch.object(stream_adapter, "_preprocess"),
    ):
        result = collect(
            stream_adapter.generate_stream(request, MagicMock(progress_logger=None), monitor=runner)
        )
    assert any(event.get("event") == "verification" for event in result)


def test_monitor_failure_is_advisory():
    monitor = MagicMock()
    monitor.step_extractor.side_effect = ValueError("malformed")
    runner = VerifyMonitorRunner(monitor)
    assert runner.feed("anything") == []
    assert runner.exhausted
    assert runner.feed("more") == []


def test_off_forwards_event_identity():
    original = {"event": "token", "data": "malformed"}

    @monitor_stream
    async def source():
        yield original

    with patch(
        "src.api.routes.chat_pipeline.verify_monitor.is_verify_monitor_enabled", return_value=False
    ):
        assert collect(source())[0] is original
