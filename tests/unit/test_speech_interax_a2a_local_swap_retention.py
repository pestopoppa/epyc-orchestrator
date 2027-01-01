from __future__ import annotations

import io
import json
import socket
import wave

import httpx
import pytest

from scripts.benchmark.interax_a2a_conformance import main
from src.voice import interax_a2a_adapter as a2a


@pytest.fixture(autouse=True)
def block_socket_connect(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("socket.socket.connect is forbidden for offline conformance")

    monkeypatch.setattr(socket.socket, "connect", blocked)


def message(number, **identifiers):
    return a2a.WorkMessage(
        messageId=str(number), role="ROLE_USER", parts=[a2a.Part(text="work")], **identifiers
    )


def test_context_session_task_routing_and_receipts():
    adapter = a2a.WorkSessionAdapter()
    first = adapter.send_message(message(1))
    other = adapter.send_message(message(2))
    assert other.session != first.session
    context = first.task.contextId
    assert context == first.session.context_id != first.session.session_id
    by_context = adapter.send_message(message(3, contextId=context))
    by_task = adapter.send_message(message(4, taskId=first.task.id))
    assert first.task == by_task.task == by_context.task
    assert first.session == by_task.session == by_context.session
    with pytest.raises(ValueError, match="different content"):
        adapter.send_message(message(1, contextId=context))
    with pytest.raises(ValueError, match="does not belong"):
        adapter.send_message(message(5, taskId=first.task.id, contextId=other.task.contextId))
    canceled = adapter.cancel_task(first.task.id)
    assert canceled.status.state == a2a.TaskState.CANCELED
    with pytest.raises(ValueError, match="terminal"):
        adapter.update_task(first.task.id, a2a.TaskState.COMPLETED)
    with pytest.raises(ValueError, match="terminal"):
        adapter.send_message(message(6, taskId=first.task.id))
    continued = adapter.send_message(message(7, contextId=context))
    assert continued.session == first.session
    assert continued.task.id != first.task.id
    duplicate = adapter.send_message(message(1))
    assert duplicate.duplicate and duplicate.task == first.task


def test_structured_work_query():
    adapter = a2a.WorkSessionAdapter()
    request = a2a.WorkMessage(
        messageId="query",
        role="ROLE_USER",
        parts=[a2a.Part(data={"query": "hello", "skill_hint": "work"})],
    )
    assert adapter.send_message(request).query == a2a.WorkQuery(query="hello", skill_hint="work")
    bad = request.model_copy(update={"parts": [a2a.Part(data={"query": ""})]})
    with pytest.raises(ValueError, match="query"):
        adapter.send_message(bad)


def test_reconnect_replays_detached_complete_snapshot():
    adapter = a2a.WorkSessionAdapter()
    task_id = adapter.send_message(message(1)).task.id
    artifact = a2a.Artifact(artifactId="a", parts=[a2a.Part(text="initial")])
    adapter.update_task(task_id, a2a.TaskState.WORKING, artifact=artifact)
    latest = a2a.Artifact(artifactId="a", parts=[a2a.Part(text="revised\ntext")])
    adapter.update_task(task_id, a2a.TaskState.WORKING, artifact=latest)
    final = adapter.update_task(
        task_id,
        a2a.TaskState.COMPLETED,
        artifact=a2a.Artifact(artifactId="b", parts=[a2a.Part(data={"ok": True})]),
    )
    final.artifacts.clear()
    expected = adapter.get_task(task_id)
    assert [item.artifactId for item in expected.artifacts] == ["a", "b"]
    assert expected.artifacts[0] == latest
    validator = a2a.A2AInspectorValidator()
    stale = adapter.reconnect(task_id, last_event_id="1", request_id="sub")
    current = adapter.reconnect(task_id, last_event_id="4", request_id="sub")
    assert stale == current
    assert (
        validator.validate_reconnect(stale, expected=expected, revision=4, request_id="sub")
        == expected
    )
    for malformed in (stale[:-1], stale.replace("id: 4", "id: 3"), stale + stale):
        with pytest.raises(ValueError, match="SSE"):
            validator.validate_reconnect(malformed, expected=expected, revision=4, request_id="sub")
    incomplete = expected.model_copy(update={"artifacts": [latest]})
    with pytest.raises(ValueError, match="complete current"):
        validator.validate_reconnect(
            a2a.snapshot_frame(incomplete, 4), expected=expected, revision=4
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("name", ""),
        ("supportedInterfaces", [{"url": "http://agent.test", "protocolBinding": "JSONRPC"}]),
        (
            "supportedInterfaces",
            [{"url": "http://agent.test", "protocolBinding": "JSONRPC", "protocolVersion": "0.3"}],
        ),
        ("capabilities", {"streaming": "true"}),
        ("skills", [{"id": "missing-fields", "tags": []}]),
    ],
)
def test_inspector_detects_malformed_cards(field, invalid):
    card = a2a.work_agent_card("http://agent.test/a2a")
    payload = card.model_dump(mode="json", exclude_none=True)
    validator = a2a.A2AInspectorValidator()
    assert validator.validate_card(payload) == card
    payload[field] = invalid
    with pytest.raises(ValueError):
        validator.validate_card(payload)


@pytest.mark.parametrize("part", [{}, {"raw": "!"}, {"text": "a", "data": {}}])
def test_inspector_detects_malformed_artifact_parts_and_task_states(part):
    validator = a2a.A2AInspectorValidator()
    task = {
        "id": "task",
        "contextId": "context",
        "status": {"state": "TASK_STATE_COMPLETED"},
        "artifacts": [{"artifactId": "result", "parts": [{"raw": "AAE="}]}],
    }
    assert validator.validate_task(task).status.state == a2a.TaskState.COMPLETED
    with pytest.raises(ValueError, match="state"):
        validator.validate_task({**task, "status": {"state": "WRONG"}})
    task["artifacts"][0]["parts"] = [part]
    with pytest.raises(ValueError, match="parts"):
        validator.validate_task(task)


def swap_config(**changes):
    return a2a.LocalModelSwapConfig.model_validate(
        {
            "llm_base_url": "http://llama.test/v1",
            "llm_model": "local",
            "asr_provider": "whisper.cpp",
            "asr_base_url": "http://whisper.test",
            "tts_provider": "qwentts.cpp",
            "tts_base_url": "http://tts.test",
            **changes,
        }
    )


@pytest.mark.parametrize("provider", ["qwentts.cpp", "kokoro"])
def test_local_http_bindings(provider):
    config = swap_config(tts_provider=provider, tts_voice="fixture")
    paths = []

    def respond(request):
        paths.append(request.url.path)
        if request.url.path == "/inference":
            assert b"RIFF" in request.read()
            return httpx.Response(200, json={"text": ""})
        payload = json.loads(request.read())
        if request.url.path == "/v1/chat/completions":
            assert payload == {"model": "local", "stream": True, "messages": [], "tools": []}
            return httpx.Response(200, text="data: [DONE]\n\n")
        assert payload["voice"] == "fixture"
        assert payload["response_format"] == "pcm"
        assert payload.get("model") == ("kokoro" if provider == "kokoro" else None)
        return httpx.Response(200, headers={"content-type": "audio/pcm"}, content=b"\0\0")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        a2a.check_asr(config.bind_asr(client))
        with config.stream_chat(client, {"messages": [], "tools": []}) as stream:
            assert list(stream.iter_lines())[0] == "data: [DONE]"
        assert b"".join(config.bind_tts(client).stream_pcm("hello")) == b"\0\0"
    assert paths == ["/inference", "/v1/chat/completions", "/v1/audio/speech"]


def test_tinyasr_binding_and_preflight_failure(monkeypatch):
    config = swap_config(asr_provider="tinyasr", asr_base_url=None)
    pin = object()

    class FakeTinyASR:
        def __init__(self, received_pin):
            assert received_pin is pin

        def transcribe(self, audio):
            with wave.open(io.BytesIO(audio), "rb") as wav:
                assert wav.getparams()[:4] == (1, 2, 16_000, 4_000)
                assert wav.readframes(4_000) == bytes(8_000)
            return None

    monkeypatch.setattr(a2a, "TinyASRTranscriber", FakeTinyASR)
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP"))
    ) as client:
        with pytest.raises(ValueError, match="explicit local pin"):
            config.bind_asr(client)
        with pytest.raises(ValueError, match="did not return text"):
            a2a.check_asr(config.bind_asr(client, tinyasr_pin=pin))


@pytest.mark.parametrize("detector", ["smartturn", "voxturn"])
def test_turn_shadow_and_declined_weights(detector):
    assert a2a.TURN_SHADOW_PATH == "/v1/turn"
    request = {"detector": detector, "windows": [{"speaker": "user", "pcm16_base64": "AAA="}]}
    assert a2a.turn_shadow(request).model_dump() == {
        "detector": detector,
        "evaluated": False,
        "window_count": 1,
    }
    with pytest.raises(ValueError, match="weight_path"):
        a2a.turn_shadow({**request, "weight_path": "VoxTurn/model"})
    with pytest.raises(ValueError, match="PCM16"):
        a2a.turn_shadow({**request, "windows": [{"speaker": "user", "pcm16_base64": "AA=="}]})
    for source in ("nvidia/SGLang-Omni", "commercial/VoxTurn"):
        with pytest.raises(ValueError, match="weight loading declined"):
            a2a.decline_weight_load(source)
        with pytest.raises(ValueError, match="tts_provider"):
            swap_config(tts_provider=source)


def test_default_recording_off_and_per_store_caps():
    disabled = a2a.RetentionPolicyConfig()
    caps = {
        store.value: a2a.StoreRetention(ttl_seconds=index, max_bytes=10 * index)
        for index, store in enumerate(a2a.RetentionStore, start=1)
    }
    assert disabled.recording_enabled is False
    enabled = a2a.RetentionPolicyConfig(recording_enabled=True, **caps)
    for store in a2a.RetentionStore:
        cap = caps[store.value]
        assert not disabled.permits(store, age_seconds=0, total_bytes=1)
        assert not a2a.RetentionPolicyConfig(**caps).permits(store, age_seconds=0, total_bytes=1)
        assert enabled.permits(store, age_seconds=cap.ttl_seconds - 1, total_bytes=cap.max_bytes)
        assert not enabled.permits(store, age_seconds=cap.ttl_seconds, total_bytes=1)
        assert not enabled.permits(store, age_seconds=0, total_bytes=cap.max_bytes + 1)


@pytest.mark.parametrize("cap", [0, -1, None, float("inf"), True, 2**64])
def test_recording_opt_in_rejects_unbounded_caps(cap):
    valid = {"ttl_seconds": 1, "max_bytes": 1}
    with pytest.raises(ValueError):
        a2a.RetentionPolicyConfig(
            recording_enabled=True,
            audio={**valid, "max_bytes": cap},
            transcripts=valid,
            receipts=valid,
            session_snapshots=valid,
        )


def test_offline_cli(capsys):
    assert main(["--check-asr"]) == 0
    assert "ASR preflight passed" in capsys.readouterr().out
