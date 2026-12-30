"""Offline regression coverage for session rules and the TinyASR CPU benchmark."""

import ctypes
import hashlib
import io
import json
import socket
import wave
from dataclasses import replace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from scripts.benchmark.tinyasr_vs_whisper_offline_compare import compare_offline
from src.cua.android_cua_duplex import (
    AndroidCuaDuplexCloseRequest,
    AndroidCuaDuplexController,
    AndroidCuaDuplexDeltaRequest,
    AndroidCuaDuplexInterruptRequest,
    AndroidCuaDuplexSessionRequest,
    DuFlexProfile,
)
from src.cua.android_cua_planner import (
    AndroidAxNode,
    AndroidAxSnapshot,
    compute_screen_generation_hash,
)
from src.voice import (
    TinyASRDecodeResult,
    TinyASRPinConfig,
    TinyASRTranscriber,
    TinyASRUnavailableError,
)
from src.voice.cascade import Transcriber


@pytest.mark.parametrize(
    ("profile", "event", "cancelled"),
    [
        (
            {"interrupt_policy": "barge_in", "wait_policy": "turn_queue"},
            "barge_in_cancelled",
            True,
        ),
        ({"step_in_policy": "live_steering"}, "live_steering_applied", True),
        ({"wait_policy": "turn_queue"}, "turn_queued", False),
    ],
)
def test_profile_owns_session_interrupt_mode(profile, event, cancelled):
    controller = AndroidCuaDuplexController(clock=lambda: 0.0)
    package = "org.example.notes"
    session = controller.open_session(
        AndroidCuaDuplexSessionRequest(
            opt_in_enabled=True, allowlisted_packages=(package,), profile=DuFlexProfile(**profile)
        )
    )
    nodes = (
        AndroidAxNode(
            node_id="details",
            bounds=(10, 20, 50, 60),
            text="Details",
            clickable=True,
            class_name="android.widget.Button",
        ),
    )
    delta = AndroidCuaDuplexDeltaRequest(
        session_id=session.session_id,
        req_id="tap",
        utterance="tap Details",
        snapshot=AndroidAxSnapshot(
            package_name=package, window_id=4, seq=8, nodes=nodes, flag_secure=False
        ),
        screen_generation=compute_screen_generation_hash(package, 4, nodes, 8),
    )
    assert controller.process_delta(delta).execute
    request = AndroidCuaDuplexInterruptRequest(
        session_id=session.session_id,
        req_id="interrupt",
        mode="turn_queue" if cancelled else "barge_in",
        transcript="Switch tasks",
    )
    result = controller.interrupt(request)
    assert result.cancelled is cancelled
    assert result.active_touch_released is cancelled
    assert controller.drain_events(session.session_id)[-1].event_type == event
    assert (
        controller.process_delta(delta.model_copy(update={"utterance": None})).cancelled
        is cancelled
    )
    controller.close_session(AndroidCuaDuplexCloseRequest(session_id=session.session_id))


@pytest.mark.parametrize(
    "profile",
    [{}, {"interrupt_policy": "ignore"}, {"step_in_policy": "steer"}, {"wait_policy": "defer"}],
)
def test_profile_rejects_unknown_policies(profile):
    with pytest.raises(ValidationError):
        DuFlexProfile(**profile)


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        pytest.fail("offline test attempted a socket connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture
def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x40" * 16000)
    return buffer.getvalue()


@pytest.fixture
def pin(tmp_path):
    model_path = tmp_path / "model.tzf"
    vad_path = tmp_path / "vad.onnx"
    lib_path = tmp_path / "libtinyasr.so"
    model_path.write_bytes(b"model\0fixture")
    vad_path.write_bytes(b"vad fixture")
    lib_path.touch()
    return TinyASRPinConfig(
        runtime_commit="c2e03f26442ab2e4b9e14c3919a85eede2f86d84",
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        feature_flags=("c-api",),
        language_pack="en",
        beam_size=4,
        lib_path=lib_path,
        model_path=model_path,
        vad_path=vad_path,
        vad_sha256=hashlib.sha256(vad_path.read_bytes()).hexdigest(),
    )


def test_tinyasr_verifies_weights_before_loading(pin):
    loader = Mock()
    assert pin.verify_weights() == (b"model\0fixture", b"vad fixture")
    pin.model_path.write_bytes(b"wrong")
    with pytest.raises(TinyASRUnavailableError, match="SHA-256 mismatch"):
        TinyASRTranscriber(pin, loader=loader)
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("path", "message"),
    [("lib_path", "shared library missing"), ("vad_path", "weights unavailable")],
)
def test_tinyasr_missing_artifacts_fail_closed(pin, path, message):
    loader = Mock()
    getattr(pin, path).unlink()
    with pytest.raises(TinyASRUnavailableError, match=message):
        TinyASRTranscriber(pin, loader=loader)
    loader.assert_not_called()


def test_ctypes_transcriber_protocol(pin, wav_bytes):
    api = Mock()
    api.tinyasr_version.return_value = 10
    api.tinyasr_load.return_value = 1
    api.tinyasr_file_new.return_value = 2
    api.tinyasr_file_next.side_effect = [
        b'[{"text":"Open"}]',
        None,
        None,
        None,
        None,
        None,
        b'[{"text":"notes"},{"text":".","join":true}]',
        None,
    ]
    loader = Mock(return_value=api)
    ticks = iter([1.0, 1.125, 1.5, 2.0])
    with TinyASRTranscriber(pin, loader=loader, clock=lambda: next(ticks)) as backend:
        transcriber: Transcriber = backend
        with pytest.raises(ValueError, match="pinned"):
            transcriber.transcribe(wav_bytes, language="fr")
        result = backend.transcribe_measured(wav_bytes, language="EN")
        assert result == TinyASRDecodeResult("Open notes.", 125.0)
        api.tinyasr_file_next.side_effect = [None] * 6
        assert transcriber.transcribe(wav_bytes) == ""
    assert api.tinyasr_file_free.call_count == 2
    api.tinyasr_file_free.assert_called_with(2)
    api.tinyasr_free.assert_called_once_with(1)
    assert api.tinyasr_file_push.argtypes[1] == ctypes.POINTER(ctypes.c_float)
    assert api.tinyasr_file_push.call_count == 10
    assert api.tinyasr_file_push.call_args.args[1][0] == 0.5
    assert api.tinyasr_load.call_args.args[:4] == (b"model\0fixture", 13, b"vad fixture", 11)
    assert api.tinyasr_file_new.call_args.args[:3] == (1, b"en", 4)


@pytest.fixture
def baseline(tmp_path, wav_bytes):
    (tmp_path / "anchor.wav").write_bytes(wav_bytes)
    path = tmp_path / "whisper.json"
    path.write_text(
        json.dumps(
            {
                "anchors": [
                    {
                        "id": "notes",
                        "wav": "anchor.wav",
                        "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(),
                        "reference": "Open the CAFÉ!",
                        "whisper_transcript": "Open the cafe\u0301",
                        "language": "en",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_offline_receipt(baseline, wav_bytes):
    decoder = Mock(return_value=TinyASRDecodeResult("Open coffee now please.", 30.0))
    ticks = iter([8.0, 8.25])
    receipt = compare_offline(
        baseline, decode=decoder, max_wer_delta=0.1, clock=lambda: next(ticks)
    )
    decoder.assert_called_once_with(wav_bytes, language="en")
    row = receipt["anchors"][0]
    assert receipt["status"] == "measured"
    assert row["tinyasr_word_errors"] == 3
    assert row["tinyasr_wer"] == 1
    assert row["whisper_wer"] == 0
    assert row["rtf"] == 0.25
    assert row["peak_ram_mb"] > 0
    assert row["first_token_latency_ms"] == 30
    assert receipt["gates"]["M1_domain_qat"]["status"] == "qat_triggered"
    assert receipt["gates"]["M3_android_streaming"]["status"] == "pending_android_streaming_replay"


def test_pending_native_build_and_anchor_integrity(baseline, pin):
    assert (
        compare_offline(
            baseline, config=replace(pin, lib_path=pin.lib_path.with_name("missing.so"))
        )["status"]
        == "baseline_receipt_pending_native_build"
    )
    baseline.with_name("anchor.wav").write_bytes(b"changed")
    decoder = Mock()
    with pytest.raises(ValueError, match="WAV SHA-256 mismatch"):
        compare_offline(baseline, decode=decoder)
    decoder.assert_not_called()
