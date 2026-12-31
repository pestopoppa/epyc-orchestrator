"""Socket-blocked coverage for the TinyASR engine-v2 phrase list and offline receipt."""

import ctypes
import hashlib
import io
import json
import socket
import wave
from unittest.mock import Mock

import pytest

from scripts.benchmark.tinyasr_vs_whisper_offline_compare import compare_three_way
from src.voice import (
    TinyASRDecodeResult,
    TinyASRHotwordConfig,
    TinyASRPinConfig,
    TinyASRTranscriber,
)


@pytest.fixture(autouse=True)
def block_sockets(monkeypatch):
    def refuse(*_args, **_kwargs):
        pytest.fail("offline comparison attempted a socket connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def _wav(value):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(value * 160)
    return buffer.getvalue()


def test_phrase_limit_and_defaults():
    phrases = tuple(f"term {index}" for index in range(2000))
    config = TinyASRHotwordConfig(phrases)
    assert config.phrases == phrases
    assert (config.boost, config.beam, config.max_phrases) == (1.3, 4, 2000)
    with pytest.raises(ValueError, match="2,000"):
        TinyASRHotwordConfig((*phrases, phrases[0]))
    with pytest.raises(ValueError, match="2,000"):
        TinyASRHotwordConfig(phrases, max_phrases=2001)
    with pytest.raises(ValueError, match="max_phrases"):
        TinyASRHotwordConfig(phrases, max_phrases=1)
    assert TinyASRHotwordConfig((" Ｑwen4 ", "qwen4", "Qwen\n Coder", " ")).phrases == (
        "Qwen4",
        "Qwen Coder",
    )
    assert {
        "Qwen4",
        "MI210",
        "DFlash2",
        "GateSight",
        "MOBIUS",
        "llama-server",
        "AutoPilot",
        "epyc-orchestrator",
    } <= set(TinyASRHotwordConfig.domain_defaults().phrases)
    with pytest.raises(ValueError, match="NUL"):
        TinyASRHotwordConfig(("x\0y",))


@pytest.mark.parametrize("boost", [0, -1, float("nan"), float("inf"), 1e100, 1e-100])
def test_invalid_boost(boost):
    with pytest.raises(ValueError, match="boost"):
        TinyASRHotwordConfig(("Qwen4",), boost=boost)


@pytest.mark.parametrize("supports_hotwords", [False, True])
def test_engine_v2_phrase_binding_and_older_abi_fallback(tmp_path, supports_hotwords):
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"fixture")
    digest = hashlib.sha256(b"fixture").hexdigest()
    pin = TinyASRPinConfig(
        "a" * 40,
        digest,
        ("c-api",),
        "en",
        2,
        artifact,
        artifact,
        artifact,
        digest,
        hotwords=TinyASRHotwordConfig(("Qwen4", "café")),
    )
    api = Mock()
    api.tinyasr_version.return_value = 10
    api.tinyasr_load.return_value = 1
    api.tinyasr_file_new.return_value = 2
    api.tinyasr_file_next.side_effect = [None, b'[{"text":"Qwen4"}]', None]
    if not supports_hotwords:
        del api.tinyasr_file_set_phrases

    with TinyASRTranscriber(pin, loader=lambda _: api) as engine:
        result = engine.transcribe_measured(_wav(b"\0\0"))

    assert result.transcript == "Qwen4"
    assert result.hotwords_applied is supports_hotwords
    api.tinyasr_file_free.assert_called_once_with(2)
    if supports_hotwords:
        assert result.fallback_reason is None
        api.tinyasr_file_set_phrases.assert_called_once_with(2, "Qwen4\ncafé".encode(), 1.3)
        assert api.tinyasr_file_set_phrases.argtypes == [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_float,
        ]
        names = [call[0] for call in api.mock_calls]
        assert names.index("tinyasr_file_set_phrases") < names.index("tinyasr_file_push")
        assert api.tinyasr_file_new.call_args.args[2] == 4
    else:
        assert result.fallback_reason == "engine_v2_phrase_symbol_unavailable"
        assert api.tinyasr_file_new.call_args.args[2] == 2


def mock_receipt(tmp_path):
    anchors = []
    for index, (corpus, reference, whisper) in enumerate(
        (
            ("CS-4 fixture", "Open the notes", "Open the notes"),
            (
                "domain fixture",
                "Run llama-server and Qwen Coder twice, Qwen Coder",
                "Run llama server and Qwen Coder twice",
            ),
        )
    ):
        name = f"clip-{index}.wav"
        audio = _wav(bytes([index, 0]))
        (tmp_path / name).write_bytes(audio)
        anchors.append(
            {
                "id": name,
                "wav": name,
                "wav_sha256": hashlib.sha256(audio).hexdigest(),
                "corpus": corpus,
                "language": "en",
                "reference": reference,
                "whisper_transcript": whisper,
            }
        )
    baseline = tmp_path / "mock-whisper.json"
    baseline.write_text(json.dumps({"anchors": anchors}), encoding="utf-8")
    plain = Mock(
        side_effect=[
            TinyASRDecodeResult("Open notes", 1),
            TinyASRDecodeResult("Run llama server and Qwen code twice MI210", 2),
        ]
    )
    hotwords = Mock(
        side_effect=[
            TinyASRDecodeResult("Open the notes", 1, True),
            TinyASRDecodeResult("Run llama server and Qwen Coder twice Qwen Coder", 2, True),
        ]
    )
    receipt = compare_three_way(baseline, mock_decoders=(plain, hotwords))
    return baseline, receipt


def test_three_way_receipt_and_phrase_wer(tmp_path):
    baseline, receipt = mock_receipt(tmp_path)
    assert receipt["schema"] == "tinyasr_vs_whisper_offline/v2"
    assert receipt["status"] == "mock"
    assert receipt["baseline_sha256"] == hashlib.sha256(baseline.read_bytes()).hexdigest()
    assert len(receipt["anchors"]) == 2
    cs4, domain = receipt["anchors"]
    assert cs4["arms"]["tinyasr_plain"]["technical_term_wer"] is None
    plain, hotwords, whisper = (
        domain["arms"][name] for name in ("tinyasr_plain", "tinyasr_hotwords", "whisper_frozen")
    )
    assert plain["reference_technical_terms"] == 3
    assert plain["technical_term_errors"] == 2
    assert plain["technical_term_wer"] == pytest.approx(2 / 3)
    assert hotwords["technical_term_wer"] == hotwords["wer"] == 0
    assert hotwords["hotwords_applied"]
    assert hotwords["cpu_latency_ms"] >= 0
    assert hotwords["peak_ram_mb"] > 0
    assert whisper["technical_term_wer"] == pytest.approx(1 / 3)
    assert whisper["cpu_latency_ms"] is whisper["peak_ram_mb"] is None
    assert receipt["summary"]["tinyasr_plain"]["technical_term_wer"] == pytest.approx(2 / 3)
    json.dumps(receipt, allow_nan=False)

    frozen_only = compare_three_way(baseline)
    assert frozen_only["status"] == "baseline_only"
    assert frozen_only["anchors"][1]["arms"]["tinyasr_hotwords"] is None
    assert frozen_only["summary"]["whisper_frozen"] == receipt["summary"]["whisper_frozen"]

    baseline.with_name(domain["id"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="WAV SHA-256 mismatch"):
        compare_three_way(baseline)
