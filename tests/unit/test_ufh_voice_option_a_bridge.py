"""Offline checks for the UFH CPU voice bridge and CS-4 capture."""

from __future__ import annotations

import io
import json
import wave

import httpx
import pytest

from src.voice.contracts import VoiceEvent, VoiceTurn
from src.voice.http_clients import (
    CascadeBackendConfig,
    HumanPcmCaptureHook,
    PokkaMiniHttpSynthesizer,
    TranscribeCppStreamingTranscriber,
    VoiceServiceError,
    WhisperHttpTranscriber,
    build_cascade_backend,
    build_cascade_controller,
)
from src.voice.vad import SemanticEndOfTurnHook, SileroFrameVadAdapter

_ENV = {"RAYON_NUM_THREADS": "4"}
_SPEECH = b"\xe8\x03" * 512
_SILENCE = bytes(1024)
_ANSWER = "Nel 1963, 802.11n, 2.4Ghz, 5.0Ghz e pH. ID-X resta ID-X."
_ITALIAN = (
    "Nel millenovecento sessantatré, ottocentodue punto undici enne, "
    "due virgola quattro gigahertz, cinque virgola zero gigahertz e pi acca. ID-X resta ID-X."
)


def _wav(pcm):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return output.getvalue()


class _Chunks(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


def _snapshot(text, final=False):
    return f"data: {json.dumps({'text': text, 'final': final})}\n\n".encode()


def _unexpected_request(request):
    pytest.fail(f"unexpected HTTP request to {request.url}")


@pytest.mark.parametrize("threads", [None, "8", "6", "2", "four", "04", "4"])
def test_g20_pokka_startup_guard(monkeypatch, threads):
    if threads is None:
        monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("RAYON_NUM_THREADS", threads)
    transport = httpx.MockTransport(_unexpected_request)
    config = CascadeBackendConfig(voice_layout="option_a_pure_cpu")
    with httpx.Client(transport=transport) as client:
        if threads == "4":
            assert isinstance(PokkaMiniHttpSynthesizer(client), PokkaMiniHttpSynthesizer)
            with build_cascade_backend(
                config, whisper_client=client, voice_turn_client=client, qwentts_client=client
            ) as backend:
                assert isinstance(backend.synthesizer, PokkaMiniHttpSynthesizer)
                assert isinstance(backend.transcriber, TranscribeCppStreamingTranscriber)
            with pytest.raises(ValueError, match="RAYON_NUM_THREADS=4"):
                PokkaMiniHttpSynthesizer(client, env={})
        else:
            with pytest.raises(ValueError, match="RAYON_NUM_THREADS=4"):
                PokkaMiniHttpSynthesizer(client)
            with pytest.raises(ValueError, match="RAYON_NUM_THREADS=4"):
                build_cascade_backend(config)
            PokkaMiniHttpSynthesizer(client, env=_ENV)


def test_option_a_can_explicitly_use_frozen_whisper():
    def handle(request):
        assert request.url.port == 9000
        assert request.url.path == "/inference"
        return httpx.Response(200, json={"text": "fallback"})

    cfg = CascadeBackendConfig(voice_layout="option_a_pure_cpu", option_a_use_whisper=True)
    with build_cascade_backend(
        cfg, whisper_transport=httpx.MockTransport(handle), env=_ENV
    ) as backend:
        assert type(backend.transcriber) is WhisperHttpTranscriber
        assert backend.ingest(_wav(_SPEECH)) == "fallback"


@pytest.mark.parametrize(
    ("language", "voice", "expected"), [("it", "it", _ITALIAN), ("en", "en-us-f", _ANSWER)]
)
def test_option_a_silero_stt_eot_and_tts(tmp_path, language, voice, expected):
    unfinished, wait, finished = (
        ("Controlla e", "Allora...", "Controlla il dato.")
        if language == "it"
        else ("Check this and", "Um...", "Check the value.")
    )
    display = {"display_text": _ANSWER, "must_preserve": ["ID-X"]}
    upload = _wav(_SPEECH * 5 + _SILENCE * 30 + _SPEECH + _SILENCE * 17)
    posts = []

    def handle(request):
        if request.method == "GET":
            assert request.url.path == "/health"
            return httpx.Response(200, json={"status": "ok"})
        posts.append(request.url.port)
        if request.url.port == 9000:
            assert request.url.path == "/v1/audio/transcriptions"
            assert request.headers["accept"] == "text/event-stream"
            assert upload in request.content
            assert b'name="language"\r\n\r\n' + language.encode() in request.content
            first = _snapshot(unfinished)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                stream=_Chunks((first[:6], first[6:], _snapshot(wait), _snapshot(finished, True))),
            )
        body = json.loads(request.content)
        if request.url.port == 8000:
            assert request.url.path == "/v1/voice/turn"
            assert body["user_request"] == finished
            assert body["include_display"] is True
            assert body["must_preserve"] == ["ID-X"]
            rows = (
                ("answer.delta", {"text": _ANSWER}),
                ("display", {"payload": display}),
                ("preserve", {"values": ["ID-X"]}),
                ("done", {"cancel_token": "turn"}),
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(
                    f"event: {event}\ndata: "
                    f"{json.dumps(dict(fields, turn_id='turn', sequence=index))}\n\n"
                    for index, (event, fields) in enumerate(rows, 1)
                ),
            )
        assert request.url.port == 9002
        assert request.url.path == "/v1/audio/speech"
        assert body == {
            "input": expected,
            "language": language,
            "voice": voice,
            "response_format": "pcm",
        }
        return httpx.Response(
            200, headers={"content-type": "audio/pcm"}, stream=_Chunks((b"\x01\x00", b"\x02\x00"))
        )

    root = tmp_path / "capture"
    config = CascadeBackendConfig(
        voice_layout="option_a_pure_cpu",
        tts_respell=False,
        pcm_capture_hook=HumanPcmCaptureHook(root),
    )
    transport = httpx.MockTransport(handle)
    with (
        build_cascade_backend(
            config,
            whisper_transport=transport,
            voice_turn_transport=transport,
            qwentts_transport=transport,
            env=_ENV,
        ) as backend,
        build_cascade_controller(
            config,
            cascade_backend=backend,
            silero_vad=SileroFrameVadAdapter(infer_fn=lambda samples, rate: float(any(samples))),
        ) as controller,
    ):
        detector = controller.turn_detector
        hook = detector.policy.semantic_hook
        snapshots = backend.transcriber.stream_transcripts(upload, language=language)

        def frames_with_partial_transcripts():
            yield from [_SPEECH] * 5
            for state, frames in (
                ("unfinished", [_SILENCE] * 30 + [_SPEECH]),
                ("wait", [_SILENCE] * 16),
                ("finished", [_SILENCE]),
            ):
                partial = next(snapshots)
                assert hook.evaluate(partial, language=language).state == state
                detector.update_partial_transcript(partial)
                yield from frames

        try:
            boundary = controller.detect_turn_boundary(
                frames_with_partial_transcripts(), language=language
            )
            with pytest.raises(StopIteration):
                next(snapshots)
        finally:
            snapshots.close()
        assert boundary.boundary_detected
        assert boundary.frames_processed == 53
        assert boundary.eot_latency_ms == 544
        assert not boundary.semantic_extended
        assert detector.telemetry()["semantic_holds"] == 2

        ratio = boundary.speech_frames / boundary.frames_processed
        turn = VoiceTurn(
            "turn",
            "session",
            upload,
            language=language,
            transcript=finished,
            include_display=True,
            must_preserve=("ID-X",),
            metadata={"vad_speech_ratio": ratio},
        )
        events = list(controller.respond(turn))

    assert posts == [9000, 8000, 9002]
    assert VoiceEvent("text_delta", _ANSWER) in events
    assert VoiceEvent("display", display) in events
    assert VoiceEvent("preserve", ("ID-X",)) in events
    assert [event.payload for event in events if event.kind == "audio_chunk"] == [
        b"\x01\x00",
        b"\x02\x00",
    ]
    assert events[-1] == VoiceEvent("end")
    metadata = json.loads((root / "turns.jsonl").read_text())
    assert metadata == {
        "turn_id": "turn",
        "language": language,
        "duration_ms": 53 * 32,
        "sample_rate_hz": 16000,
        "vad_speech_ratio": ratio,
        "wav_file": metadata["wav_file"],
    }
    assert (root / metadata["wav_file"]).read_bytes() == upload


def test_wait_commits_after_grace_and_unfinished_respects_turn_cap():
    config = CascadeBackendConfig(voice_layout="option_a_pure_cpu")
    transport = httpx.MockTransport(_unexpected_request)
    with build_cascade_controller(
        config,
        env=_ENV,
        silero_vad=SileroFrameVadAdapter(infer_fn=lambda samples, rate: bool(any(samples)) * 1.0),
        whisper_transport=transport,
        voice_turn_transport=transport,
        qwentts_transport=transport,
    ) as controller:
        wait = controller.detect_turn_boundary(
            [_SPEECH] * 5 + [_SILENCE] * 27, partial_transcript="Um..."
        )
        assert wait.boundary_detected and wait.semantic_extended and wait.eot_latency_ms == 864
        held = controller.detect_turn_boundary(
            [_SPEECH] * 5 + [_SILENCE] * 27, partial_transcript="Check and"
        )
        assert not held.boundary_detected
        capped = controller.detect_turn_boundary(
            [_SPEECH] * 5 + [_SILENCE] * 940, partial_transcript="Check and"
        )
        assert capped.boundary_detected and capped.extension_reason == "max_turn_ms_cap"
    assert SemanticEndOfTurnHook().evaluate("Check and").extend


@pytest.mark.parametrize("final", [True, False])
def test_streaming_stt_returns_final_text_and_rejects_truncation(final):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Chunks((_snapshot("partial"), _snapshot("final text", final))),
        )
    )
    with httpx.Client(transport=transport) as client:
        transcriber = TranscribeCppStreamingTranscriber(client)
        if final:
            assert transcriber.transcribe(_wav(_SPEECH)) == "final text"
        else:
            with pytest.raises(VoiceServiceError, match="without a final transcript"):
                transcriber.transcribe(_wav(_SPEECH))


def test_cs4_capture_is_opt_in_and_pcm_stays_out_of_logs(tmp_path, caplog, capsys):
    pcm = b"private-raw-pcm!" * 32
    turn = VoiceTurn("../turn", "session", pcm, language="it")
    assert CascadeBackendConfig().pcm_capture_hook is None
    HumanPcmCaptureHook()(turn)
    assert list(tmp_path.iterdir()) == []

    capture = HumanPcmCaptureHook(tmp_path)
    capture(turn)
    capture(turn)
    rows = [json.loads(line) for line in (tmp_path / "turns.jsonl").read_text().splitlines()]
    assert len({row["wav_file"] for row in rows}) == 2
    for row in rows:
        assert row["turn_id"] == turn.turn_id
        assert row["vad_speech_ratio"] is None
        with wave.open(str(tmp_path / row["wav_file"]), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
            assert wav.readframes(wav.getnframes()) == pcm
    assert "private-raw-pcm" not in (tmp_path / "turns.jsonl").read_text()
    assert not caplog.records
    assert capsys.readouterr() == ("", "")
