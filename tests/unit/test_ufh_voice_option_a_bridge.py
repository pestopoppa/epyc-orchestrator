"""Offline checks for the UFH CPU voice bridge and CS-4 capture."""

from __future__ import annotations

import io
import json
import wave

import httpx
import pytest

from src.api.multimodal_drawer import DEFAULT_VOICE_LAYOUT
from src.voice.contracts import VoiceEvent, VoiceTurn
from src.voice.http_clients import (
    OPTION_A_STT_DEFAULT_MODEL,
    CascadeBackendConfig,
    HumanPcmCaptureHook,
    PokkaMiniHttpSynthesizer,
    QwenTtsHttpSynthesizer,
    TranscribeCppStreamingTranscriber,
    VoiceServiceError,
    WhisperHttpTranscriber,
    build_cascade_backend,
    build_cascade_controller,
)
from src.voice.vad import (
    CS22_V1_MIN_SILENCE_MS,
    CS22_V1_SILERO_THRESHOLD,
    ControllerVadConfig,
    Qwen3EotHook,
    SemanticEndOfTurnHook,
    SileroFrameVadAdapter,
)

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
    config = CascadeBackendConfig()
    assert config.voice_layout == DEFAULT_VOICE_LAYOUT == "option_a_pure_cpu"
    with httpx.Client(transport=transport) as client:
        if threads == "4":
            assert isinstance(PokkaMiniHttpSynthesizer(client), PokkaMiniHttpSynthesizer)
            with build_cascade_backend(
                whisper_client=client, voice_turn_client=client, qwentts_client=client
            ) as backend:
                assert isinstance(backend.synthesizer, PokkaMiniHttpSynthesizer)
                assert isinstance(backend.transcriber, TranscribeCppStreamingTranscriber)
            with pytest.raises(ValueError, match="RAYON_NUM_THREADS=4"):
                PokkaMiniHttpSynthesizer(client, env={})
        else:
            with pytest.raises(ValueError, match="RAYON_NUM_THREADS=4"):
                PokkaMiniHttpSynthesizer(client)
            with pytest.raises(ValueError, match="RAYON_NUM_THREADS=4"):
                build_cascade_backend()
            PokkaMiniHttpSynthesizer(client, env=_ENV)


@pytest.mark.parametrize(
    "config",
    [
        CascadeBackendConfig(voice_layout="whisper_qwentts"),
        CascadeBackendConfig(tts_backend="qwen_tts"),
    ],
)
def test_explicit_option_b_does_not_require_pokka_threads(config):
    with build_cascade_backend(config, env={}) as backend:
        assert isinstance(backend.transcriber, WhisperHttpTranscriber)
        assert isinstance(backend.synthesizer, QwenTtsHttpSynthesizer)


@pytest.mark.parametrize("model", ["parakeet_v3_q8", "whisper"])
def test_option_a_streaming_model_override(model):
    def handle(request):
        assert request.url.path == "/v1/audio/transcriptions"
        assert f'name="model"\r\n\r\n{model}\r\n'.encode() in request.content
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_snapshot("ok", True)
        )

    config = CascadeBackendConfig(option_a_stt_model=model)
    with build_cascade_backend(
        config, whisper_transport=httpx.MockTransport(handle), env=_ENV
    ) as backend:
        assert backend.ingest(_wav(_SPEECH)) == "ok"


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
    upload = _wav(_SPEECH * 5 + _SILENCE * 40 + _SPEECH + _SILENCE * 39)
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
            assert b'name="model"\r\n\r\nnemotron_3_5_q8:1120\r\n' in request.content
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
            env=_ENV,
            silero_vad=SileroFrameVadAdapter(infer_fn=lambda samples, rate: float(any(samples))),
        ) as controller,
    ):
        detector = controller.turn_detector
        assert config.option_a_stt_model == OPTION_A_STT_DEFAULT_MODEL == "nemotron_3_5_q8:1120"
        assert detector.config == ControllerVadConfig.for_cs22_v1()
        assert detector.config.speech_prob_threshold == CS22_V1_SILERO_THRESHOLD == 0.35
        assert detector.config.silence_threshold_ms == CS22_V1_MIN_SILENCE_MS == 1200
        hook = detector.policy.semantic_hook
        snapshots = backend.transcriber.stream_transcripts(upload, language=language)

        def frames_with_partial_transcripts():
            yield from [_SPEECH] * 5
            for state, frames in (
                ("unfinished", [_SILENCE] * 40 + [_SPEECH]),
                ("wait", [_SILENCE] * 38),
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
        assert boundary.frames_processed == 85
        assert boundary.eot_latency_ms == 1248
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
        "duration_ms": 85 * 32,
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
            [_SPEECH] * 5 + [_SILENCE] * 49, partial_transcript="Um..."
        )
        assert wait.boundary_detected and wait.semantic_extended and wait.eot_latency_ms == 1568
        held = controller.detect_turn_boundary(
            [_SPEECH] * 5 + [_SILENCE] * 49, partial_transcript="Check and"
        )
        assert not held.boundary_detected
        capped = controller.detect_turn_boundary(
            [_SPEECH] * 5 + [_SILENCE] * 940, partial_transcript="Check and"
        )
        assert capped.boundary_detected and capped.extension_reason == "max_turn_ms_cap"
    assert SemanticEndOfTurnHook().evaluate("Check and").extend


@pytest.mark.parametrize("path", ["/v1/completions", "/completion"])
def test_qwen3_eot_flag_states_and_timeout(monkeypatch, path):
    calls = []
    labels = iter([" finished\n", "unfinished", "wait", "invalid"])

    def handle(request):
        calls.append(request)
        assert request.url.path == path
        payload = json.loads(request.content)
        assert payload["temperature"] == 0.0
        assert '"Check and"' in payload["prompt"]
        if path == "/v1/completions":
            assert payload["model"] == "Qwen3-1.7B"
        label = next(labels, None)
        if label is None:
            raise httpx.ReadTimeout("classifier timed out", request=request)
        body = {"choices": [{"text": label}]} if path == "/v1/completions" else {"content": label}
        return httpx.Response(200, json=body)

    flag = "ORCHESTRATOR_VOICE_QWEN3_EOT"
    monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_VOICE_QWEN3_EOT_URL", f"http://eot.test{path}")
    expected = SemanticEndOfTurnHook(three_state=True).evaluate("Check and", language="en")
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert Qwen3EotHook(client).evaluate("Check and", language="en") == expected
        assert calls == []

        monkeypatch.setenv(flag, "1")
        hook = Qwen3EotHook(client)
        for state in ("finished", "unfinished", "wait"):
            decision = hook.evaluate("Check and", language="en")
            assert decision.state == state
            assert decision.extend == (state != "finished")
        assert hook.evaluate("Check and", language="en") == expected  # Malformed label
        assert hook.evaluate("Check and", language="en") == expected  # Timeout
        assert len(calls) == 5


def test_option_a_detector_requests_one_classification_per_hypothesis():
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"choices": [{"text": "wait"}]})

    transport = httpx.MockTransport(_unexpected_request)
    with (
        httpx.Client(base_url="http://eot.test", transport=httpx.MockTransport(handle)) as client,
        build_cascade_controller(
            env={**_ENV, "ORCHESTRATOR_VOICE_QWEN3_EOT": "1"},
            silero_vad=SileroFrameVadAdapter(infer_fn=lambda samples, rate: float(any(samples))),
            qwen3_eot_client=client,
            whisper_transport=transport,
            voice_turn_transport=transport,
            qwentts_transport=transport,
        ) as controller,
    ):
        detector = controller.turn_detector
        assert detector.push_pcm(_SPEECH * 5 + _SILENCE * 37, partial_transcript="Done.") is None
        assert calls == []
        boundary = detector.push_pcm(_SILENCE * 12)
        assert boundary.boundary_detected and boundary.semantic_extended
        assert boundary.eot_latency_ms == 1568
        assert len(calls) == 1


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
