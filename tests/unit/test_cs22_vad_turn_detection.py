"""CS-22 tests and deterministic CS-4 hesitation benchmark for VAD & turn detection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import struct

import httpx
import pytest

import src.voice as voice_pkg
from src.voice.cascade import CascadeBackend
from src.voice.contracts import VoiceEvent
from src.voice.controller import VoiceController
from src.voice.http_clients import (
    CascadeBackendConfig,
    InMemoryAudioQueue,
    WhisperHttpTranscriber,
    build_cascade_backend,
)
from src.voice.vad import (
    WHISPER_CPP_TEST_FIXTURE_SILERO_BYTES,
    WHISPER_CPP_TEST_FIXTURE_SILERO_PATH,
    WHISPER_CPP_TEST_FIXTURE_SILERO_SHA256,
    ControllerVadConfig,
    EndOfTurnPolicy,
    EnergyZeroCrossingVad,
    SemanticEndOfTurnHook,
    SileroFrameVadAdapter,
    SileroVadWeightPin,
    TurnBoundaryEvent,
    TurnDetector,
    VadWeightPinError,
    WhisperBuiltInVadConfig,
    audit_whisper_cpp_silero_fixture,
    verify_silero_vad_weights,
)


SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 512
FRAME_MS = 32.0


def _minimal_wav_16k() -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, SAMPLE_RATE_HZ, SAMPLE_RATE_HZ * 2, 2, 16)
    data = b"\x00\x00" * FRAME_SAMPLES
    body = (
        b"WAVEfmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _synthesize_speech_pcm(
    duration_ms: int,
    *,
    amplitude: float = 9500.0,
    f0_hz: float = 145.0,
    noise_amp: float = 0.0,
    seed_offset: int = 0,
) -> bytes:
    """Synthesize deterministic 16 kHz s16le voiced speech-like PCM."""
    sample_count = int(round((duration_ms / 1000.0) * SAMPLE_RATE_HZ))
    samples: list[int] = []
    for idx in range(sample_count):
        t = idx / SAMPLE_RATE_HZ
        # Multi-harmonic speech envelope with syllabic AM modulation (~4.5 Hz).
        syllable_env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 4.5 * t + seed_offset * 0.3)
        voiced = (
            0.60 * math.sin(2.0 * math.pi * f0_hz * t)
            + 0.28 * math.sin(2.0 * math.pi * (2.0 * f0_hz) * t + 0.4)
            + 0.12 * math.sin(2.0 * math.pi * (3.0 * f0_hz) * t + 0.8)
        )
        noise = 0.0
        if noise_amp > 0.0:
            noise = noise_amp * math.sin(2.0 * math.pi * 1733.0 * t + idx * 0.17)
        val = int(max(-32767, min(32767, round(amplitude * syllable_env * voiced + noise))))
        samples.append(val)
    return struct.pack(f"<{sample_count}h", *samples)


def _synthesize_silence_pcm(
    duration_ms: int,
    *,
    noise_amp: float = 0.0,
    seed_offset: int = 0,
) -> bytes:
    """Synthesize deterministic 16 kHz s16le silence or low-level stationary noise."""
    sample_count = int(round((duration_ms / 1000.0) * SAMPLE_RATE_HZ))
    if noise_amp <= 0.0:
        return b"\x00\x00" * sample_count
    samples: list[int] = []
    for idx in range(sample_count):
        t = idx / SAMPLE_RATE_HZ
        val = noise_amp * (
            0.55 * math.sin(2.0 * math.pi * 211.0 * t + seed_offset)
            + 0.45 * math.sin(2.0 * math.pi * 1597.0 * t + idx * 0.13)
        )
        samples.append(int(max(-32767, min(32767, round(val)))))
    return struct.pack(f"<{sample_count}h", *samples)


@dataclass(frozen=True)
class Cs4HesitationClip:
    clip_id: str
    stratum: str
    language: str
    pcm: bytes
    true_speech_end_ms: float
    mid_pause_ms: int
    partial_transcripts_by_frame: dict[int, str]
    has_noise_floor: bool


def build_cs4_hesitation_corpus() -> tuple[Cs4HesitationClip, ...]:
    """Build a deterministic 24-clip 16 kHz s16le CS-4 hesitation benchmark corpus."""
    clips: list[Cs4HesitationClip] = []

    clean_specs = [
        ("clean_en_01", "en", 1280, "Check the orchestrator health endpoint.", 0.0, 140.0),
        ("clean_it_01", "it", 1440, "Controlla lo stato della coda vocale.", 0.0, 155.0),
        ("clean_de_01", "de", 1344, "Wie lautet der aktuelle Build-Status?", 0.0, 135.0),
        ("clean_fr_01", "fr", 1536, "Lance les tests unitaires du module.", 0.0, 165.0),
        ("clean_en_noisy", "en", 1408, "Summarize today's benchmark report.", 260.0, 150.0),
        ("clean_it_noisy", "it", 1472, "Mostra il risultato finale!", 280.0, 160.0),
    ]
    for idx, (clip_id, lang, speech_ms, text, noise_amp, f0) in enumerate(clean_specs):
        pcm = _synthesize_speech_pcm(speech_ms, f0_hz=f0, noise_amp=noise_amp, seed_offset=idx)
        pcm += _synthesize_silence_pcm(1280, noise_amp=noise_amp, seed_offset=idx)
        clips.append(
            Cs4HesitationClip(
                clip_id=clip_id,
                stratum="clean_turn",
                language=lang,
                pcm=pcm,
                true_speech_end_ms=float(speech_ms),
                mid_pause_ms=0,
                partial_transcripts_by_frame={1: text},
                has_noise_floor=noise_amp > 0.0,
            )
        )

    short_pause_specs = [
        ("short_en_01", "en", 960, 288, 960, "Open the file", "Open the file in editor.", 0.0),
        ("short_it_01", "it", 1024, 320, 896, "Apri il file", "Apri il file di configurazione.", 0.0),
        ("short_de_01", "de", 960, 352, 960, "Zeige mir", "Zeige mir die letzten Logs.", 0.0),
        ("short_fr_01", "fr", 896, 384, 960, "Ouvre le", "Ouvre le journal système.", 0.0),
        ("short_en_02", "en", 960, 416, 896, "Run pytest", "Run pytest on the voice suite.", 240.0),
        ("short_it_02", "it", 1024, 256, 960, "Verifica", "Verifica tutti i parametri.", 250.0),
    ]
    for idx, (clip_id, lang, s1_ms, pause_ms, s2_ms, p1, p2, noise_amp) in enumerate(
        short_pause_specs
    ):
        resume_frame = int((s1_ms + pause_ms) // FRAME_MS) + 2
        pcm = (
            _synthesize_speech_pcm(s1_ms, f0_hz=145.0 + idx * 4, noise_amp=noise_amp, seed_offset=idx)
            + _synthesize_silence_pcm(pause_ms, noise_amp=noise_amp, seed_offset=idx)
            + _synthesize_speech_pcm(s2_ms, f0_hz=150.0 + idx * 4, noise_amp=noise_amp, seed_offset=idx + 10)
            + _synthesize_silence_pcm(1280, noise_amp=noise_amp, seed_offset=idx)
        )
        clips.append(
            Cs4HesitationClip(
                clip_id=clip_id,
                stratum="short_mid_pause",
                language=lang,
                pcm=pcm,
                true_speech_end_ms=float(s1_ms + pause_ms + s2_ms),
                mid_pause_ms=pause_ms,
                partial_transcripts_by_frame={1: p1, resume_frame: p2},
                has_noise_floor=noise_amp > 0.0,
            )
        )

    long_filler_specs = [
        ("hes_en_um", "en", 960, 576, 960, "I need to check, um", "I need to check, um, the latency logs.", 0.0),
        ("hes_en_uh", "en", 1024, 672, 896, "Can you send uh", "Can you send uh the status summary?", 250.0),
        ("hes_it_allora", "it", 960, 640, 960, "Vorrei controllare allora", "Vorrei controllare allora il file yaml.", 0.0),
        ("hes_it_cioe", "it", 960, 736, 960, "Intendo dire cioè", "Intendo dire cioè il modello vocale.", 240.0),
        ("hes_de_aehm", "de", 1024, 608, 896, "Wir sollten ähm", "Wir sollten ähm den Dienst neu starten.", 0.0),
        ("hes_de_also", "de", 960, 704, 960, "Prüfe bitte also", "Prüfe bitte also die Konfiguration.", 0.0),
        ("hes_fr_euh", "fr", 960, 640, 960, "Je veux vérifier euh", "Je veux vérifier euh le statut du serveur.", 0.0),
        ("hes_fr_ducoup", "fr", 1024, 736, 896, "On peut lancer du coup", "On peut lancer du coup la suite complète.", 260.0),
    ]
    for idx, (clip_id, lang, s1_ms, pause_ms, s2_ms, p1, p2, noise_amp) in enumerate(
        long_filler_specs
    ):
        resume_frame = int((s1_ms + pause_ms) // FRAME_MS) + 2
        pcm = (
            _synthesize_speech_pcm(s1_ms, f0_hz=140.0 + idx * 5, noise_amp=noise_amp, seed_offset=idx + 20)
            + _synthesize_silence_pcm(pause_ms, noise_amp=noise_amp, seed_offset=idx + 20)
            + _synthesize_speech_pcm(s2_ms, f0_hz=148.0 + idx * 5, noise_amp=noise_amp, seed_offset=idx + 30)
            + _synthesize_silence_pcm(1280, noise_amp=noise_amp, seed_offset=idx + 20)
        )
        clips.append(
            Cs4HesitationClip(
                clip_id=clip_id,
                stratum="long_hesitation_filler",
                language=lang,
                pcm=pcm,
                true_speech_end_ms=float(s1_ms + pause_ms + s2_ms),
                mid_pause_ms=pause_ms,
                partial_transcripts_by_frame={1: p1, resume_frame: p2},
                has_noise_floor=noise_amp > 0.0,
            )
        )

    clause_specs = [
        ("clause_en_and", "en", 960, 576, 960, "Check the health probe and", "Check the health probe and print metrics.", 0.0),
        ("clause_it_ma", "it", 960, 640, 960, "Esegui il test ma", "Esegui il test ma conserva i log.", 0.0),
        ("clause_de_weil", "de", 1024, 672, 896, "Stoppe die Schleife weil", "Stoppe die Schleife weil der Speicher voll ist.", 240.0),
        ("clause_fr_mais", "fr", 960, 704, 960, "Garde la session ouverte mais", "Garde la session ouverte mais annule le TTS.", 0.0),
    ]
    for idx, (clip_id, lang, s1_ms, pause_ms, s2_ms, p1, p2, noise_amp) in enumerate(clause_specs):
        resume_frame = int((s1_ms + pause_ms) // FRAME_MS) + 2
        pcm = (
            _synthesize_speech_pcm(s1_ms, f0_hz=152.0 + idx * 5, noise_amp=noise_amp, seed_offset=idx + 40)
            + _synthesize_silence_pcm(pause_ms, noise_amp=noise_amp, seed_offset=idx + 40)
            + _synthesize_speech_pcm(s2_ms, f0_hz=158.0 + idx * 5, noise_amp=noise_amp, seed_offset=idx + 50)
            + _synthesize_silence_pcm(1280, noise_amp=noise_amp, seed_offset=idx + 40)
        )
        clips.append(
            Cs4HesitationClip(
                clip_id=clip_id,
                stratum="incomplete_clause_pause",
                language=lang,
                pcm=pcm,
                true_speech_end_ms=float(s1_ms + pause_ms + s2_ms),
                mid_pause_ms=pause_ms,
                partial_transcripts_by_frame={1: p1, resume_frame: p2},
                has_noise_floor=noise_amp > 0.0,
            )
        )

    assert len(clips) == 24
    return tuple(clips)


def _nearest_rank(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(1, math.ceil((pct / 100.0) * len(ordered))) - 1
    return round(ordered[idx], 4)


def _evaluate_whisper_builtin_arm(
    clips: tuple[Cs4HesitationClip, ...],
    vad_cfg: WhisperBuiltInVadConfig,
) -> dict[str, object]:
    """Evaluate whisper.cpp built-in VAD segmenter behavior on the CS-4 corpus."""
    detector = EnergyZeroCrossingVad()
    frame_bytes = FRAME_SAMPLES * 2
    false_cuts = 0
    missed_eots = 0
    valid_latencies: list[float] = []
    clean_latencies: list[float] = []

    for clip in clips:
        detector.reset()
        speech_run_ms = 0.0
        silence_run_ms = 0.0
        in_speech_segment = False
        first_cut_ms: float | None = None
        frame_count = len(clip.pcm) // frame_bytes

        for f_idx in range(frame_count):
            frame = clip.pcm[f_idx * frame_bytes : (f_idx + 1) * frame_bytes]
            prob = detector.frame_speech_probability(frame, sample_rate_hz=SAMPLE_RATE_HZ)
            t_end_ms = (f_idx + 1) * FRAME_MS
            if prob >= vad_cfg.threshold:
                speech_run_ms += FRAME_MS
                silence_run_ms = 0.0
                if speech_run_ms >= vad_cfg.min_speech_duration_ms:
                    in_speech_segment = True
            else:
                if in_speech_segment:
                    silence_run_ms += FRAME_MS
                    if silence_run_ms >= vad_cfg.min_silence_duration_ms:
                        first_cut_ms = t_end_ms
                        break

        if first_cut_ms is None:
            missed_eots += 1
        elif first_cut_ms < clip.true_speech_end_ms:
            false_cuts += 1
        else:
            latency = first_cut_ms - clip.true_speech_end_ms
            valid_latencies.append(latency)
            if clip.stratum == "clean_turn":
                clean_latencies.append(latency)

    total = len(clips)
    return {
        "total_clips": total,
        "false_cuts": false_cuts,
        "false_cut_rate_pct": round((false_cuts / total) * 100.0, 2),
        "missed_eots": missed_eots,
        "missed_eot_rate_pct": round((missed_eots / total) * 100.0, 2),
        "valid_eot_count": len(valid_latencies),
        "p50_eot_latency_ms": _nearest_rank(valid_latencies, 50.0) if valid_latencies else None,
        "p95_eot_latency_ms": _nearest_rank(valid_latencies, 95.0) if valid_latencies else None,
        "clean_p50_eot_latency_ms": _nearest_rank(clean_latencies, 50.0) if clean_latencies else None,
        "clean_p95_eot_latency_ms": _nearest_rank(clean_latencies, 95.0) if clean_latencies else None,
        "min_silence_duration_ms": vad_cfg.min_silence_duration_ms,
        "streaming_capable": False,
    }


def _evaluate_controller_arm(
    clips: tuple[Cs4HesitationClip, ...],
    detector: TurnDetector,
) -> dict[str, object]:
    false_cuts = 0
    missed_eots = 0
    valid_latencies: list[float] = []
    clean_latencies: list[float] = []

    for clip in clips:
        chunk_bytes = FRAME_SAMPLES * 2 * 2  # 64 ms streaming chunks
        chunks = [
            clip.pcm[offset : offset + chunk_bytes]
            for offset in range(0, len(clip.pcm), chunk_bytes)
        ]
        event = detector.detect_turn_boundary(
            chunks,
            language=clip.language,
            partial_transcripts_by_frame=clip.partial_transcripts_by_frame,
        )
        if not event.boundary_detected or event.eot_detected_ms is None:
            missed_eots += 1
        elif event.eot_detected_ms < clip.true_speech_end_ms:
            false_cuts += 1
        else:
            latency = event.eot_detected_ms - clip.true_speech_end_ms
            valid_latencies.append(latency)
            if clip.stratum == "clean_turn":
                clean_latencies.append(latency)

    total = len(clips)
    return {
        "total_clips": total,
        "false_cuts": false_cuts,
        "false_cut_rate_pct": round((false_cuts / total) * 100.0, 2),
        "missed_eots": missed_eots,
        "missed_eot_rate_pct": round((missed_eots / total) * 100.0, 2),
        "valid_eot_count": len(valid_latencies),
        "semantic_holds": detector.telemetry()["semantic_holds"],
        "p50_eot_latency_ms": _nearest_rank(valid_latencies, 50.0) if valid_latencies else None,
        "p95_eot_latency_ms": _nearest_rank(valid_latencies, 95.0) if valid_latencies else None,
        "clean_p50_eot_latency_ms": _nearest_rank(clean_latencies, 50.0) if clean_latencies else None,
        "clean_p95_eot_latency_ms": _nearest_rank(clean_latencies, 95.0) if clean_latencies else None,
        "silence_threshold_ms": detector.config.silence_threshold_ms,
        "hesitation_grace_ms": (
            detector.config.hesitation_grace_ms
            if detector.policy.semantic_hook is not None
            else 0
        ),
        "streaming_capable": True,
    }


def run_cs4_vad_comparison() -> dict[str, dict[str, object]]:
    """Run deterministic head-to-head CS-4 evaluation across whisper.cpp and controller VAD arms."""
    clips = build_cs4_hesitation_corpus()
    whisper_default = WhisperBuiltInVadConfig(
        enabled=True,
        model_path=WHISPER_CPP_TEST_FIXTURE_SILERO_PATH,
        threshold=0.50,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
        speech_pad_ms=30,
        samples_overlap=0.10,
        allow_test_fixture=True,
    )
    whisper_tuned = WhisperBuiltInVadConfig(
        enabled=True,
        model_path=WHISPER_CPP_TEST_FIXTURE_SILERO_PATH,
        threshold=0.50,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_pad_ms=30,
        samples_overlap=0.10,
        allow_test_fixture=True,
    )
    ctrl_500 = TurnDetector(
        ControllerVadConfig(silence_threshold_ms=500, hesitation_grace_ms=0),
        semantic_hook=None,
    )
    ctrl_700 = TurnDetector(
        ControllerVadConfig(silence_threshold_ms=700, hesitation_grace_ms=0),
        semantic_hook=None,
    )
    ctrl_semantic = TurnDetector(
        ControllerVadConfig(silence_threshold_ms=500, hesitation_grace_ms=350),
        semantic_hook=SemanticEndOfTurnHook(hesitation_grace_ms=350),
    )
    return {
        "whisper_builtin_vad_default_100ms": _evaluate_whisper_builtin_arm(clips, whisper_default),
        "whisper_builtin_vad_tuned_500ms": _evaluate_whisper_builtin_arm(clips, whisper_tuned),
        "controller_vad_silence_500ms": _evaluate_controller_arm(clips, ctrl_500),
        "controller_vad_silence_700ms": _evaluate_controller_arm(clips, ctrl_700),
        "controller_vad_with_semantic_eot": _evaluate_controller_arm(clips, ctrl_semantic),
    }


def test_silero_weight_pin_rejects_test_fixture_and_verifies_production_pins(tmp_path: Path):
    fixture = Path(WHISPER_CPP_TEST_FIXTURE_SILERO_PATH)
    assert fixture.exists()

    audit = audit_whisper_cpp_silero_fixture()
    assert audit.exists is True
    assert audit.size_bytes == WHISPER_CPP_TEST_FIXTURE_SILERO_BYTES
    assert audit.sha256 == WHISPER_CPP_TEST_FIXTURE_SILERO_SHA256
    assert audit.is_test_fixture is True
    assert audit.production_pinned is False
    assert audit.verified is True

    with pytest.raises(VadWeightPinError, match="test-fixture"):
        verify_silero_vad_weights(fixture, require_production_pin=True, allow_test_fixture=False)

    with pytest.raises(VadWeightPinError, match="test-fixture"):
        SileroFrameVadAdapter(model_path=fixture, require_production_pin=True)

    adapter = SileroFrameVadAdapter(
        model_path=fixture,
        pin=SileroVadWeightPin(
            expected_sha256=WHISPER_CPP_TEST_FIXTURE_SILERO_SHA256,
            expected_bytes=WHISPER_CPP_TEST_FIXTURE_SILERO_BYTES,
            is_test_fixture=True,
        ),
        allow_test_fixture=True,
        infer_fn=lambda samples, sr: 0.9 if max(abs(x) for x in samples) > 0.05 else 0.05,
    )
    assert adapter.weight_audit is not None
    assert adapter.weight_audit.is_test_fixture is True
    speech_frame = _synthesize_speech_pcm(32)[: FRAME_SAMPLES * 2]
    assert adapter.frame_speech_probability(speech_frame) == pytest.approx(0.9)

    prod_weights = tmp_path / "ggml-silero-v6.2.0.bin"
    payload = b"silero-prod-weights-stub-v6.2.0"
    prod_weights.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    with pytest.raises(VadWeightPinError, match="No production Silero VAD weight pin"):
        verify_silero_vad_weights(prod_weights, require_production_pin=True)

    prod_pin = SileroVadWeightPin(expected_sha256=digest, expected_bytes=len(payload))
    prod_audit = verify_silero_vad_weights(prod_weights, pin=prod_pin, require_production_pin=True)
    assert prod_audit.production_pinned is True
    assert prod_audit.is_test_fixture is False
    assert prod_audit.verified is True

    bad_pin = SileroVadWeightPin(expected_sha256="0" * 64)
    with pytest.raises(VadWeightPinError, match="SHA-256 mismatch"):
        verify_silero_vad_weights(prod_weights, pin=bad_pin, require_production_pin=True)


def test_whisper_builtin_vad_config_cli_and_http_multipart_contract(tmp_path: Path):
    prod_file = tmp_path / "ggml-silero-v6.2.0.bin"
    payload = b"silero-ggml-binary"
    prod_file.write_bytes(payload)
    pin = SileroVadWeightPin(expected_sha256=hashlib.sha256(payload).hexdigest())

    cfg = WhisperBuiltInVadConfig(
        enabled=True,
        model_path=prod_file,
        threshold=0.55,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        max_speech_duration_s=15.0,
        speech_pad_ms=30,
        samples_overlap=0.10,
        pin=pin,
    )
    cli_args = cfg.to_cli_args(verify_model=True)
    assert cli_args == [
        "--vad",
        "--vad-model",
        str(prod_file),
        "--vad-threshold",
        "0.55",
        "--vad-min-speech-duration-ms",
        "250",
        "--vad-min-silence-duration-ms",
        "500",
        "--vad-max-speech-duration-s",
        "15",
        "--vad-speech-pad-ms",
        "30",
        "--vad-samples-overlap",
        "0.10",
    ]
    fields = cfg.to_multipart_fields()
    assert fields == {
        "vad": "true",
        "vad_threshold": "0.55",
        "vad_min_speech_duration_ms": "250",
        "vad_min_silence_duration_ms": "500",
        "vad_max_speech_duration_s": "15",
        "vad_speech_pad_ms": "30",
        "vad_samples_overlap": "0.1",
    }

    requests: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.read())
        return httpx.Response(200, json={"text": "ok"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        plain = WhisperHttpTranscriber(client)
        assert plain.transcribe(_minimal_wav_16k(), language="it") == "ok"
        with_vad = WhisperHttpTranscriber(client, vad_config=cfg)
        assert with_vad.transcribe(_minimal_wav_16k(), language="it") == "ok"

    assert b'name="vad"' not in requests[0]
    assert b'name="vad"' in requests[1]
    assert b'name="vad_min_silence_duration_ms"' in requests[1]
    assert b"500" in requests[1]

    cascade_cfg = CascadeBackendConfig(whisper_vad_config=cfg)
    backend = build_cascade_backend(
        cascade_cfg,
        whisper_transport=httpx.MockTransport(handler),
        voice_turn_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"status": "ok"})),
        qwentts_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"status": "ok"})),
    )
    try:
        assert backend.transcriber.vad_config == cfg  # type: ignore[attr-defined]
    finally:
        backend.close()


def test_semantic_eot_hook_and_voice_controller_wiring():
    hook = SemanticEndOfTurnHook(hesitation_grace_ms=350)

    assert hook.evaluate("I think we should, um", language="en").extend is True
    assert hook.evaluate("Allora, cioè", language="it").extend is True
    assert hook.evaluate("Wir prüfen das, ähm", language="de").extend is True
    assert hook.evaluate("Je pense que, euh", language="fr").extend is True
    assert hook.evaluate("Check the status and", language="en").extend is True
    assert hook.evaluate("Check the status.", language="en").extend is False

    class _FakeTranscriber:
        def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
            return "ok"

        def health(self) -> bool:
            return True

    class _FakeRoute:
        def stream_turn(self, transcript, *, session_id, turn_id, response_mode="normal", must_preserve=(), include_display=False):
            yield VoiceEvent("text_delta", "done")
            yield VoiceEvent("end")

        def inject(self, text: str) -> None:
            return None

        def cancel_generation(self) -> None:
            return None

        def cancel_orchestrator(self) -> None:
            return None

        def health(self) -> bool:
            return True

    class _FakeSynth:
        def stream_pcm(self, text: str, *, language: str | None = None):
            yield b"\x00\x01"

        def cancel(self) -> None:
            return None

        def health(self) -> bool:
            return True

    cascade = CascadeBackend(_FakeTranscriber(), _FakeRoute(), _FakeSynth())
    plain_ctrl = VoiceController(cascade, InMemoryAudioQueue())
    assert plain_ctrl.telemetry()["vad"]["configured"] is False
    with pytest.raises(ValueError, match="turn_detector is not configured"):
        plain_ctrl.detect_turn_boundary([b"\x00\x00" * FRAME_SAMPLES])

    detector = TurnDetector(
        ControllerVadConfig(silence_threshold_ms=500, hesitation_grace_ms=350),
        semantic_hook=hook,
    )
    vad_ctrl = VoiceController(cascade, InMemoryAudioQueue(), turn_detector=detector)
    speech_then_silence = [
        _synthesize_speech_pcm(960),
        _synthesize_silence_pcm(1024),
    ]
    event = vad_ctrl.detect_turn_boundary(
        speech_then_silence,
        partial_transcript="Check the status.",
        language="en",
    )
    assert isinstance(event, TurnBoundaryEvent)
    assert event.boundary_detected is True
    assert event.semantic_extended is False
    assert event.eot_latency_ms == pytest.approx(512.0)

    tel = vad_ctrl.telemetry()["vad"]
    assert tel["configured"] is True
    assert tel["vad_mode"] == "energy_zcr+semantic_eot"
    assert tel["detections"] == 1
    assert tel["last_event"]["eot_latency_ms"] == pytest.approx(512.0)


def test_cs4_hesitation_benchmark_comparison_and_exports():
    assert "TurnDetector" in voice_pkg.__all__
    assert "WhisperBuiltInVadConfig" in voice_pkg.__all__
    assert "verify_silero_vad_weights" in voice_pkg.__all__

    results = run_cs4_vad_comparison()
    whisper_default = results["whisper_builtin_vad_default_100ms"]
    whisper_tuned = results["whisper_builtin_vad_tuned_500ms"]
    ctrl_500 = results["controller_vad_silence_500ms"]
    ctrl_700 = results["controller_vad_silence_700ms"]
    ctrl_semantic = results["controller_vad_with_semantic_eot"]

    # Default whisper.cpp VAD (100ms min_silence) false-cuts every pause & hesitation clip.
    assert whisper_default["false_cut_rate_pct"] == pytest.approx(75.0)
    # Tuning min_silence=500ms stops short pauses (256-416ms), still false-cuts 544-736ms hesitations.
    assert whisper_tuned["false_cut_rate_pct"] == pytest.approx(50.0)
    assert ctrl_500["false_cut_rate_pct"] == pytest.approx(50.0)
    # Raising static silence to 700ms reduces false-cuts but inflates clean-turn latency by ~200ms.
    assert float(ctrl_700["false_cut_rate_pct"]) < float(ctrl_500["false_cut_rate_pct"])  # type: ignore[arg-type]
    assert float(ctrl_700["clean_p50_eot_latency_ms"]) > float(ctrl_500["clean_p50_eot_latency_ms"]) + 150.0  # type: ignore[arg-type]
    # Controller VAD + semantic EOT eliminates hesitation false cuts while keeping clean latency tight.
    assert ctrl_semantic["false_cut_rate_pct"] == pytest.approx(0.0)
    assert ctrl_semantic["missed_eot_rate_pct"] == pytest.approx(0.0)
    assert ctrl_semantic["semantic_holds"] == 12
    assert float(ctrl_semantic["clean_p50_eot_latency_ms"]) <= 550.0  # type: ignore[arg-type]
    assert float(ctrl_semantic["p50_eot_latency_ms"]) <= 550.0  # type: ignore[arg-type]


def test_end_of_turn_policy_and_streaming_push_pcm_frame_buffering():
    policy = EndOfTurnPolicy(
        ControllerVadConfig(silence_threshold_ms=500, hesitation_grace_ms=350),
        semantic_hook=SemanticEndOfTurnHook(hesitation_grace_ms=350),
    )
    thresh_clean, ext_clean, _ = policy.effective_silence_threshold(
        partial_transcript="Done.", language="en"
    )
    assert (thresh_clean, ext_clean) == (500, False)

    thresh_hes, ext_hes, reason = policy.effective_silence_threshold(
        partial_transcript="Allora...", language="it"
    )
    assert thresh_hes == 850
    assert ext_hes is True
    assert reason == "trailing_hesitation_filler"

    # Verify uneven chunk splitting produces identical boundary timing.
    detector = TurnDetector(
        ControllerVadConfig(silence_threshold_ms=500, hesitation_grace_ms=0),
    )
    full_pcm = _synthesize_speech_pcm(960) + _synthesize_silence_pcm(960)
    detector.reset()
    emitted: TurnBoundaryEvent | None = None
    step = 333  # odd chunk size intentionally misaligned with 1024-byte frames
    for idx in range(0, len(full_pcm), step):
        emitted = detector.push_pcm(full_pcm[idx : idx + step])
        if emitted is not None:
            break
    if emitted is None:
        emitted = detector.push_pcm(b"", flush=True)
    assert emitted is not None
    assert emitted.boundary_detected is True
    assert emitted.eot_latency_ms == pytest.approx(512.0)
