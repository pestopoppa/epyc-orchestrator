#!/usr/bin/env python3
"""Compare on a frozen Whisper receipt without contacting a server.

Run from the repo root with python -m scripts.benchmark.tinyasr_vs_whisper_offline_compare.
The input JSON contains an "anchors" array. Each row has "id", "wav" (relative
to the receipt), "wav_sha256", "reference", "whisper_transcript", and optional
"language". The pin JSON takes the TinyASRPinConfig fields, with paths relative
to the pin file. Metrics use fractions for WER and MiB for process peak RSS.
For --three-way, use one receipt with both CS-4 and domain anchors (optional
"corpus" labels). Frozen rows may supply "whisper_cpu_latency_ms" and
"whisper_peak_ram_mb". With --baseline-only, only the frozen arm is scored.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import resource
import sys
import time
import unicodedata
import wave
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

from src.voice import (
    TinyASRDecodeResult,
    TinyASRHotwordConfig,
    TinyASRPinConfig,
    TinyASRTranscriber,
    TinyASRUnavailableError,
)


def normalized_words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        char if unicodedata.category(char)[0] in "LMN" else " " for char in normalized
    ).split()


def _word_errors(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        current = [index]
        for offset, actual in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[offset] + 1,
                    current[-1] + 1,
                    previous[offset - 1] + (actual != expected),
                )
            )
        previous = current
    return previous[-1]


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def _read_baseline(path: Path) -> tuple[str, list[dict]]:
    data = path.read_bytes()
    anchors = json.loads(data)["anchors"]
    if not anchors or len({anchor["id"] for anchor in anchors}) != len(anchors):
        raise ValueError("baseline must contain anchors with unique IDs")
    return hashlib.sha256(data).hexdigest(), anchors


def _read_anchor(path: Path, anchor: dict) -> tuple[bytes, str, float]:
    audio = (path.parent / anchor["wav"]).read_bytes()
    digest = hashlib.sha256(audio).hexdigest()
    if digest != anchor["wav_sha256"].lower():
        raise ValueError(f"WAV SHA-256 mismatch for {anchor['id']}")
    with wave.open(io.BytesIO(audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    if not duration:
        raise ValueError(f"empty WAV for {anchor['id']}")
    return audio, digest, duration


def compare_offline(
    baseline_path: Path,
    *,
    config: TinyASRPinConfig | None = None,
    decode: Callable[..., TinyASRDecodeResult] | None = None,
    max_wer_delta: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    if config is None and decode is None:
        raise ValueError("provide a TinyASR pin or an offline decoder")
    if max_wer_delta is not None and (not math.isfinite(max_wer_delta) or max_wer_delta < 0):
        raise ValueError("max_wer_delta must be finite and nonnegative")
    baseline_sha256, anchors = _read_baseline(baseline_path)

    rows: list[dict] = []
    receipt = {
        "schema": "tinyasr_vs_whisper_offline/v1",
        "status": "measured",
        "backend": "injected" if decode is not None else "tinyasr_native_cpu",
        "baseline_sha256": baseline_sha256,
        "tinyasr_pin": asdict(config) if config is not None else None,
        "anchors": rows,
        "gates": {
            "M3_android_streaming": {"status": "pending_android_streaming_replay"},
            "M1_domain_qat": {"status": "pending", "max_wer_delta": max_wer_delta},
        },
    }
    with ExitStack() as stack:
        if decode is None:
            try:
                native = stack.enter_context(TinyASRTranscriber(config))
            except TinyASRUnavailableError as exc:
                absent = not config.lib_path.is_file()
                receipt["status"] = (
                    "baseline_receipt_pending_native_build" if absent else "tinyasr_unavailable"
                )
                receipt["reason"] = str(exc)
                receipt["gates"]["M3_android_streaming"]["status"] = receipt["status"]
                receipt["gates"]["M1_domain_qat"]["status"] = receipt["status"]
                return receipt
            decode = native.transcribe_measured

        for anchor in anchors:
            audio, digest, duration = _read_anchor(baseline_path, anchor)
            reference = normalized_words(anchor["reference"])
            started = clock()
            result = decode(audio, language=anchor.get("language"))
            elapsed = clock() - started
            tiny_errors = _word_errors(reference, normalized_words(result.transcript))
            whisper_errors = _word_errors(reference, normalized_words(anchor["whisper_transcript"]))
            rows.append(
                {
                    "id": anchor["id"],
                    "wav_sha256": digest,
                    "language": anchor.get("language"),
                    "reference": anchor["reference"],
                    "reference_words": len(reference),
                    "audio_duration_s": duration,
                    "elapsed_s": elapsed,
                    "rtf": elapsed / duration,
                    "peak_ram_mb": _peak_ram_mb(),
                    "first_token_latency_ms": result.first_token_latency_ms,
                    "tinyasr_transcript": result.transcript,
                    "tinyasr_word_errors": tiny_errors,
                    "tinyasr_wer": _ratio(tiny_errors, len(reference)),
                    "whisper_transcript": anchor["whisper_transcript"],
                    "whisper_word_errors": whisper_errors,
                    "whisper_wer": _ratio(whisper_errors, len(reference)),
                }
            )

    total_words = sum(row["reference_words"] for row in rows)
    tiny_wer = _ratio(sum(row["tinyasr_word_errors"] for row in rows), total_words)
    whisper_wer = _ratio(sum(row["whisper_word_errors"] for row in rows), total_words)
    delta = tiny_wer - whisper_wer if total_words else None
    receipt["summary"] = {
        "tinyasr_wer": tiny_wer,
        "whisper_wer": whisper_wer,
        "wer_delta": delta,
        "rtf": sum(row["elapsed_s"] for row in rows) / sum(row["audio_duration_s"] for row in rows),
        "peak_ram_mb": max(row["peak_ram_mb"] for row in rows),
    }
    qat_gate = receipt["gates"]["M1_domain_qat"]
    if delta is None:
        qat_gate["status"] = "insufficient_reference_words"
    elif max_wer_delta is None:
        qat_gate["status"] = "pending_wer_threshold"
    else:
        qat_gate["status"] = "qat_triggered" if delta > max_wer_delta else "qat_not_triggered"
    return receipt


def _domain_terms(words: list[str], vocabulary: set[tuple[str, ...]]) -> list[str]:
    """Keep ordered phrase occurrences, taking the longest match at each offset."""
    max_length = max(map(len, vocabulary), default=0)
    terms = []
    offset = 0
    while offset < len(words):
        for size in range(min(max_length, len(words) - offset), 0, -1):
            candidate = tuple(words[offset : offset + size])
            if candidate in vocabulary:
                terms.append(" ".join(candidate))
                offset += size
                break
        else:
            offset += 1
    return terms


def _scores(reference: list[str], hypothesis: list[str], vocabulary: set[tuple[str, ...]]) -> dict:
    expected = _domain_terms(reference, vocabulary)
    actual = _domain_terms(hypothesis, vocabulary)
    errors = _word_errors(reference, hypothesis)
    term_errors = _word_errors(expected, actual)
    return {
        "reference_words": len(reference),
        "word_errors": errors,
        "wer": _ratio(errors, len(reference)),
        "reference_technical_terms": len(expected),
        "technical_term_errors": term_errors,
        "technical_term_wer": _ratio(term_errors, len(expected)),
    }


def _summarize_arm(rows: list[dict]) -> dict:
    def values(key: str) -> list[float]:
        return [row[key] for row in rows if row[key] is not None]

    cpu_times = values("cpu_latency_ms")
    return {
        "wer": _ratio(
            sum(row["word_errors"] for row in rows), sum(row["reference_words"] for row in rows)
        ),
        "technical_term_wer": _ratio(
            sum(row["technical_term_errors"] for row in rows),
            sum(row["reference_technical_terms"] for row in rows),
        ),
        "mean_cpu_latency_ms": _ratio(sum(cpu_times), len(cpu_times)),
        "peak_ram_mb": max(values("peak_ram_mb"), default=None),
    }


def compare_three_way(
    baseline_path: Path,
    *,
    config: TinyASRPinConfig | None = None,
    hotwords: TinyASRHotwordConfig | None = None,
    mock_decoders: tuple[Callable[..., TinyASRDecodeResult], Callable[..., TinyASRDecodeResult]]
    | None = None,
) -> dict:
    """Score plain, hotword, and frozen Whisper arms using the same domain vocabulary."""
    if config is not None and mock_decoders is not None:
        raise ValueError("choose a native pin or mock decoders")
    hotwords = (
        hotwords or (config.hotwords if config else None) or TinyASRHotwordConfig.domain_defaults()
    )
    if not hotwords.phrases:
        raise ValueError("three-way comparison requires a nonempty phrase list")
    vocabulary = {tuple(normalized_words(phrase)) for phrase in hotwords.phrases}
    baseline_sha256, anchors = _read_baseline(baseline_path)
    names = ("tinyasr_plain", "tinyasr_hotwords", "whisper_frozen")
    rows = []
    for anchor in anchors:
        _, digest, duration = _read_anchor(baseline_path, anchor)
        transcript = anchor["whisper_transcript"]
        rows.append(
            {
                "id": anchor["id"],
                "corpus": anchor.get("corpus"),
                "wav_sha256": digest,
                "audio_duration_s": duration,
                "reference": anchor["reference"],
                "arms": dict.fromkeys(names)
                | {
                    "whisper_frozen": {
                        "transcript": transcript,
                        "cpu_latency_ms": anchor.get("whisper_cpu_latency_ms"),
                        "peak_ram_mb": anchor.get("whisper_peak_ram_mb"),
                        **_scores(
                            normalized_words(anchor["reference"]),
                            normalized_words(transcript),
                            vocabulary,
                        ),
                    }
                },
            }
        )

    status = "baseline_only"
    reason = None
    if config is not None or mock_decoders is not None:
        status = "mock" if mock_decoders is not None else "measured"
        for index, name in enumerate(names[:2]):
            with ExitStack() as stack:
                if mock_decoders is not None:
                    decode = mock_decoders[index]
                else:
                    try:
                        pin = replace(
                            config, beam_size=hotwords.beam, hotwords=hotwords if index else None
                        )
                        decode = stack.enter_context(TinyASRTranscriber(pin)).transcribe_measured
                    except TinyASRUnavailableError as exc:
                        status, reason = "tinyasr_unavailable", str(exc)
                        break
                for anchor, row in zip(anchors, rows, strict=True):
                    audio, _, _ = _read_anchor(baseline_path, anchor)
                    wall_started = time.perf_counter()
                    cpu_started = time.process_time()
                    result = decode(audio, language=anchor.get("language"))
                    cpu_ms = (time.process_time() - cpu_started) * 1000
                    elapsed_ms = (time.perf_counter() - wall_started) * 1000
                    row["arms"][name] = {
                        "transcript": result.transcript,
                        "cpu_latency_ms": cpu_ms,
                        "elapsed_ms": elapsed_ms,
                        "peak_ram_mb": _peak_ram_mb(),
                        "first_token_latency_ms": result.first_token_latency_ms,
                        "hotwords_applied": result.hotwords_applied,
                        "fallback_reason": result.fallback_reason,
                        **_scores(
                            normalized_words(anchor["reference"]),
                            normalized_words(result.transcript),
                            vocabulary,
                        ),
                    }
        if status == "measured" and any(
            not row["arms"]["tinyasr_hotwords"]["hotwords_applied"] for row in rows
        ):
            status = "hotword_fallback"

    return {
        "schema": "tinyasr_vs_whisper_offline/v2",
        "status": status,
        "reason": reason,
        "baseline_sha256": baseline_sha256,
        "tinyasr_pin": asdict(config) if config is not None else None,
        "hotword_config": asdict(hotwords),
        "tinyasr_peak_ram_scope": "process_lifetime_high_water_mark",
        "anchors": rows,
        "summary": {
            name: _summarize_arm(
                [row["arms"][name] for row in rows if row["arms"][name] is not None]
            )
            for name in names
        },
    }


def compare_streaming_eof_ruit(*, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Offline synthetic streaming/EouCache/RU-IT receipt. Opens no sockets."""
    from src.voice import (
        TinyASREouCache,
        TinyASRStreamAdmission,
        TinyASRBackpressureError,
        TinyASRStreamingClient,
        ruit_int4_qat_arm,
        ws_decode_frame,
    )

    audio = bytes(range(256)) * 64
    prefix_cost = 0.002

    def encode(data: bytes) -> object:
        time.sleep(prefix_cost)
        return hashlib.sha256(data).hexdigest()

    def decode(frames: object) -> str:
        return f"transcript:{frames}"

    cold = TinyASREouCache(encode, decode).finalize(audio, clock=clock)
    warm_cache = TinyASREouCache(encode, decode)
    warm_cache.probe(audio, accepted=False)
    warm = warm_cache.finalize(audio, clock=clock)
    frames: list[bytes] = []
    client = TinyASRStreamingClient(frames.append, use_websocket=True)
    client.start(("TinyASR",), language="ru-it")
    client.audio(audio[:32])
    client.end()
    decoded = [ws_decode_frame(f)[2] for f in frames]
    gate, outcomes = TinyASRStreamAdmission(), []
    for i in range(4):
        try:
            outcomes.append(gate.admit(f"s{i}"))
        except TinyASRBackpressureError as exc:
            outcomes.append(exc.status)
    arm = ruit_int4_qat_arm()
    return {
        "schema": "speech_tinyasr_streaming_eof_ruit_receipt.v1",
        "offline": True,
        "live_calls": 0,
        "eou_cache": {
            "cold": cold,
            "warm": warm,
            "transcript_parity": cold["transcript"] == warm["transcript"],
            "latency_delta_ms": cold["latency_ms"] - warm["latency_ms"],
        },
        "streaming": {"frames": len(frames), "ndjson_bytes": sum(map(len, decoded)), "admission": outcomes},
        "ruit_arm": asdict(arm),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streaming-eof-ruit", action="store_true")
    parser.add_argument("--baseline-receipt", type=Path)
    parser.add_argument("--pin-config", type=Path)
    parser.add_argument("--three-way", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-wer-delta", type=float)
    args = parser.parse_args()
    if args.streaming_eof_ruit:
        import socket

        def _blocked(*_a, **_k):
            raise RuntimeError("sockets blocked in offline mode")

        socket.socket.connect = _blocked
        text = json.dumps(compare_streaming_eof_ruit(), indent=2, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(text)
        else:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(text)
        return
    if args.baseline_receipt is None:
        parser.error("--baseline-receipt is required")
    if args.baseline_only:
        if not args.three_way or args.pin_config is not None:
            parser.error("--baseline-only requires --three-way without --pin-config")
        config = None
    else:
        if args.pin_config is None:
            parser.error("--pin-config is required unless using --baseline-only")
        raw = json.loads(args.pin_config.read_text(encoding="utf-8"))
        for name in ("lib_path", "model_path", "vad_path"):
            raw[name] = args.pin_config.parent / raw[name]
        if raw.get("hotwords") is not None:
            raw["hotwords"] = TinyASRHotwordConfig(**raw["hotwords"])
        config = TinyASRPinConfig(**raw)
    if args.three_way:
        if args.max_wer_delta is not None:
            parser.error("--max-wer-delta applies to the two-way comparison")
        receipt = compare_three_way(args.baseline_receipt, config=config)
    else:
        receipt = compare_offline(
            args.baseline_receipt, config=config, max_wer_delta=args.max_wer_delta
        )
    output = json.dumps(receipt, indent=2, default=str, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(output)
    else:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(output)


if __name__ == "__main__":
    main()
