#!/usr/bin/env python3
"""Compare on a frozen Whisper receipt without contacting a server.

Run from the repo root with python -m scripts.benchmark.tinyasr_vs_whisper_offline_compare.
The input JSON contains an "anchors" array. Each row has "id", "wav" (relative
to the receipt), "wav_sha256", "reference", "whisper_transcript", and optional
"language". The pin JSON takes the TinyASRPinConfig fields, with paths relative
to the pin file. Metrics use fractions for WER and MiB for process peak RSS.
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
from dataclasses import asdict
from pathlib import Path

from src.voice import (
    TinyASRDecodeResult,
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
    baseline_bytes = baseline_path.read_bytes()
    anchors = json.loads(baseline_bytes)["anchors"]
    if not anchors or len({anchor["id"] for anchor in anchors}) != len(anchors):
        raise ValueError("baseline must contain anchors with unique IDs")

    rows: list[dict] = []
    receipt = {
        "schema": "tinyasr_vs_whisper_offline/v1",
        "status": "measured",
        "backend": "injected" if decode is not None else "tinyasr_native_cpu",
        "baseline_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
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
            audio = (baseline_path.parent / anchor["wav"]).read_bytes()
            digest = hashlib.sha256(audio).hexdigest()
            if digest != anchor["wav_sha256"].lower():
                raise ValueError(f"WAV SHA-256 mismatch for {anchor['id']}")
            with wave.open(io.BytesIO(audio), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
            if not duration:
                raise ValueError(f"empty WAV for {anchor['id']}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-receipt", type=Path, required=True)
    parser.add_argument("--pin-config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-wer-delta", type=float)
    args = parser.parse_args()
    raw = json.loads(args.pin_config.read_text(encoding="utf-8"))
    for name in ("lib_path", "model_path", "vad_path"):
        raw[name] = args.pin_config.parent / raw[name]
    receipt = compare_offline(
        args.baseline_receipt,
        config=TinyASRPinConfig(**raw),
        max_wer_delta=args.max_wer_delta,
    )
    output = json.dumps(receipt, indent=2, default=str, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(output)
    else:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(output)


if __name__ == "__main__":
    main()
