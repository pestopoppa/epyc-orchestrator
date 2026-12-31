"""Offline WAV transcriber for the Apache-2.0 TinyASR C API (ABI 10)."""

from __future__ import annotations

import ctypes as C
import hashlib
import io
import json
import re
import struct
import time
import unicodedata
import wave
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

# https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/include/tinyasr.h
_ABI_VERSION = 10
_SAMPLE_RATE = 16000
_CHUNK_FRAMES = 3200


class TinyASRUnavailableError(RuntimeError):
    """The pinned runtime or weights cannot be used."""


@dataclass(frozen=True)
class TinyASRHotwordConfig:
    """Explicit phrases for the optional Apache-2.0 tinyasr-server engine-v2 API."""

    phrases: tuple[str, ...]
    boost: float = 1.3
    beam: int = 4
    max_phrases: int = 2000

    def __post_init__(self) -> None:
        if type(self.max_phrases) is not int or not 1 <= self.max_phrases <= 2000:
            raise ValueError("max_phrases must be between 1 and 2,000")
        if isinstance(self.phrases, (str, bytes)) or len(self.phrases) > self.max_phrases:
            raise ValueError("phrases must be a list within max_phrases (at most 2,000)")
        if not 0 < self.boost <= 3.4028234663852886e38 or not C.c_float(self.boost).value:
            raise ValueError("boost must be finite and positive as a float32")
        if type(self.beam) is not int or not 1 <= self.beam <= 2**32 - 1:
            raise ValueError("beam must be a positive uint32")
        phrases = {}
        for raw in self.phrases:
            if not isinstance(raw, str) or "\0" in raw:
                raise ValueError("each hotword phrase must be a string without NUL")
            phrase = " ".join(unicodedata.normalize("NFKC", raw).split())
            if phrase:
                phrases.setdefault(phrase.casefold(), phrase)
        object.__setattr__(self, "phrases", tuple(phrases.values()))

    @classmethod
    def domain_defaults(cls) -> TinyASRHotwordConfig:
        return cls(
            (
                "Qwen4",
                "MI210",
                "DFlash2",
                "GateSight",
                "MOBIUS",
                "llama-server",
                "AutoPilot",
                "epyc-orchestrator",
                "epyc-inference-research",
                "llama.cpp",
                "TinyASR",
                "ROCm",
                "NextPlaid",
                "Qwen Coder",
            )
        )


@dataclass(frozen=True)
class TinyASRPinConfig:
    """Build provenance supplied by the operator. Artifact hashes cover uncompressed weights."""

    runtime_commit: str
    model_sha256: str
    feature_flags: tuple[str, ...]
    language_pack: str
    beam_size: int
    lib_path: Path
    model_path: Path
    vad_path: Path
    vad_sha256: str
    hotwords: TinyASRHotwordConfig | None = None

    def __post_init__(self) -> None:
        for name, length in (("runtime_commit", 40), ("model_sha256", 64), ("vad_sha256", 64)):
            if not re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", getattr(self, name)):
                raise ValueError(f"{name} must be a full hexadecimal pin")
        flags = tuple(self.feature_flags)
        if "c-api" not in flags:
            raise ValueError("feature_flags must include c-api")
        object.__setattr__(self, "feature_flags", flags)
        if not re.fullmatch(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", self.language_pack):
            raise ValueError("language_pack must be a single TinyASR language code")
        if type(self.beam_size) is not int or not 1 <= self.beam_size <= 2**32 - 1:
            raise ValueError("beam_size must be a positive uint32")
        for name in ("lib_path", "model_path", "vad_path"):
            object.__setattr__(self, name, Path(getattr(self, name)))

    @staticmethod
    def _verified_bytes(path: Path, expected: str) -> bytes:
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            data = path.read_bytes()
        except OSError as exc:
            raise TinyASRUnavailableError(f"TinyASR weights unavailable at {path}") from exc
        if not data or hashlib.sha256(data).hexdigest() != expected.lower():
            raise TinyASRUnavailableError(f"TinyASR weights SHA-256 mismatch at {path}")
        return data

    def verify_weights(self) -> tuple[bytes, bytes]:
        return (
            self._verified_bytes(self.model_path, self.model_sha256),
            self._verified_bytes(self.vad_path, self.vad_sha256),
        )


def _bind_api(api: C.CDLL) -> None:
    pointer, string, size, uint = C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32
    signatures = {
        "version": (uint, []),
        "load": (pointer, [string, size, string, size, pointer, size]),
        "free": (None, [pointer]),
        "file_new": (pointer, [pointer, string, uint, pointer, size]),
        "file_push": (None, [pointer, C.POINTER(C.c_float), size]),
        "file_next": (string, [pointer]),
        "file_finish": (None, [pointer]),
        "file_free": (None, [pointer]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(api, f"tinyasr_{name}")
        function.restype = result
        function.argtypes = args


@dataclass(frozen=True)
class TinyASRDecodeResult:
    transcript: str
    first_token_latency_ms: float | None
    hotwords_applied: bool = False
    fallback_reason: str | None = None


class TinyASRTranscriber:
    """Transcriber for mono 16 kHz PCM16 WAV. Use as a context manager or close explicitly."""

    def __init__(
        self,
        config: TinyASRPinConfig,
        *,
        loader: Callable[[str], C.CDLL] = C.CDLL,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config
        self._clock = clock
        self._lock = Lock()
        if not config.lib_path.is_file():
            raise TinyASRUnavailableError(f"TinyASR shared library missing at {config.lib_path}")
        model, vad = config.verify_weights()
        try:
            self._api = loader(str(config.lib_path.resolve()))
            _bind_api(self._api)
        except (OSError, AttributeError) as exc:
            raise TinyASRUnavailableError(f"TinyASR C API unavailable: {exc}") from exc
        if self._api.tinyasr_version() != _ABI_VERSION:
            raise TinyASRUnavailableError(f"TinyASR requires C API ABI {_ABI_VERSION}")
        self._phrase_payload = b""
        self._set_phrases = None
        if config.hotwords and config.hotwords.phrases:
            self._phrase_payload = "\n".join(config.hotwords.phrases).encode("utf-8")
            # https://github.com/alesha-pro/tinyasr-server/blob/main/patches/tinyasr-engine-v2.patch
            self._set_phrases = getattr(self._api, "tinyasr_file_set_phrases", None)
            if self._set_phrases is not None:
                self._set_phrases.restype = None
                self._set_phrases.argtypes = [C.c_void_p, C.c_char_p, C.c_float]
        error = C.create_string_buffer(512)
        self._model = self._api.tinyasr_load(model, len(model), vad, len(vad), error, len(error))
        if not self._model:
            raise TinyASRUnavailableError(error.value.decode("utf-8", errors="replace"))

    def __enter__(self) -> TinyASRTranscriber:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._model:
                self._api.tinyasr_free(self._model)
                self._model = None

    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        return self.transcribe_measured(audio, language=language).transcript

    def transcribe_measured(
        self, audio: bytes, *, language: str | None = None
    ) -> TinyASRDecodeResult:
        """Measure first emitted decoded word from the start of offline decoding."""
        language = self.config.language_pack if language is None else language
        if language.casefold() != self.config.language_pack.casefold():
            raise ValueError("language must match the pinned TinyASR language pack")
        started = self._clock()
        with self._lock, wave.open(io.BytesIO(audio), "rb") as wav:
            if not self._model:
                raise TinyASRUnavailableError("TinyASR transcriber is closed")
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (_SAMPLE_RATE, 1, 2):
                raise ValueError("TinyASR requires mono 16 kHz PCM16 WAV")
            error = C.create_string_buffer(512)
            hotwords = self.config.hotwords
            beam = hotwords.beam if self._set_phrases is not None else self.config.beam_size
            handle = self._api.tinyasr_file_new(
                self._model, language.encode("ascii"), beam, error, len(error)
            )
            if not handle:
                raise RuntimeError(error.value.decode("utf-8", errors="replace"))
            try:
                applied = self._set_phrases is not None
                if applied:
                    self._set_phrases(handle, self._phrase_payload, hotwords.boost)
                return replace(
                    self._decode(handle, wav, started),
                    hotwords_applied=applied,
                    fallback_reason=(
                        "engine_v2_phrase_symbol_unavailable"
                        if self._phrase_payload and not applied
                        else None
                    ),
                )
            finally:
                self._api.tinyasr_file_free(handle)

    def _decode(self, handle: int, wav: wave.Wave_read, started: float) -> TinyASRDecodeResult:
        words: list[str] = []
        first_token_latency_ms = None

        def drain() -> None:
            nonlocal first_token_latency_ms
            while payload := self._api.tinyasr_file_next(handle):
                emitted = self._clock()
                for word in json.loads(payload):
                    token = word["text"]
                    if token.strip() and first_token_latency_ms is None:
                        first_token_latency_ms = (emitted - started) * 1000
                    if words and not word.get("join", False):
                        words.append(" ")
                    words.append(token)

        remaining = wav.getnframes()
        while remaining:
            frames = min(remaining, _CHUNK_FRAMES)
            chunk = wav.readframes(frames)
            if len(chunk) != 2 * frames:
                raise ValueError("truncated TinyASR WAV")
            samples = (C.c_float * frames)(
                *(value / 32768 for (value,) in struct.iter_unpack("<h", chunk))
            )
            self._api.tinyasr_file_push(handle, samples, frames)
            drain()
            remaining -= frames
        self._api.tinyasr_file_finish(handle)
        drain()
        return TinyASRDecodeResult("".join(words).strip(), first_token_latency_ms)
