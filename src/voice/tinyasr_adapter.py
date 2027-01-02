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
from collections import OrderedDict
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
class WordTiming:
    text: str
    start_s: float
    end_s: float


def parse_word_timing(word: dict) -> WordTiming | None:
    """Parse one engine word dict; accepts start/end (s) or start_ms/end_ms. None if untimed."""
    try:
        if "start" in word and "end" in word:
            start, end = float(word["start"]), float(word["end"])
        elif "start_ms" in word and "end_ms" in word:
            start, end = float(word["start_ms"]) / 1000, float(word["end_ms"]) / 1000
        else:
            return None
    except (TypeError, ValueError):
        return None
    if not (0 <= start <= end) or end == float("inf"):
        return None
    return WordTiming(str(word.get("text", "")), start, end)


def parse_word_timestamps(payload: str | bytes | list) -> tuple[WordTiming, ...]:
    items = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
    return tuple(t for w in items if (t := parse_word_timing(w)) is not None)


@dataclass(frozen=True)
class SegmentTiming:
    text: str
    start_s: float
    end_s: float
    words: tuple[WordTiming, ...]


def segment_words(words: tuple[WordTiming, ...], *, gap_s: float = 0.6) -> tuple[SegmentTiming, ...]:
    """Segment-level timestamps: a silence gap >= gap_s between words starts a new segment."""
    groups: list[list[WordTiming]] = []
    for w in words:
        if groups and w.start_s - groups[-1][-1].end_s < gap_s:
            groups[-1].append(w)
        else:
            groups.append([w])
    return tuple(
        SegmentTiming(" ".join(w.text.strip() for w in g if w.text.strip()), g[0].start_s, g[-1].end_s, tuple(g))
        for g in groups
    )


def paragraph_segments(
    segments: tuple[SegmentTiming, ...], *, gap_s: float = 1.5
) -> tuple[str, ...]:
    """Paragraphing: a longer pause (>= gap_s) between segments starts a new paragraph."""
    paras: list[list[str]] = []
    prev: SegmentTiming | None = None
    for seg in segments:
        if prev is None or seg.start_s - prev.end_s >= gap_s:
            paras.append([])
        paras[-1].append(seg.text)
        prev = seg
    return tuple(" ".join(p) for p in paras)


@dataclass(frozen=True)
class LanguageIdResult:
    language: str
    confidence: float
    fallback: bool
    fallback_reason: str | None = None


def resolve_language_id(
    detected: str | None,
    confidence: float | None,
    *,
    fallback_language: str,
    min_confidence: float = 0.5,
) -> LanguageIdResult:
    """LID with explicit confidence; missing/low-confidence falls back and sets the flag."""
    if not detected or confidence is None or confidence != confidence:
        return LanguageIdResult(fallback_language, 0.0, True, "lid_unavailable")
    confidence = max(0.0, min(1.0, float(confidence)))
    if confidence < min_confidence:
        return LanguageIdResult(fallback_language, confidence, True, "low_confidence")
    return LanguageIdResult(detected, confidence, False)


class OnsetLeadInBuffer:
    """Pre-speech ring: keeps the last lead_in_ms of PCM16 so speech onset is not clipped."""

    def __init__(self, lead_in_ms: int = 300, sample_rate: int = _SAMPLE_RATE) -> None:
        if lead_in_ms < 0:
            raise ValueError("lead_in_ms must be >= 0")
        self._cap = sample_rate * lead_in_ms // 1000 * 2
        self._ring = bytearray()
        self._speech = bytearray()
        self.onset_seen = False

    def push(self, pcm16: bytes, *, is_speech: bool) -> None:
        if self.onset_seen or is_speech:
            self.onset_seen = True
            self._speech += pcm16
            return
        self._ring += pcm16
        if len(self._ring) > self._cap:
            del self._ring[: len(self._ring) - self._cap]
            if len(self._ring) % 2:
                del self._ring[0]

    @property
    def lead_in(self) -> bytes:
        return bytes(self._ring) if self.onset_seen else b""

    def take(self) -> bytes:
        """Lead-in + speech audio for the decoder; resets the buffer."""
        out = self.lead_in + bytes(self._speech)
        self._ring.clear()
        self._speech.clear()
        self.onset_seen = False
        return out


class HotwordGraphCache:
    """LRU cache of compiled hotword graphs (default 8 entries) with counters."""

    def __init__(self, max_entries: int = 8) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive int")
        self.max_entries = max_entries
        self._data: OrderedDict[tuple, object] = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    @staticmethod
    def key_for(config: TinyASRHotwordConfig) -> tuple:
        return (tuple(sorted(p.casefold() for p in config.phrases)), config.boost, config.beam)

    def get_or_build(self, config: TinyASRHotwordConfig, build: Callable[[TinyASRHotwordConfig], object]) -> object:
        key = self.key_for(config)
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        self.misses += 1
        graph = build(config)
        self._data[key] = graph
        if len(self._data) > self.max_entries:
            self._data.popitem(last=False)
            self.evictions += 1
        return graph

    def __len__(self) -> int:
        return len(self._data)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "size": len(self._data), "max_entries": self.max_entries}


@dataclass(frozen=True)
class TinyASRDecodeResult:
    transcript: str
    first_token_latency_ms: float | None
    hotwords_applied: bool = False
    fallback_reason: str | None = None
    words: tuple[WordTiming, ...] = ()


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
        timings: list[WordTiming] = []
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
                    if (t := parse_word_timing(word)) is not None:
                        timings.append(t)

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
        return TinyASRDecodeResult(
            "".join(words).strip(), first_token_latency_ms, words=tuple(timings)
        )


# ---------------------------------------------------------------------------
# Streaming (RFC 6455 + NDJSON), admission gate, EOU encoder cache, RU-IT arm.
# Pure offline: no sockets are opened here; transports are injected.
# ---------------------------------------------------------------------------

STREAM_PATH = "/v1/audio/stream"
MAX_STREAM_HOTWORDS = 10_000
_WS_OPCODES = {0x0: "continuation", 0x1: "text", 0x2: "binary", 0x8: "close", 0x9: "ping", 0xA: "pong"}


@dataclass(frozen=True)
class TinyASRStreamingConfig:
    """Streaming hotword budget. Default 2,000 keeps parity with TinyASRHotwordConfig."""

    max_hotwords: int = 2000
    max_active: int = 1
    max_queued: int = 2

    def __post_init__(self) -> None:
        if type(self.max_hotwords) is not int or not 0 <= self.max_hotwords <= MAX_STREAM_HOTWORDS:
            raise ValueError("max_hotwords must be between 0 and 10,000")
        for name in ("max_active", "max_queued"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name == "max_active" else 0):
                raise ValueError(f"{name} out of range")

    def validate_phrases(self, phrases: tuple[str, ...] | list[str]) -> tuple[str, ...]:
        """Fail closed: never truncate; over-budget lists are rejected."""
        if isinstance(phrases, (str, bytes)) or len(phrases) > self.max_hotwords:
            raise ValueError(f"hotwords exceed max_hotwords={self.max_hotwords}")
        for phrase in phrases:
            if not isinstance(phrase, str) or "\0" in phrase:
                raise ValueError("each hotword phrase must be a string without NUL")
        return tuple(phrases)


def ws_encode_frame(
    payload: bytes, *, opcode: int = 0x2, fin: bool = True, mask_key: bytes | None = None
) -> bytes:
    """Encode one RFC 6455 frame; clients must pass a 4-byte mask_key."""
    if opcode not in _WS_OPCODES:
        raise ValueError("unsupported opcode")
    if opcode >= 0x8 and (len(payload) > 125 or not fin):
        raise ValueError("control frames must be final and <=125 bytes")
    if mask_key is not None and len(mask_key) != 4:
        raise ValueError("mask_key must be 4 bytes")
    head = bytes([(0x80 if fin else 0) | opcode])
    mask_bit = 0x80 if mask_key else 0
    n = len(payload)
    if n < 126:
        head += bytes([mask_bit | n])
    elif n < 1 << 16:
        head += bytes([mask_bit | 126]) + struct.pack(">H", n)
    else:
        head += bytes([mask_bit | 127]) + struct.pack(">Q", n)
    if mask_key:
        return head + mask_key + bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return head + payload


def ws_decode_frame(buf: bytes, *, max_payload: int = 1 << 24) -> tuple[bool, int, bytes, int]:
    """Decode one frame -> (fin, opcode, payload, consumed). ValueError if malformed/short."""
    if len(buf) < 2:
        raise ValueError("incomplete frame")
    b0, b1 = buf[0], buf[1]
    if b0 & 0x70:
        raise ValueError("reserved bits set")
    opcode = b0 & 0x0F
    if opcode not in _WS_OPCODES:
        raise ValueError("unsupported opcode")
    fin, masked, n, pos = bool(b0 & 0x80), bool(b1 & 0x80), b1 & 0x7F, 2
    if opcode >= 0x8 and (not fin or n > 125):
        raise ValueError("invalid control frame")
    if n == 126:
        if len(buf) < 4:
            raise ValueError("incomplete frame")
        n, pos = struct.unpack(">H", buf[2:4])[0], 4
    elif n == 127:
        if len(buf) < 10:
            raise ValueError("incomplete frame")
        n, pos = struct.unpack(">Q", buf[2:10])[0], 10
    if n > max_payload:
        raise ValueError("payload too large")
    key = b""
    if masked:
        key, pos = buf[pos : pos + 4], pos + 4
        if len(key) != 4:
            raise ValueError("incomplete frame")
    if len(buf) < pos + n:
        raise ValueError("incomplete frame")
    data = buf[pos : pos + n]
    if masked:
        data = bytes(b ^ key[i % 4] for i, b in enumerate(data))
    return fin, opcode, data, pos + n


def ndjson_encode(messages: list[dict]) -> bytes:
    return b"".join(
        json.dumps(m, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
        for m in messages
    )


def ndjson_decode(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


class TinyASRBackpressureError(RuntimeError):
    """Admission refused; maps to HTTP 503."""

    status = 503


class TinyASRStreamAdmission:
    """1 active + N queued streams; further requests get 503 (no silent drop)."""

    def __init__(self, config: TinyASRStreamingConfig | None = None) -> None:
        self.config = config or TinyASRStreamingConfig()
        self._lock = Lock()
        self._active: list[str] = []
        self._queued: list[str] = []

    def admit(self, stream_id: str) -> str:
        with self._lock:
            if len(self._active) < self.config.max_active:
                self._active.append(stream_id)
                return "active"
            if len(self._queued) < self.config.max_queued:
                self._queued.append(stream_id)
                return "queued"
        raise TinyASRBackpressureError("503 Service Unavailable: stream capacity exhausted")

    def release(self, stream_id: str) -> str | None:
        """Release a stream; promotes the oldest queued one and returns its id."""
        with self._lock:
            if stream_id in self._queued:
                self._queued.remove(stream_id)
                return None
            if stream_id in self._active:
                self._active.remove(stream_id)
                if self._queued:
                    promoted = self._queued.pop(0)
                    self._active.append(promoted)
                    return promoted
        return None

    @property
    def state(self) -> dict:
        with self._lock:
            return {"active": list(self._active), "queued": list(self._queued)}


class TinyASRStreamingClient:
    """Builds NDJSON/WebSocket traffic for /v1/audio/stream over an injected transport."""

    def __init__(
        self,
        send: Callable[[bytes], None],
        *,
        config: TinyASRStreamingConfig | None = None,
        use_websocket: bool = False,
        mask_source: Callable[[], bytes] = lambda: b"\x00\x00\x00\x00",
    ) -> None:
        self.config = config or TinyASRStreamingConfig()
        self._send, self._ws, self._mask = send, use_websocket, mask_source

    def _emit(self, messages: list[dict]) -> None:
        body = ndjson_encode(messages)
        self._send(ws_encode_frame(body, opcode=0x1, mask_key=self._mask()) if self._ws else body)

    def start(self, hotwords: TinyASRHotwordConfig | tuple[str, ...] = (), *, language: str) -> None:
        phrases = hotwords.phrases if isinstance(hotwords, TinyASRHotwordConfig) else hotwords
        phrases = self.config.validate_phrases(phrases)
        self._emit([{"type": "start", "path": STREAM_PATH, "language": language, "hotwords": list(phrases)}])

    def audio(self, pcm16: bytes) -> None:
        self._emit([{"type": "audio", "pcm16le_hex": pcm16.hex()}])

    def end(self) -> None:
        self._emit([{"type": "eof"}])


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TinyASREouCache:
    """Reuses encoder output of rejected mid-stream EOU probes when EOF arrives.

    A probe at audio prefix P is 'rejected' if the EOU detector did not end the turn.
    If the final audio equals P (same digest), finalization skips the encode.
    """

    def __init__(self, encode: Callable[[bytes], object], decode: Callable[[object], str]) -> None:
        self._encode, self._decode = encode, decode
        self._rejected: dict[str, object] = {}
        self.encode_calls = 0

    def _do_encode(self, audio: bytes) -> object:
        self.encode_calls += 1
        return self._encode(audio)

    def probe(self, audio_prefix: bytes, *, accepted: bool) -> object:
        key = _digest(audio_prefix)
        frames = self._rejected.get(key)
        if frames is None:
            frames = self._do_encode(audio_prefix)
        if not accepted:
            self._rejected[key] = frames
        return frames

    def finalize(self, audio: bytes, *, clock: Callable[[], float] = time.perf_counter) -> dict:
        started = clock()
        key = _digest(audio)
        hit = key in self._rejected
        frames = self._rejected[key] if hit else self._do_encode(audio)
        text = self._decode(frames)
        return {
            "transcript": text,
            "cache_hit": hit,
            "redundant_encode_skipped": hit,
            "audio_digest": key,
            "latency_ms": (clock() - started) * 1000,
        }


@dataclass(frozen=True)
class TinyASRComparatorArm:
    arm_id: str
    language_pack: str
    quantization: str
    qat: bool
    model_sha256: str | None
    pinned: bool
    framing: str = "interax-voice-turn"
    live_endpoints: tuple[str, ...] = ()


def ruit_int4_qat_arm(model_sha256: str | None = None) -> TinyASRComparatorArm:
    """Pinned second comparator arm: multilingual RU-IT, INT4 QAT. Offline only."""
    if model_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", model_sha256):
        raise ValueError("model_sha256 must be a full hexadecimal pin")
    return TinyASRComparatorArm(
        "tinyasr-ru-it-int4-qat", "ru-it", "int4", True, model_sha256, model_sha256 is not None
    )


def ruit_pin_config(base: TinyASRPinConfig, model_path: Path, model_sha256: str) -> TinyASRPinConfig:
    """Derive a RU-IT pin from an existing pin (same runtime/VAD, new weights)."""
    ruit_int4_qat_arm(model_sha256)
    return replace(base, language_pack="ru-it", model_path=Path(model_path), model_sha256=model_sha256)
