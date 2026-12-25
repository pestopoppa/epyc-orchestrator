"""Bounded HTTP adapters for the frozen Whisper.cpp and Qwen TTS APIs.

The defaults name the current local service endpoints.  Clients are injected so
the complete request/response contract can be exercised with ``httpx.MockTransport``
without starting either service or making a network request.
"""

from __future__ import annotations

import json
import argparse
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
import importlib
import io
import math
import os
import stat
import struct
import threading
import wave
from pathlib import Path
from typing import Any, Iterable, Iterator, TextIO
from uuid import uuid4

import httpx

from src.voice.cascade import CascadeBackend, CascadeTurnMetrics
from src.voice.contracts import (
    AudioQueue,
    InterlocutorBackend,
    VoiceBackend,
    VoiceEvent,
    VoiceTurn,
)
from src.voice.controller import VoiceController
from src.voice.language import (
    DEFAULT_CASCADE_LANGUAGES,
    normalize_supported_languages,
    primary_language_tag,
)
from src.voice.vad import (
    DEFAULT_SAMPLE_RATE_HZ,
    ControllerVadConfig,
    Qwen3EotHook,
    SemanticEndOfTurnHook,
    SileroFrameVadAdapter,
    TurnDetector,
    WhisperBuiltInVadConfig,
)


WHISPER_BASE_URL = "http://127.0.0.1:9000"
VOICE_TURN_BASE_URL = "http://127.0.0.1:8000"
QWEN_TTS_BASE_URL = "http://127.0.0.1:9002"
WHISPER_PATH = "/inference"
QWEN_TTS_PATH = "/v1/audio/speech"
TRANSCRIBE_CPP_PATH = "/v1/audio/transcriptions"
OPTION_A_STT_DEFAULT_MODEL = "nemotron_3_5_q8:1120"
POKKA_REQUIRED_RAYON_THREADS = 4
DEFAULT_PCM_CHUNK_BYTES = 4096
MAX_WAV_BYTES = 25 * 1024 * 1024
MAX_TRANSCRIPT_CHARS = 1_000_000
MAX_SPEECH_TEXT_CHARS = 262_144
MAX_PCM_BYTES = 64 * 1024 * 1024
MAX_PCM_CHUNKS = 4096
MAX_SSE_BYTES = 4 * 1024 * 1024
MAX_SSE_LINE_BYTES = 1024 * 1024
PCM_SAMPLE_RATE = 24_000
PCM_CHANNELS = 1
PCM_SAMPLE_FORMAT = "s16le"


class VoiceServiceError(RuntimeError):
    """A configured speech-service request failed its transport contract."""


def assert_pokka_rayon_threads(env: Mapping[str, str] | None = None) -> None:
    """Fail fast unless the Pokka process is configured for its four-thread CPU profile."""
    threads = (os.environ if env is None else env).get("RAYON_NUM_THREADS")
    if threads != str(POKKA_REQUIRED_RAYON_THREADS):
        raise ValueError("Pokka Mini requires explicit RAYON_NUM_THREADS=4 (SpinPool performance)")


def _speech_service_healthy(client: httpx.Client, url: str) -> bool:
    try:
        response = client.get(url, timeout=httpx.Timeout(2.0))
        response.raise_for_status()
        return response.json() == {"status": "ok"}
    except (httpx.HTTPError, ValueError):
        return False


def _bounded_sse_lines(response: httpx.Response) -> Iterator[str]:
    total = 0
    pending = bytearray()
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > MAX_SSE_BYTES:
            raise VoiceServiceError("voice route SSE response exceeded its byte limit")
        pending.extend(chunk)
        while True:
            newline = pending.find(b"\n")
            if newline < 0:
                if len(pending) > MAX_SSE_LINE_BYTES:
                    raise VoiceServiceError("voice route SSE line exceeded its byte limit")
                break
            if newline > MAX_SSE_LINE_BYTES:
                raise VoiceServiceError("voice route SSE line exceeded its byte limit")
            raw = bytes(pending[:newline])
            del pending[: newline + 1]
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            try:
                yield raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise VoiceServiceError("voice route SSE line was not valid UTF-8") from exc
    if pending:
        raise VoiceServiceError("voice route ended with an incomplete SSE line")


def _require_wav(audio: bytes) -> None:
    if not isinstance(audio, bytes):
        raise TypeError("audio must be bytes")
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError("input must be a RIFF/WAVE file")
    if len(audio) < 44 or len(audio) > MAX_WAV_BYTES:
        raise ValueError("WAV input size is outside the accepted bounds")
    declared_size = struct.unpack_from("<I", audio, 4)[0] + 8
    if declared_size != len(audio):
        raise ValueError("RIFF size does not match the WAV input length")
    offset = 12
    fmt: tuple[int, int, int, int, int, int] | None = None
    data_size: int | None = None
    while offset + 8 <= len(audio):
        chunk_id = audio[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", audio, offset + 4)[0]
        body = offset + 8
        end = body + chunk_size
        padded_end = end + (chunk_size & 1)
        if end > len(audio) or padded_end > len(audio):
            raise ValueError("WAV chunk exceeds the declared RIFF boundary")
        if chunk_id == b"fmt ":
            if chunk_size < 16 or fmt is not None:
                raise ValueError("WAV must contain one valid fmt chunk")
            fmt = struct.unpack_from("<HHIIHH", audio, body)
        elif chunk_id == b"data":
            if data_size is not None:
                raise ValueError("WAV must contain one data chunk")
            data_size = chunk_size
        offset = padded_end
    if offset != len(audio) or fmt is None or data_size is None:
        raise ValueError("WAV requires complete fmt and data chunks")
    format_tag, channels, sample_rate, byte_rate, block_align, bits = fmt
    if (format_tag not in {1, 3} or channels < 1 or sample_rate < 1
            or bits not in ({8, 16, 24, 32} if format_tag == 1 else {32, 64})):
        raise ValueError("WAV format is unsupported")
    expected_align = channels * ((bits + 7) // 8)
    if block_align != expected_align or byte_rate != sample_rate * block_align:
        raise ValueError("WAV format rates are inconsistent")
    if data_size == 0 or data_size % block_align:
        raise ValueError("WAV data chunk is empty or not frame-aligned")


class WhisperHttpTranscriber:
    """Call Whisper.cpp's multipart ``/inference`` JSON endpoint."""

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str = WHISPER_BASE_URL,
        timeout_s: float = 90.0,
        vad_config: WhisperBuiltInVadConfig | None = None,
    ) -> None:
        if not isinstance(client, httpx.Client):
            raise TypeError("client must be an httpx.Client")
        if vad_config is not None and not isinstance(vad_config, WhisperBuiltInVadConfig):
            raise TypeError("vad_config must be a WhisperBuiltInVadConfig or None")
        self._client = client
        self._url = base_url.rstrip("/") + WHISPER_PATH
        self._health_url = base_url.rstrip("/") + "/health"
        self._timeout = httpx.Timeout(timeout_s)
        self._vad_config = vad_config

    @property
    def vad_config(self) -> WhisperBuiltInVadConfig | None:
        return self._vad_config

    def transcribe(
        self,
        audio: bytes,
        *,
        language: str | None = None,
        vad_config: WhisperBuiltInVadConfig | None = None,
    ) -> str:
        _require_wav(audio)
        if language is not None and (not isinstance(language, str) or not language.strip()):
            raise ValueError("language must be None or a non-empty string")
        if vad_config is not None and not isinstance(vad_config, WhisperBuiltInVadConfig):
            raise TypeError("vad_config must be a WhisperBuiltInVadConfig or None")
        form = {"response_format": "json"}
        if language is not None:
            form["language"] = primary_language_tag(language)
        effective_vad = vad_config if vad_config is not None else self._vad_config
        if effective_vad is not None and effective_vad.enabled:
            form.update(effective_vad.to_multipart_fields())
        try:
            with self._client.stream(
                "POST", self._url,
                files={"file": ("turn.wav", audio, "audio/wav")},
                data=form,
                timeout=self._timeout,
            ) as response:
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    if len(body) + len(chunk) > 2 * 1024 * 1024:
                        raise VoiceServiceError("Whisper response exceeded the JSON byte limit")
                    body.extend(chunk)
                payload = json.loads(body)
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            raise VoiceServiceError("Whisper transcription request failed") from exc
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or len(text) > MAX_TRANSCRIPT_CHARS:
            raise VoiceServiceError("Whisper response did not contain bounded text")
        return text

    def health(self) -> bool:
        return _speech_service_healthy(self._client, self._health_url)


class TranscribeCppStreamingTranscriber:
    """Client for a managed streaming STT bridge, defaulting to Nemotron.

    The bridge accepts a bounded WAV multipart upload and streams SSE snapshots
    with JSON fields ``text`` (the full hypothesis) and ``final`` (a boolean).
    """

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str = WHISPER_BASE_URL,
        timeout_s: float = 90.0,
        model: str = OPTION_A_STT_DEFAULT_MODEL,
    ) -> None:
        if not isinstance(client, httpx.Client):
            raise TypeError("client must be an httpx.Client")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self._client = client
        self._url = base_url.rstrip("/") + TRANSCRIBE_CPP_PATH
        self._health_url = base_url.rstrip("/") + "/health"
        self._timeout = httpx.Timeout(timeout_s)
        self._model = model

    def stream_transcripts(self, audio: bytes, *, language: str | None = None) -> Iterator[str]:
        _require_wav(audio)
        form = {"stream": "true", "model": self._model}
        if language is not None:
            form["language"] = primary_language_tag(language)
        try:
            with self._client.stream(
                "POST",
                self._url,
                files={"file": ("turn.wav", audio, "audio/wav")},
                data=form,
                headers={"Accept": "text/event-stream"},
                timeout=self._timeout,
            ) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0]
                if content_type.strip().lower() != "text/event-stream":
                    raise VoiceServiceError("transcribe.cpp bridge returned a non-SSE response")
                data_lines: list[str] = []
                for line in _bounded_sse_lines(response):
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                    elif not line and data_lines:
                        payload = json.loads("\n".join(data_lines))
                        data_lines.clear()
                        text = payload.get("text") if isinstance(payload, dict) else None
                        final = payload.get("final") if isinstance(payload, dict) else None
                        if (
                            not isinstance(text, str)
                            or len(text) > MAX_TRANSCRIPT_CHARS
                            or not isinstance(final, bool)
                        ):
                            raise VoiceServiceError("transcribe.cpp bridge emitted a malformed snapshot")
                        yield text
                        if final:
                            return
                raise VoiceServiceError("transcribe.cpp bridge ended without a final transcript")
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise VoiceServiceError("transcribe.cpp transcription request failed") from exc

    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        text = ""
        for text in self.stream_transcripts(audio, language=language):
            pass
        return text

    def health(self) -> bool:
        return _speech_service_healthy(self._client, self._health_url)


class _PcmHttpSynthesizer:
    """Shared mono 24 kHz s16le HTTP streaming and cancellation."""

    _service_name: str

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str = QWEN_TTS_BASE_URL,
        voice: str | None = None,
        timeout_s: float = 120.0,
        pcm_chunk_bytes: int | None = None,
    ) -> None:
        if not isinstance(client, httpx.Client):
            raise TypeError("client must be an httpx.Client")
        if voice is not None and (not isinstance(voice, str) or not voice.strip()):
            raise ValueError("voice must be None or a non-empty string")
        if pcm_chunk_bytes is not None and (
            isinstance(pcm_chunk_bytes, bool)
            or not isinstance(pcm_chunk_bytes, int)
            or pcm_chunk_bytes < 2
            or pcm_chunk_bytes % 2 != 0
        ):
            raise ValueError("pcm_chunk_bytes must be None or an even integer >= 2")
        self._client = client
        self._url = base_url.rstrip("/") + QWEN_TTS_PATH
        self._health_url = base_url.rstrip("/") + "/health"
        self._voice = voice
        self._timeout = httpx.Timeout(timeout_s)
        self._pcm_chunk_bytes = pcm_chunk_bytes
        self._lock = threading.Lock()
        self._active_stream: _ReservedPcmStream | None = None

    def stream_pcm(self, text: str, *, language: str | None = None) -> _ReservedPcmStream:
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_SPEECH_TEXT_CHARS:
            raise ValueError("speech text must be non-empty and within the size limit")
        payload = self._speech_payload(text, language)
        with self._lock:
            if self._active_stream is not None:
                raise VoiceServiceError(f"a {self._service_name} stream is already active")
            stream = _ReservedPcmStream(self, payload)
            self._active_stream = stream
        return stream

    def _speech_payload(self, text: str, language: str | None) -> dict[str, str]:
        payload: dict[str, str] = {"input": text, "response_format": "pcm"}
        if self._voice is not None:
            payload["voice"] = self._voice
        return payload

    def _stream(
        self, stream: _ReservedPcmStream, payload: dict[str, str]
    ) -> Generator[bytes, None, None]:
        total = 0
        chunk_count = 0
        try:
            if stream.cancel_requested.is_set():
                return
            with self._client.stream(
                "POST", self._url, json=payload, timeout=self._timeout
            ) as response:
                with self._lock:
                    stream.response = response
                    cancelled = stream.cancel_requested.is_set()
                if cancelled:
                    return
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type != "audio/pcm":
                    raise VoiceServiceError(f"{self._service_name} returned a non-PCM response")
                for raw_chunk in response.iter_bytes():
                    if stream.cancel_requested.is_set():
                        return
                    if not isinstance(raw_chunk, bytes) or not raw_chunk:
                        continue
                    if self._pcm_chunk_bytes is None or len(raw_chunk) <= self._pcm_chunk_bytes:
                        slices = (raw_chunk,)
                    else:
                        step = self._pcm_chunk_bytes
                        slices = tuple(
                            raw_chunk[offset : offset + step]
                            for offset in range(0, len(raw_chunk), step)
                        )
                    for chunk in slices:
                        if stream.cancel_requested.is_set():
                            return
                        if chunk_count >= MAX_PCM_CHUNKS:
                            raise VoiceServiceError(f"{self._service_name} exceeded the PCM chunk limit")
                        total += len(chunk)
                        if total > MAX_PCM_BYTES:
                            raise VoiceServiceError(f"{self._service_name} exceeded the PCM byte limit")
                        chunk_count += 1
                        yield chunk
        except httpx.HTTPError as exc:
            if not stream.cancel_requested.is_set():
                raise VoiceServiceError(f"{self._service_name} request failed") from exc
        finally:
            self._release_stream(stream)

    def _release_stream(self, stream: _ReservedPcmStream) -> None:
        with self._lock:
            stream.response = None
            if self._active_stream is stream:
                self._active_stream = None

    def cancel(self) -> None:
        with self._lock:
            stream = self._active_stream
            if stream is None or stream.cancel_requested.is_set():
                return
            stream.cancel_requested.set()
            response = stream.response
        try:
            if response is not None:
                # The speech bridge uses client disconnect to stop the server-side stream.
                response.close()
        finally:
            self._release_stream(stream)

    def health(self) -> bool:
        return _speech_service_healthy(self._client, self._health_url)


class _ReservedPcmStream:
    """Own a reserved stream even when callers close it before first iteration."""

    def __init__(self, owner: _PcmHttpSynthesizer, payload: dict[str, str]) -> None:
        self._owner = owner
        self.cancel_requested = threading.Event()
        self.response: httpx.Response | None = None
        self._iterator = owner._stream(self, payload)
        self._closed = False

    def __iter__(self) -> "_ReservedPcmStream":
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        try:
            return next(self._iterator)
        except StopIteration:
            self._closed = True
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._iterator.close()
        self._owner._release_stream(self)


class QwenTtsHttpSynthesizer(_PcmHttpSynthesizer):
    """Stream Qwen TTS's documented mono 24 kHz signed-16 PCM response."""

    supports_language_param = False
    _service_name = "Qwen TTS"

    def _speech_payload(self, text: str, language: str | None) -> dict[str, str]:
        if language is not None:
            raise ValueError("the pinned Qwen TTS HTTP contract has no language field")
        return super()._speech_payload(text, language)


class PokkaMiniHttpSynthesizer(_PcmHttpSynthesizer):
    """Stream mono 24 kHz s16le PCM from the managed Pokka Mini HTTP bridge.

    Pokka code and weights are Apache-2.0. Default voices: en-us-f (CC0-1.0)
    and the Pokka Italian preset it (CC-BY-4.0, bgub/pokka).
    """

    supports_language_param = True
    _service_name = "Pokka Mini TTS"

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str = QWEN_TTS_BASE_URL,
        voice: str | None = None,
        timeout_s: float = 120.0,
        pcm_chunk_bytes: int | None = None,
        language: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        assert_pokka_rayon_threads(env)
        super().__init__(
            client,
            base_url=base_url,
            voice=voice,
            timeout_s=timeout_s,
            pcm_chunk_bytes=pcm_chunk_bytes,
        )
        self._language = primary_language_tag(language) if language is not None else "en"

    def _speech_payload(self, text: str, language: str | None) -> dict[str, str]:
        lang = primary_language_tag(language) if language is not None else self._language
        payload = super()._speech_payload(text, language)
        payload["language"] = lang
        payload.setdefault("voice", {"en": "en-us-f", "it": "it"}.get(lang, lang))
        return payload


class VoiceTurnSseClient:
    """Adapt the first-party ``/v1/voice/turn`` SSE events to VoiceEvent values."""

    supports_language_param: bool = True

    _EVENT_MAP = {
        "answer.delta": "text_delta",
        "display": "display",
        "preserve": "preserve",
        "done": "end",
        "error": "error",
    }

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str = VOICE_TURN_BASE_URL,
        timeout_s: float = 120.0,
    ) -> None:
        if not isinstance(client, httpx.Client):
            raise TypeError("client must be an httpx.Client")
        self._client = client
        self._url = base_url.rstrip("/") + "/v1/voice/turn"
        self._health_url = base_url.rstrip("/") + "/health"
        self._timeout = httpx.Timeout(timeout_s)
        self._state_lock = threading.Lock()
        self._active_response: httpx.Response | None = None
        self._stream_active = False
        self._cancel_requested = threading.Event()

    def stream_turn(
        self,
        transcript: str,
        *,
        session_id: str,
        turn_id: str,
        response_mode: str = "normal",
        must_preserve: tuple[str, ...] = (),
        response_goal: str = "spoken",
        include_display: bool = False,
        language: str | None = None,
        conversation_context: str | None = None,
    ) -> Iterator[VoiceEvent]:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not isinstance(turn_id, str) or not turn_id.strip() or len(turn_id) > 256:
            raise ValueError("turn_id must be non-empty and at most 256 characters")
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError("transcript must be non-empty")
        if response_goal not in {"spoken", "display"}:
            raise ValueError("response_goal must be spoken or display")
        if not isinstance(include_display, bool):
            raise TypeError("include_display must be a bool")
        if include_display and response_goal != "spoken":
            raise ValueError("include_display requires response_goal=spoken")
        if response_mode not in {"normal", "verbatim"}:
            raise ValueError("response_mode must be normal or verbatim")
        if conversation_context is not None and not isinstance(conversation_context, str):
            raise TypeError("conversation_context must be a string or None")
        if language is not None and (not isinstance(language, str) or not language.strip()):
            raise ValueError("language must be None or a non-empty string")
        if any(not isinstance(value, str) or not value.strip() for value in must_preserve):
            raise ValueError("must_preserve values must be non-empty strings")
        payload: dict[str, object] = {
            "session_id": session_id,
            "user_request": transcript,
            "response_goal": response_goal,
            "include_display": include_display,
            "response_mode": response_mode,
            "must_preserve": list(must_preserve),
            "cancel_token": turn_id,
        }
        if conversation_context is not None:
            payload["conversation_context"] = conversation_context
        if language is not None:
            payload["language"] = language
        with self._state_lock:
            if self._stream_active:
                raise VoiceServiceError("a voice route stream is already active")
            self._stream_active = True
            self._cancel_requested.clear()
        seen_turn: str | None = None
        expected_sequence = 1
        terminal = False
        was_cancelled = False
        try:
            with self._client.stream(
                "POST", self._url, json=payload,
                headers={"accept": "text/event-stream", "x-session-id": session_id},
                timeout=self._timeout,
            ) as response:
                with self._state_lock:
                    self._active_response = response
                    cancelled = self._cancel_requested.is_set()
                if cancelled:
                    return
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type != "text/event-stream":
                    raise VoiceServiceError("voice route did not return an SSE response")
                event_name: str | None = None
                data_lines: list[str] = []
                buffered_chars = 0
                for line in _bounded_sse_lines(response):
                    # A transport chunk can contain several complete SSE events.
                    # Closing the response does not discard lines already buffered
                    # from that chunk, so suppress the tail after cancellation too.
                    if self._cancel_requested.is_set():
                        was_cancelled = True
                        return
                    if line == "":
                        if event_name is None and not data_lines:
                            continue
                        if event_name not in self._EVENT_MAP or not data_lines:
                            raise VoiceServiceError("voice route emitted malformed SSE")
                        try:
                            item = json.loads("\n".join(data_lines))
                        except (TypeError, json.JSONDecodeError) as exc:
                            raise VoiceServiceError("voice route emitted invalid SSE JSON") from exc
                        if not isinstance(item, dict):
                            raise VoiceServiceError("voice route emitted a non-object event")
                        event_turn_id = item.get("turn_id")
                        sequence = item.get("sequence")
                        if (not isinstance(event_turn_id, str) or not event_turn_id
                                or not isinstance(sequence, int) or isinstance(sequence, bool)
                                or sequence != expected_sequence):
                            raise VoiceServiceError("voice route event identity/sequence mismatch")
                        if seen_turn is None:
                            seen_turn = event_turn_id
                        elif event_turn_id != seen_turn:
                            raise VoiceServiceError("voice route changed turn identity midstream")
                        kind = self._EVENT_MAP[event_name]
                        if kind == "text_delta":
                            value = item.get("text")
                            if not isinstance(value, str):
                                raise VoiceServiceError("voice route emitted malformed text delta")
                            event = VoiceEvent(kind, value)
                        elif kind == "display":
                            value = item.get("payload")
                            if not isinstance(value, dict):
                                raise VoiceServiceError("voice route emitted malformed display data")
                            event = VoiceEvent(kind, value)
                        elif kind == "preserve":
                            values = item.get("values")
                            if (not isinstance(values, list)
                                    or any(not isinstance(value, str) for value in values)):
                                raise VoiceServiceError("voice route emitted malformed preserve data")
                            event = VoiceEvent(kind, tuple(values))
                        elif kind == "error":
                            code = item.get("code")
                            if not isinstance(code, str) or not code:
                                raise VoiceServiceError("voice route emitted malformed error data")
                            event = VoiceEvent(kind, code)
                        else:
                            event = VoiceEvent(kind)
                        if (kind in {"end", "error"}
                                and item.get("cancel_token") != turn_id):
                            raise VoiceServiceError("voice route cancellation token did not match turn")
                        expected_sequence += 1
                        terminal = kind in {"end", "error"}
                        if self._cancel_requested.is_set():
                            was_cancelled = True
                            return
                        yield event
                        if terminal:
                            return
                        event_name = None
                        data_lines = []
                        buffered_chars = 0
                        continue
                    if line.startswith(":"):
                        continue
                    field, _, value = line.partition(":")
                    if value.startswith(" "):
                        value = value[1:]
                    if field == "event":
                        if event_name is not None:
                            raise VoiceServiceError("voice route emitted duplicate SSE event field")
                        event_name = value
                    elif field == "data":
                        buffered_chars += len(value)
                        if buffered_chars > 1_048_576:
                            raise VoiceServiceError("voice route SSE event exceeded its size limit")
                        data_lines.append(value)
                if event_name is not None or data_lines:
                    raise VoiceServiceError("voice route ended with an incomplete SSE event")
                was_cancelled = self._cancel_requested.is_set()
        except httpx.HTTPError as exc:
            was_cancelled = self._cancel_requested.is_set()
            if not was_cancelled:
                raise VoiceServiceError("voice route request failed") from exc
        finally:
            with self._state_lock:
                # Retire and reset before another stream can be admitted.
                self._active_response = None
                self._stream_active = False
                self._cancel_requested.clear()
        if not terminal and not was_cancelled:
            raise VoiceServiceError("voice route ended without a terminal event")

    def inject(self, text: str) -> None:
        raise VoiceServiceError("the first-party voice route has no inject endpoint")

    def cancel_generation(self) -> None:
        with self._state_lock:
            # Bind the signal and response snapshot to the same generation.
            self._cancel_requested.set()
            response = self._active_response
        if response is not None:
            response.close()

    def cancel_orchestrator(self) -> None:
        # This API has no separate remote cancel operation: closing its SSE
        # response is the route's request-disconnect cancellation signal.
        self.cancel_generation()

    def health(self) -> bool:
        try:
            with self._client.stream("GET", self._health_url, timeout=httpx.Timeout(2.0)) as response:
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    if len(body) + len(chunk) > 1024 * 1024:
                        return False
                    body.extend(chunk)
                payload = json.loads(body)
                return isinstance(payload, dict) and payload.get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False


class VoiceEventJsonlRecorder:
    """Write bounded, privacy-minimal event metadata for a WAV/PCM harness.

    Text, transcript, protected literals and audio bytes are intentionally not
    copied into the journal.  It records event order/type and byte/character
    sizes only, so a control harness can inspect completion/error behavior
    without turning the log into a transcript or an audio artifact.
    """

    def __init__(self, sink: TextIO, *, max_events: int = 8192) -> None:
        self._sink = sink
        self._max_events = max_events
        self._sequence = 0

    def record(self, event: object) -> None:
        if not isinstance(event, VoiceEvent):
            raise TypeError("event must be a VoiceEvent")
        if self._sequence >= self._max_events:
            raise VoiceServiceError("voice event journal exceeded its event limit")
        payload = event.payload
        if isinstance(payload, bytes):
            size = len(payload)
        elif isinstance(payload, str):
            size = len(payload)
        elif payload is None:
            size = 0
        else:
            size = None
        if size is not None and size > MAX_PCM_BYTES:
            raise VoiceServiceError("voice event payload exceeded its size limit")
        row = {"sequence": self._sequence, "kind": event.kind, "payload_size": size}
        self._sink.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        self._sequence += 1


class VoiceHttpHarness:
    """Drive an injected voice backend from WAV input and journal PCM events."""

    def __init__(self, backend: VoiceBackend, recorder: VoiceEventJsonlRecorder) -> None:
        self._backend = backend
        self._recorder = recorder

    def stream(self, turn: VoiceTurn) -> Iterable[VoiceEvent]:
        _require_wav(turn.audio_chunk)
        total_pcm = 0
        terminal = False
        for index, event in enumerate(self._backend.respond(turn)):
            if index >= MAX_PCM_CHUNKS:
                raise VoiceServiceError("voice harness exceeded its event limit")
            if not isinstance(event, VoiceEvent):
                raise VoiceServiceError("voice backend emitted a malformed event")
            if event.kind not in {
                "text_delta", "display", "preserve", "audio_chunk", "tool_call", "end", "error"
            }:
                raise VoiceServiceError("voice backend emitted an unknown event kind")
            if event.kind == "audio_chunk":
                if not isinstance(event.payload, bytes):
                    raise VoiceServiceError("voice backend emitted a malformed PCM chunk")
                total_pcm += len(event.payload)
                if total_pcm > MAX_PCM_BYTES:
                    raise VoiceServiceError("voice harness exceeded its PCM byte limit")
            elif event.kind in {"end", "error"}:
                terminal = True
            self._recorder.record(event)
            yield event
            if terminal:
                return
        if not terminal:
            raise VoiceServiceError("voice backend ended without a terminal event")


class VoiceWavFileHarness:
    """Run one WAV turn through the existing controller and emit a WAV plus JSONL."""

    def __init__(
        self,
        controller: VoiceController,
        recorder: VoiceEventJsonlRecorder,
    ) -> None:
        self._controller = controller
        self._recorder = recorder

    def run(
        self,
        wav_input: bytes,
        *,
        session_id: str,
        turn_id: str,
        language: str | None = None,
    ) -> tuple[bytes, bytes]:
        _require_wav(wav_input)
        turn = VoiceTurn(
            turn_id=turn_id,
            session_id=session_id,
            audio_chunk=wav_input,
            language=language,
        )
        text_parts: list[str] = []
        text_chars = 0
        pcm_output = bytearray()
        total_pcm = 0
        terminal = False
        events = iter(self._controller.respond(turn))
        try:
            for index, event in enumerate(events):
                if index >= MAX_PCM_CHUNKS:
                    raise VoiceServiceError("voice file harness exceeded its event limit")
                if not isinstance(event, VoiceEvent):
                    raise VoiceServiceError("voice controller emitted a malformed event")
                self._recorder.record(event)
                if event.kind == "text_delta":
                    if not isinstance(event.payload, str):
                        raise VoiceServiceError("voice controller emitted malformed text")
                    text_chars += len(event.payload)
                    if text_chars > MAX_SPEECH_TEXT_CHARS:
                        raise VoiceServiceError("voice answer exceeded the speech text limit")
                    text_parts.append(event.payload)
                elif event.kind == "error":
                    raise VoiceServiceError("voice controller rejected the turn")
                elif event.kind == "audio_chunk":
                    if not isinstance(event.payload, bytes) or len(event.payload) % 2:
                        raise VoiceServiceError("voice controller emitted malformed s16le PCM")
                    total_pcm += len(event.payload)
                    if total_pcm > MAX_PCM_BYTES:
                        raise VoiceServiceError("voice controller exceeded the PCM byte limit")
                    pcm_output.extend(event.payload)
                elif event.kind == "end":
                    terminal = True
                    break
        finally:
            close = getattr(events, "close", None)
            if callable(close):
                close()
        if not terminal:
            raise VoiceServiceError("voice controller ended without a terminal event")
        answer = "".join(text_parts)
        if not answer.strip():
            raise VoiceServiceError("voice controller produced no spoken text")
        if total_pcm == 0:
            raise VoiceServiceError("voice controller produced no PCM audio")
        wav_output = io.BytesIO()
        with wave.open(wav_output, "wb") as writer:
            writer.setnchannels(PCM_CHANNELS)
            writer.setsampwidth(2)
            writer.setframerate(PCM_SAMPLE_RATE)
            writer.writeframes(bytes(pcm_output))
        return wav_output.getvalue(), bytes(pcm_output)


def _read_wav_file(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_WAV_BYTES:
            raise ValueError("WAV input must be a bounded regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_WAV_BYTES + 1)
        if len(data) > MAX_WAV_BYTES:
            raise ValueError("WAV input exceeds the size limit")
        _require_wav(data)
        return data
    finally:
        os.close(fd)


def _write_new_file(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            path.unlink()
        except OSError:
            pass
        raise
    else:
        os.close(fd)


def wav_harness_main(argv: list[str] | None = None) -> int:
    """CLI entry point; a deployment supplies its controller/service factory."""
    parser = argparse.ArgumentParser(description="Run one bounded WAV voice turn")
    parser.add_argument("--factory", required=True, help="Python module:function returning components")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pcm-output", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--turn-id", required=True)
    parser.add_argument("--language")
    args = parser.parse_args(argv)
    targets = [args.input.resolve(), args.output.resolve(), args.pcm_output.resolve(), args.events.resolve()]
    if len(set(targets)) != len(targets):
        parser.error("input, WAV, PCM, and event paths must be distinct")
    module_name, separator, function_name = args.factory.partition(":")
    if not separator or not module_name or not function_name:
        parser.error("--factory must have module:function form")
    factory = getattr(importlib.import_module(module_name), function_name, None)
    if not callable(factory):
        parser.error("--factory target is not callable")
    components = factory()
    if not isinstance(components, dict):
        parser.error("factory must return a component dictionary")
    try:
        controller = components["controller"]
    except KeyError as exc:
        parser.error(f"factory omitted required component {exc.args[0]!r}")
    wav_input = _read_wav_file(args.input)
    event_fd = os.open(
        args.events,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        with os.fdopen(event_fd, "w", encoding="utf-8", closefd=False) as event_file:
            harness = VoiceWavFileHarness(
                controller,
                VoiceEventJsonlRecorder(event_file),
            )
            wav_output, pcm_output = harness.run(
                wav_input,
                session_id=args.session_id,
                turn_id=args.turn_id,
                language=args.language,
            )
    finally:
        os.close(event_fd)
    _write_new_file(args.output, wav_output)
    _write_new_file(args.pcm_output, pcm_output)
    return 0


def _validate_http_base_url(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty HTTP URL")
    cleaned = value.strip().rstrip("/")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ValueError(f"{name} must start with http:// or https://")
    return cleaned


def _validate_positive_timeout(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return numeric


@dataclass(frozen=True)
class CascadeBackendConfig:
    """Default to the UFH CPU stack, with explicit Whisper/Qwen compatibility.

    The STT and TTS URLs, timeouts and injected clients/transports are shared
    by both layouts through the existing whisper and qwentts settings.
    A legacy Whisper VAD config on its own selects the Whisper/Qwen layout.
    """

    whisper_url: str = WHISPER_BASE_URL
    voice_turn_url: str = VOICE_TURN_BASE_URL
    qwentts_url: str = QWEN_TTS_BASE_URL
    whisper_timeout_s: float = 90.0
    voice_turn_timeout_s: float = 120.0
    qwentts_timeout_s: float = 120.0
    qwentts_voice: str | None = None
    pcm_chunk_bytes: int | None = DEFAULT_PCM_CHUNK_BYTES
    incremental_tts: bool = True
    tts_text_normalization: bool | None = None
    tts_respell: bool | None = None
    tts_language: str | None = None
    cascade_languages: tuple[str, ...] = tuple(sorted(DEFAULT_CASCADE_LANGUAGES))
    whisper_vad_config: WhisperBuiltInVadConfig | None = None
    voice_layout: str | None = None
    option_a_use_whisper: bool = False
    pcm_capture_hook: HumanPcmCaptureHook | None = None
    option_a_stt_model: str = OPTION_A_STT_DEFAULT_MODEL
    tts_backend: str | None = None

    def __post_init__(self) -> None:
        if self.tts_backend not in (None, "qwen_tts", "pokka_mini"):
            raise ValueError("tts_backend must be qwen_tts, pokka_mini, or None")
        if self.voice_layout is None:
            legacy = self.tts_backend == "qwen_tts" or (
                self.tts_backend is None
                and self.whisper_vad_config is not None
                and not self.option_a_use_whisper
            )
            object.__setattr__(
                self, "voice_layout", "whisper_qwentts" if legacy else "option_a_pure_cpu"
            )
        if self.voice_layout not in ("whisper_qwentts", "option_a_pure_cpu"):
            raise ValueError("voice_layout must be whisper_qwentts or option_a_pure_cpu")
        if self.tts_backend is not None:
            expected_tts = "pokka_mini" if self.voice_layout == "option_a_pure_cpu" else "qwen_tts"
            if self.tts_backend != expected_tts:
                raise ValueError("tts_backend conflicts with voice_layout")
        if not isinstance(self.option_a_use_whisper, bool):
            raise TypeError("option_a_use_whisper must be a bool")
        if not isinstance(self.option_a_stt_model, str) or not self.option_a_stt_model.strip():
            raise ValueError("option_a_stt_model must be a non-empty string")
        object.__setattr__(
            self, "whisper_url", _validate_http_base_url(self.whisper_url, "whisper_url")
        )
        object.__setattr__(
            self,
            "voice_turn_url",
            _validate_http_base_url(self.voice_turn_url, "voice_turn_url"),
        )
        object.__setattr__(
            self, "qwentts_url", _validate_http_base_url(self.qwentts_url, "qwentts_url")
        )
        object.__setattr__(
            self,
            "whisper_timeout_s",
            _validate_positive_timeout(self.whisper_timeout_s, "whisper_timeout_s"),
        )
        object.__setattr__(
            self,
            "voice_turn_timeout_s",
            _validate_positive_timeout(self.voice_turn_timeout_s, "voice_turn_timeout_s"),
        )
        object.__setattr__(
            self,
            "qwentts_timeout_s",
            _validate_positive_timeout(self.qwentts_timeout_s, "qwentts_timeout_s"),
        )
        if self.qwentts_voice is not None and (
            not isinstance(self.qwentts_voice, str) or not self.qwentts_voice.strip()
        ):
            raise ValueError("qwentts_voice must be None or a non-empty string")
        if self.pcm_chunk_bytes is not None and (
            isinstance(self.pcm_chunk_bytes, bool)
            or not isinstance(self.pcm_chunk_bytes, int)
            or self.pcm_chunk_bytes < 2
            or self.pcm_chunk_bytes % 2 != 0
        ):
            raise ValueError("pcm_chunk_bytes must be None or an even integer >= 2")
        if not isinstance(self.incremental_tts, bool):
            raise TypeError("incremental_tts must be a bool")
        if self.tts_text_normalization is not None and not isinstance(
            self.tts_text_normalization, bool
        ):
            raise TypeError("tts_text_normalization must be None or a bool")
        if self.tts_respell is not None and not isinstance(self.tts_respell, bool):
            raise TypeError("tts_respell must be None or a bool")
        if self.tts_language is not None and (
            not isinstance(self.tts_language, str) or not self.tts_language.strip()
        ):
            raise ValueError("tts_language must be None or a non-empty string")
        normalized = tuple(sorted(normalize_supported_languages(self.cascade_languages)))
        if not normalized:
            raise ValueError("cascade_languages must contain at least one language")
        object.__setattr__(self, "cascade_languages", normalized)
        if self.whisper_vad_config is not None and not isinstance(
            self.whisper_vad_config, WhisperBuiltInVadConfig
        ):
            raise TypeError("whisper_vad_config must be a WhisperBuiltInVadConfig or None")


class HumanPcmCaptureHook:
    """Opt-in CS-4 capture of mono 16 kHz s16le input, never TTS output.

    Set ``VoiceTurn.metadata["vad_speech_ratio"]`` from the turn's VAD frame counts
    when available. Missing measurements are recorded as JSON null.
    """

    def __init__(self, capture_dir: Path | None = None) -> None:
        self.capture_dir = capture_dir
        self._lock = threading.Lock()

    def __call__(self, turn: VoiceTurn) -> None:
        if self.capture_dir is None or not turn.audio_chunk:
            return
        ratio = turn.metadata.get("vad_speech_ratio")
        if ratio is not None and (
            isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1
        ):
            raise ValueError("vad_speech_ratio must be between 0 and 1")
        audio = turn.audio_chunk
        if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
            _require_wav(audio)
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
                    DEFAULT_SAMPLE_RATE_HZ, 1, 2
                ):
                    raise ValueError("CS-4 capture requires mono 16 kHz s16le WAV")
                pcm = wav.readframes(wav.getnframes())
        else:
            pcm = audio
            if len(pcm) % 2 or len(pcm) > MAX_WAV_BYTES - 44:
                raise ValueError("CS-4 PCM must be bounded and sample-aligned")
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav:
                wav.setparams((1, 2, DEFAULT_SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            audio = wav_buffer.getvalue()

        filename = f"{uuid4().hex}.wav"
        row = json.dumps(
            {
                "turn_id": turn.turn_id,
                "language": turn.language,
                "duration_ms": len(pcm) * 1000 / (2 * DEFAULT_SAMPLE_RATE_HZ),
                "sample_rate_hz": DEFAULT_SAMPLE_RATE_HZ,
                "vad_speech_ratio": ratio,
                "wav_file": filename,
            }
        )
        with self._lock:
            self.capture_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            path = self.capture_dir / filename
            _write_new_file(path, audio)
            try:
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
                with os.fdopen(
                    os.open(self.capture_dir / "turns.jsonl", flags, 0o600), "a", encoding="utf-8"
                ) as manifest:
                    manifest.write(row + "\n")
            except Exception:
                path.unlink()
                raise


class InMemoryAudioQueue:
    """Thread-safe bounded audio playback queue for cascade/controller wiring."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queued: dict[tuple[str, str], list[bytes]] = {}
        self._stopped_turns: list[tuple[str, str]] = []

    def enqueue(self, session_id: str, turn_id: str, frame: bytes) -> None:
        with self._lock:
            self._queued.setdefault((session_id, turn_id), []).append(frame)

    def pending_frames(self, session_id: str, turn_id: str) -> int:
        with self._lock:
            return len(self._queued.get((session_id, turn_id), ()))

    def stopped_turns(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(self._stopped_turns)

    def stop_queued_audio(self, session_id: str, turn_id: str) -> None:
        with self._lock:
            self._queued.pop((session_id, turn_id), None)
            self._stopped_turns.append((session_id, turn_id))


def build_cascade_backend(
    config: CascadeBackendConfig | None = None,
    *,
    whisper_client: httpx.Client | None = None,
    voice_turn_client: httpx.Client | None = None,
    qwentts_client: httpx.Client | None = None,
    whisper_transport: httpx.BaseTransport | None = None,
    voice_turn_transport: httpx.BaseTransport | None = None,
    qwentts_transport: httpx.BaseTransport | None = None,
    on_turn_metrics: Callable[[CascadeTurnMetrics], None] | None = None,
    env: Mapping[str, str] | None = None,
) -> CascadeBackend:
    """Wire the selected :9000 STT and :9002 TTS around the :8000 voice turn."""
    cfg = config if config is not None else CascadeBackendConfig()
    if not isinstance(cfg, CascadeBackendConfig):
        raise TypeError("config must be a CascadeBackendConfig or None")
    option_a = cfg.voice_layout == "option_a_pure_cpu"
    if option_a:
        assert_pokka_rayon_threads(env)
    owned_clients: list[httpx.Client] = []
    try:
        if whisper_client is None:
            whisper_kwargs: dict[str, Any] = {"timeout": cfg.whisper_timeout_s}
            if whisper_transport is not None:
                whisper_kwargs["transport"] = whisper_transport
            whisper_client = httpx.Client(**whisper_kwargs)
            owned_clients.append(whisper_client)
        if voice_turn_client is None:
            route_kwargs: dict[str, Any] = {"timeout": cfg.voice_turn_timeout_s}
            if voice_turn_transport is not None:
                route_kwargs["transport"] = voice_turn_transport
            voice_turn_client = httpx.Client(**route_kwargs)
            owned_clients.append(voice_turn_client)
        if qwentts_client is None:
            tts_kwargs: dict[str, Any] = {"timeout": cfg.qwentts_timeout_s}
            if qwentts_transport is not None:
                tts_kwargs["transport"] = qwentts_transport
            qwentts_client = httpx.Client(**tts_kwargs)
            owned_clients.append(qwentts_client)

        if option_a and not cfg.option_a_use_whisper:
            transcriber = TranscribeCppStreamingTranscriber(
                whisper_client,
                base_url=cfg.whisper_url,
                timeout_s=cfg.whisper_timeout_s,
                model=cfg.option_a_stt_model,
            )
        else:
            transcriber = WhisperHttpTranscriber(
                whisper_client,
                base_url=cfg.whisper_url,
                timeout_s=cfg.whisper_timeout_s,
                vad_config=cfg.whisper_vad_config,
            )
        voice_turn = VoiceTurnSseClient(
            voice_turn_client,
            base_url=cfg.voice_turn_url,
            timeout_s=cfg.voice_turn_timeout_s,
        )
        synth_class = PokkaMiniHttpSynthesizer if option_a else QwenTtsHttpSynthesizer
        synth_kwargs = {"env": env, "language": cfg.tts_language} if option_a else {}
        synthesizer = synth_class(
            qwentts_client,
            base_url=cfg.qwentts_url,
            voice=cfg.qwentts_voice,
            timeout_s=cfg.qwentts_timeout_s,
            pcm_chunk_bytes=cfg.pcm_chunk_bytes,
            **synth_kwargs,
        )
        return CascadeBackend(
            transcriber,
            voice_turn,
            synthesizer,
            tts_text_normalization=True if option_a else cfg.tts_text_normalization,
            tts_respell=cfg.tts_respell,
            tts_language=cfg.tts_language,
            incremental_tts=cfg.incremental_tts,
            on_turn_metrics=on_turn_metrics,
            owned_resources=owned_clients,
            pcm_capture_hook=cfg.pcm_capture_hook,
        )
    except Exception:
        for client in owned_clients:
            try:
                client.close()
            except Exception:
                pass
        raise


def build_cascade_controller(
    config: CascadeBackendConfig | None = None,
    *,
    audio_queue: AudioQueue | None = None,
    interlocutor: InterlocutorBackend | None = None,
    interlocutor_languages: Iterable[str] = frozenset(),
    cascade_backend: CascadeBackend | None = None,
    whisper_client: httpx.Client | None = None,
    voice_turn_client: httpx.Client | None = None,
    qwentts_client: httpx.Client | None = None,
    whisper_transport: httpx.BaseTransport | None = None,
    voice_turn_transport: httpx.BaseTransport | None = None,
    qwentts_transport: httpx.BaseTransport | None = None,
    on_turn_metrics: Callable[[CascadeTurnMetrics], None] | None = None,
    env: Mapping[str, str] | None = None,
    silero_vad: SileroFrameVadAdapter | None = None,
    qwen3_eot_client: httpx.Client | None = None,
    **controller_kwargs: Any,
) -> VoiceController:
    """Build a ``VoiceController`` wired to the HTTP cascade (permanent D8 fallback)."""
    cfg = config if config is not None else CascadeBackendConfig()
    if silero_vad is not None:
        if controller_kwargs.get("turn_detector") is not None:
            raise ValueError("supply either silero_vad or turn_detector")
        option_a = cfg.voice_layout == "option_a_pure_cpu"
        vad_config = (
            ControllerVadConfig.for_cs22_v1()
            if option_a
            else ControllerVadConfig(vad_mode="silero_adapter")
        )
        semantic_hook = Qwen3EotHook(qwen3_eot_client, env=env) if option_a else SemanticEndOfTurnHook()
        controller_kwargs["turn_detector"] = TurnDetector(
            vad_config,
            detector=silero_vad,
            semantic_hook=semantic_hook,
        )
    owns_cascade = cascade_backend is None
    cascade = (
        cascade_backend
        if cascade_backend is not None
        else build_cascade_backend(
            cfg,
            whisper_client=whisper_client,
            voice_turn_client=voice_turn_client,
            qwentts_client=qwentts_client,
            whisper_transport=whisper_transport,
            voice_turn_transport=voice_turn_transport,
            qwentts_transport=qwentts_transport,
            on_turn_metrics=on_turn_metrics,
            env=env,
        )
    )
    queue = audio_queue if audio_queue is not None else InMemoryAudioQueue()
    if "cascade_languages" not in controller_kwargs:
        controller_kwargs["cascade_languages"] = cfg.cascade_languages
    try:
        return VoiceController(
            cascade,
            queue,
            interlocutor,
            interlocutor_languages=interlocutor_languages,
            owns_cascade=owns_cascade,
            **controller_kwargs,
        )
    except Exception:
        if owns_cascade:
            cascade.close()
        raise


if __name__ == "__main__":
    raise SystemExit(wav_harness_main())
