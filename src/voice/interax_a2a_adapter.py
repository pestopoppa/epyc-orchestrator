"""Offline-testable Interax work-session boundary and local speech contracts."""

from __future__ import annotations

import base64
import binascii
import io
import json
import wave
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from typing import Annotated, Literal, Protocol
from uuid import uuid4

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from src.voice.http_clients import (
    QwenTtsHttpSynthesizer,
    WhisperHttpTranscriber,
    _PcmHttpSynthesizer,
)
from src.voice.tinyasr_adapter import TinyASRPinConfig, TinyASRTranscriber

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
HttpURL = Annotated[str, StringConstraints(pattern=r"^https?://[^\s]+$")]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class AgentInterface(WireModel):
    url: HttpURL
    protocolBinding: Literal["JSONRPC"]
    protocolVersion: Literal["1.0"]


class AgentCapabilities(WireModel):
    streaming: Literal[True] = True
    pushNotifications: Literal[False] = False
    extendedAgentCard: Literal[False] = False


class AgentSkill(WireModel):
    id: NonEmpty
    name: NonEmpty
    description: NonEmpty
    tags: Annotated[list[NonEmpty], Field(min_length=1)]
    examples: list[NonEmpty] | None = None
    inputModes: list[NonEmpty] | None = None
    outputModes: list[NonEmpty] | None = None


class AgentCard(WireModel):
    name: NonEmpty
    description: NonEmpty
    version: NonEmpty
    supportedInterfaces: Annotated[list[AgentInterface], Field(min_length=1)]
    capabilities: AgentCapabilities
    defaultInputModes: Annotated[list[NonEmpty], Field(min_length=1)]
    defaultOutputModes: Annotated[list[NonEmpty], Field(min_length=1)]
    skills: Annotated[list[AgentSkill], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_skills(self) -> AgentCard:
        if len({skill.id for skill in self.skills}) != len(self.skills):
            raise ValueError("agent skill IDs must be unique")
        return self


def work_agent_card(url: str) -> AgentCard:
    return AgentCard(
        name="Interax work sessions",
        description="Route text and structured queries to a work session.",
        version="1.0.0",
        supportedInterfaces=[
            AgentInterface(url=url, protocolBinding="JSONRPC", protocolVersion="1.0")
        ],
        capabilities=AgentCapabilities(),
        defaultInputModes=["text/plain", "application/json"],
        defaultOutputModes=["text/plain", "application/json", "application/octet-stream"],
        skills=[
            AgentSkill(id="work", name="Work", description="Handle work queries", tags=["work"])
        ],
    )


class Part(WireModel):
    text: str | None = None
    data: dict[str, JsonValue] | None = None
    raw: NonEmpty | None = None
    url: NonEmpty | None = None
    mediaType: NonEmpty | None = None
    filename: NonEmpty | None = None
    metadata: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def check_content(self) -> Part:
        if sum(value is not None for value in (self.text, self.data, self.raw, self.url)) != 1:
            raise ValueError("a part requires exactly one of text, data, raw or url")
        if self.raw is not None:
            _decode_base64(self.raw)
        return self


def _decode_base64(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64 content") from exc


class WorkQuery(WireModel):
    query: Annotated[str, StringConstraints(min_length=1, max_length=20_000, strip_whitespace=True)]
    skill_hint: NonEmpty | None = None


class WorkMessage(WireModel):
    messageId: NonEmpty
    role: Literal["ROLE_USER"]
    parts: Annotated[list[Part], Field(min_length=1)]
    contextId: NonEmpty | None = None
    taskId: NonEmpty | None = None

    def work_query(self) -> WorkQuery:
        if len(self.parts) == 1 and self.parts[0].data is not None:
            return WorkQuery.model_validate(self.parts[0].data)
        if all(part.text is not None for part in self.parts):
            return WorkQuery(query="".join(part.text or "" for part in self.parts))
        raise ValueError("send text parts or one structured query part")


class TaskState(StrEnum):
    SUBMITTED = "TASK_STATE_SUBMITTED"
    WORKING = "TASK_STATE_WORKING"
    INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"
    AUTH_REQUIRED = "TASK_STATE_AUTH_REQUIRED"
    COMPLETED = "TASK_STATE_COMPLETED"
    FAILED = "TASK_STATE_FAILED"
    CANCELED = "TASK_STATE_CANCELED"
    REJECTED = "TASK_STATE_REJECTED"


TERMINAL_STATES = frozenset(
    {TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELED, TaskState.REJECTED}
)


class Artifact(WireModel):
    artifactId: NonEmpty
    name: NonEmpty | None = None
    description: NonEmpty | None = None
    parts: Annotated[list[Part], Field(min_length=1)]
    metadata: dict[str, JsonValue] | None = None


class TaskStatus(WireModel):
    state: TaskState = Field(strict=False)


class TaskSnapshot(WireModel):
    id: NonEmpty
    contextId: NonEmpty
    status: TaskStatus
    artifacts: list[Artifact]

    @model_validator(mode="after")
    def unique_artifacts(self) -> TaskSnapshot:
        if len({artifact.artifactId for artifact in self.artifacts}) != len(self.artifacts):
            raise ValueError("snapshot artifact IDs must be unique")
        return self


class SnapshotEvent(WireModel):
    task: TaskSnapshot


class SnapshotResponse(WireModel):
    jsonrpc: Literal["2.0"]
    id: str | int
    result: SnapshotEvent


def snapshot_frame(task: TaskSnapshot, revision: int, *, request_id: str | int = 1) -> str:
    if type(revision) is not int or revision < 1:
        raise ValueError("snapshot revision must be a positive integer")
    response = SnapshotResponse(jsonrpc="2.0", id=request_id, result=SnapshotEvent(task=task))
    return f"id: {revision}\ndata: {response.model_dump_json(exclude_none=True)}\n\n"


class A2AInspectorValidator:
    """Offline checks for the Apache-2.0 A2A Inspector scenarios in the intake brief.

    Accepts raw captures of this adapter's documented JSON-RPC binding and baseline
    SSE frames. The Inspector executable is independent of these local checks.
    """

    @staticmethod
    def validate_card(card: Mapping[str, object]) -> AgentCard:
        return AgentCard.model_validate(card)

    @staticmethod
    def validate_task(task: Mapping[str, object]) -> TaskSnapshot:
        return TaskSnapshot.model_validate(task)

    @staticmethod
    def validate_reconnect(
        frame: str, *, expected: TaskSnapshot, revision: int, request_id: str | int = 1
    ) -> TaskSnapshot:
        lines = frame.split("\n")
        if len(lines) != 4 or lines[2:] != ["", ""] or lines[0] != f"id: {revision}":
            raise ValueError("expected one complete SSE frame at the current revision")
        if not lines[1].startswith("data: "):
            raise ValueError("missing SSE snapshot data")
        response = SnapshotResponse.model_validate_json(lines[1][6:])
        if response.id != request_id or response.result.task != expected:
            raise ValueError("reconnect must include the complete current task and artifacts")
        return response.result.task


@dataclass(frozen=True)
class WorkSession:
    context_id: str
    session_id: str


@dataclass(frozen=True)
class WorkAdmission:
    session: WorkSession
    task: TaskSnapshot
    query: WorkQuery
    duplicate: bool = False


class WorkSessionAdapter:
    """Map one active task per context. The caller owns execution and durable storage."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._sessions: dict[str, WorkSession] = {}
        self._active: dict[str, str] = {}
        self._tasks: dict[str, tuple[int, TaskSnapshot]] = {}
        self._receipts: dict[str, tuple[str, WorkAdmission]] = {}

    def send_message(self, message: WorkMessage) -> WorkAdmission:
        query = message.work_query()
        receipt_key = json.dumps(message.model_dump(mode="json"), sort_keys=True)
        with self._lock:
            receipt = self._receipts.get(message.messageId)
            if receipt is not None:
                saved_message, admission = receipt
                if saved_message != receipt_key:
                    raise ValueError("messageId was already used with different content")
                return WorkAdmission(
                    admission.session, admission.task.model_copy(deep=True), admission.query, True
                )

            if message.taskId is not None:
                _, task = self._tasks[message.taskId]
                if message.contextId is not None and message.contextId != task.contextId:
                    raise ValueError("task does not belong to context")
                if task.status.state in TERMINAL_STATES:
                    raise ValueError("terminal task cannot be reopened")
                session = self._sessions[task.contextId]
            else:
                if message.contextId is None:
                    session = WorkSession(uuid4().hex, uuid4().hex)
                    self._sessions[session.context_id] = session
                else:
                    session = self._sessions[message.contextId]
                task_id = self._active.get(session.context_id)
                if task_id is None:
                    task = TaskSnapshot(
                        id=uuid4().hex,
                        contextId=session.context_id,
                        status=TaskStatus(state=TaskState.SUBMITTED),
                        artifacts=[],
                    )
                    self._active[session.context_id] = task.id
                    self._tasks[task.id] = (1, task)
                else:
                    _, task = self._tasks[task_id]

            self._receipts[message.messageId] = (receipt_key, WorkAdmission(session, task, query))
            return WorkAdmission(session, task.model_copy(deep=True), query)

    def get_task(self, task_id: str) -> TaskSnapshot:
        with self._lock:
            return self._tasks[task_id][1].model_copy(deep=True)

    def update_task(
        self, task_id: str, state: TaskState, *, artifact: Artifact | None = None
    ) -> TaskSnapshot:
        with self._lock:
            revision, previous = self._tasks[task_id]
            if previous.status.state in TERMINAL_STATES:
                if state == previous.status.state == TaskState.CANCELED and artifact is None:
                    return previous.model_copy(deep=True)
                raise ValueError("terminal task cannot be updated")
            artifacts = {item.artifactId: item for item in previous.artifacts}
            if artifact is not None:
                artifacts[artifact.artifactId] = artifact.model_copy(deep=True)
            task = TaskSnapshot(
                id=task_id,
                contextId=previous.contextId,
                status=TaskStatus(state=state),
                artifacts=list(artifacts.values()),
            )
            self._tasks[task_id] = (revision + 1, task)
            if state in TERMINAL_STATES:
                del self._active[task.contextId]
            return task.model_copy(deep=True)

    def cancel_task(self, task_id: str) -> TaskSnapshot:
        return self.update_task(task_id, TaskState.CANCELED)

    def reconnect(
        self, task_id: str, *, last_event_id: str | None = None, request_id: str | int = 1
    ) -> str:
        """Always replay the current baseline, including when the cursor is current."""
        with self._lock:
            revision, task = self._tasks[task_id]
        return snapshot_frame(task, revision, request_id=request_id)


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, *, language: str | None = None) -> str: ...


def check_asr(transcriber: Transcriber) -> None:
    """Send 250 ms of silent mono 16 kHz PCM16 WAV through the selected adapter."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(8_000))
    if not isinstance(transcriber.transcribe(buffer.getvalue()), str):
        raise ValueError("ASR preflight did not return text")


class _KokoroSynthesizer(_PcmHttpSynthesizer):
    _service_name = "Kokoro"

    def _speech_payload(self, text: str, language: str | None) -> dict[str, str]:
        return {"model": "kokoro", **super()._speech_payload(text, language)}


def decline_weight_load(source: str) -> None:
    raise ValueError(
        f"{source!r}: weight loading declined (including NVIDIA SGLang-Omni and VoxTurn)"
    )


class LocalModelSwapConfig(WireModel):
    llm_provider: Literal["llama-server"] = "llama-server"
    llm_base_url: HttpURL
    llm_model: NonEmpty
    asr_provider: Literal["whisper.cpp", "tinyasr"]
    asr_base_url: HttpURL | None = None
    tts_provider: Literal["qwentts.cpp", "kokoro"]
    tts_base_url: HttpURL
    tts_voice: NonEmpty | None = None

    @model_validator(mode="after")
    def check_bindings(self) -> LocalModelSwapConfig:
        if (self.asr_provider == "whisper.cpp") != (self.asr_base_url is not None):
            raise ValueError("whisper.cpp requires an ASR URL and TinyASR uses an in-process pin")
        if self.tts_provider == "kokoro" and self.tts_voice is None:
            raise ValueError("Kokoro requires a configured voice")
        if not self.llm_base_url.rstrip("/").endswith("/v1"):
            raise ValueError("llama-server base URL must end in /v1")
        return self

    @property
    def chat_completions_url(self) -> str:
        return self.llm_base_url.rstrip("/") + "/chat/completions"

    def stream_chat(
        self, client: httpx.Client, request: Mapping[str, JsonValue]
    ) -> AbstractContextManager[httpx.Response]:
        """Open an OpenAI-compatible stream, preserving messages and tool options."""
        return client.stream(
            "POST",
            self.chat_completions_url,
            json={**request, "model": self.llm_model, "stream": True},
        )

    def bind_asr(
        self, client: httpx.Client, *, tinyasr_pin: TinyASRPinConfig | None = None
    ) -> WhisperHttpTranscriber | TinyASRTranscriber:
        if self.asr_base_url is not None:
            if tinyasr_pin is not None:
                raise ValueError("TinyASR pin supplied for whisper.cpp")
            return WhisperHttpTranscriber(client, base_url=self.asr_base_url)
        if tinyasr_pin is None:
            raise ValueError("TinyASR requires an explicit local pin")
        return TinyASRTranscriber(tinyasr_pin)

    def bind_tts(self, client: httpx.Client) -> QwenTtsHttpSynthesizer | _KokoroSynthesizer:
        synthesizer = (
            QwenTtsHttpSynthesizer if self.tts_provider == "qwentts.cpp" else _KokoroSynthesizer
        )
        return synthesizer(client, base_url=self.tts_base_url, voice=self.tts_voice)


class TurnWindow(WireModel):
    pcm16_base64: Annotated[str, StringConstraints(min_length=4, max_length=341_336)]
    speaker: Literal["user", "agent"]
    transcript: Annotated[str, StringConstraints(max_length=20_000)] | None = None

    @model_validator(mode="after")
    def validate_pcm(self) -> TurnWindow:
        pcm = _decode_base64(self.pcm16_base64)
        if not pcm or len(pcm) % 2 or len(pcm) > 8 * 16_000 * 2:
            raise ValueError("expected up to eight seconds of mono 16 kHz PCM16")
        return self


class TurnShadowRequest(WireModel):
    detector: Literal["smartturn", "voxturn"]
    windows: Annotated[list[TurnWindow], Field(min_length=1, max_length=4)]


class TurnShadowResponse(WireModel):
    detector: Literal["smartturn", "voxturn"]
    evaluated: Literal[False] = False
    window_count: Annotated[int, Field(ge=1, le=4)]


TURN_SHADOW_PATH = "/v1/turn"


def turn_shadow(payload: Mapping[str, object]) -> TurnShadowResponse:
    request = TurnShadowRequest.model_validate(payload)
    return TurnShadowResponse(detector=request.detector, window_count=len(request.windows))


class RetentionStore(StrEnum):
    AUDIO = "audio"
    TRANSCRIPTS = "transcripts"
    RECEIPTS = "receipts"
    SESSION_SNAPSHOTS = "session_snapshots"


class StoreRetention(WireModel):
    ttl_seconds: Annotated[int, Field(ge=0, le=2**63 - 1)] = 0
    max_bytes: Annotated[int, Field(ge=0, le=2**63 - 1)] = 0


class RetentionPolicyConfig(WireModel):
    """Persistence requires operator opt-in and explicit bounds for every store."""

    recording_enabled: bool = False
    audio: StoreRetention = Field(default_factory=StoreRetention)
    transcripts: StoreRetention = Field(default_factory=StoreRetention)
    receipts: StoreRetention = Field(default_factory=StoreRetention)
    session_snapshots: StoreRetention = Field(default_factory=StoreRetention)

    @model_validator(mode="after")
    def check_caps(self) -> RetentionPolicyConfig:
        if self.recording_enabled and any(
            not (getattr(self, store).ttl_seconds and getattr(self, store).max_bytes)
            for store in RetentionStore
        ):
            raise ValueError("recording requires positive TTL and byte caps for every store")
        return self

    def permits(self, store: RetentionStore, *, age_seconds: int, total_bytes: int) -> bool:
        """Check candidate age and projected total store bytes before persisting."""
        if not self.recording_enabled or not isinstance(store, RetentionStore):
            return False
        cap = getattr(self, store)
        return (
            type(age_seconds) is int
            and type(total_bytes) is int
            and 0 <= age_seconds < cap.ttl_seconds
            and 0 <= total_bytes <= cap.max_bytes
        )
