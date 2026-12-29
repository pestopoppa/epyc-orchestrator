# SPDX-License-Identifier: Apache-2.0
"""Compact desktop and Android actions and a private desktop framebuffer replay.

Frames are [cx,y] (left click), [bx,y] (middle click), [rx,y] (right click),
[mx,y] (move), [t"text"], [k"combo"], and [wms]. Strings use JSON escaping.
"""

from __future__ import annotations

import codecs
import json
import os
import re
import select
import shutil
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator, Sized
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from hashlib import blake2b

_MAX_FRAME = 65536
_BUTTONS = {"c": "left", "b": "middle", "r": "right"}
_UINT = re.compile(r"(?:0|[1-9][0-9]{0,9})")
_KEY = re.compile(r"[a-zA-Z0-9_-]+(?:\+[a-zA-Z0-9_-]+)*")


class RilParseError(ValueError):
    """The stream contains an incomplete, malformed, or inadmissible action."""


@dataclass(frozen=True)
class RilAction:
    kind: str
    x: int | None = None
    y: int | None = None
    button: str | None = None
    text: str | None = None
    combo: str | None = None
    ms: int | None = None


def _validate_limits(width: int, height: int, max_wait_ms: int) -> None:
    if (
        any(type(n) is not int or not 1 <= n <= 10**10 for n in (width, height))
        or type(max_wait_ms) is not int
        or not 0 <= max_wait_ms < 10**10
    ):
        raise ValueError("Invalid RIL bounds")


def _uint(value: str) -> int:
    if not _UINT.fullmatch(value):
        raise RilParseError("Expected an unsigned decimal integer")
    return int(value)


def _parse(frame: str, width: int, height: int, max_wait_ms: int) -> RilAction:
    opcode, payload = frame[:1], frame[1:]
    if opcode in _BUTTONS or opcode == "m":
        args = payload.split(",")
        if len(args) != 2:
            raise RilParseError("Invalid pointer arguments")
        x, y = map(_uint, args)
        if not (x < width and y < height):
            raise RilParseError("Pointer outside framebuffer")
        if opcode == "m":
            return RilAction("move", x=x, y=y)
        return RilAction("click", x=x, y=y, button=_BUTTONS[opcode])
    if opcode == "w":
        ms = _uint(payload)
        if ms > max_wait_ms:
            raise RilParseError("Wait exceeds limit")
        return RilAction("wait", ms=ms)
    if opcode in ("t", "k") and payload.startswith('"'):
        try:
            value = json.loads(payload)
            value.encode("utf-8")
        except (ValueError, UnicodeError) as exc:
            raise RilParseError("Invalid JSON string") from exc
        if not payload.endswith('"'):
            raise RilParseError("Unexpected content after string")
        if opcode == "t":
            return RilAction("type", text=value)
        if len(value) <= 128 and _KEY.fullmatch(value):
            return RilAction("key", combo=value)
    raise RilParseError("Invalid action or arguments")


def encode_ril(
    action: RilAction, *, width: int = 1920, height: int = 1080, max_wait_ms: int = 10000
) -> str:
    """Serialize a validated action. Omitted click buttons default to left."""
    _validate_limits(width, height, max_wait_ms)
    expected = action
    opcode = {"move": "m", "wait": "w", "type": "t", "key": "k"}.get(action.kind)
    if action.kind in ("click", "move"):
        if type(action.x) is not int or type(action.y) is not int:
            raise RilParseError("Expected integer coordinates")
        if not (0 <= action.x < width and 0 <= action.y < height):
            raise RilParseError("Pointer outside framebuffer")
        payload = f"{action.x},{action.y}"
        if action.kind == "click":
            if action.button is None:
                expected = replace(action, button="left")
            opcode = next(
                (code for code, button in _BUTTONS.items() if button == expected.button), None
            )
            if opcode is None:
                raise RilParseError("Unknown mouse button")
    elif action.kind == "wait" and type(action.ms) is int:
        if not 0 <= action.ms <= max_wait_ms:
            raise RilParseError("Wait outside bounds")
        payload = str(action.ms)
    elif action.kind == "type" and isinstance(action.text, str):
        payload = json.dumps(action.text, ensure_ascii=False)
    elif action.kind == "key" and isinstance(action.combo, str):
        payload = json.dumps(action.combo, ensure_ascii=False)
    else:
        raise RilParseError("Invalid action or arguments")
    frame = f"{opcode}{payload}"
    if len(frame) > _MAX_FRAME or _parse(frame, width, height, max_wait_ms) != expected:
        raise RilParseError("Unexpected action fields or oversized frame")
    return f"[{frame}]"


class RilStreamParser:
    """Consume each feed iterator before feeding again or calling finish.

    A malformed suffix poisons the parser. Earlier yielded frames stay valid.
    Text streams and UTF-8 byte streams are both accepted.
    """

    def __init__(self, *, width: int = 1920, height: int = 1080, max_wait_ms: int = 10000) -> None:
        _validate_limits(width, height, max_wait_ms)
        self._limits = width, height, max_wait_ms
        self._frame: list[str] | None = None
        self._quoted = False
        self._escaped = False
        self._closed = False
        self._chunk_type: type | None = None
        self._decoder = codecs.getincrementaldecoder("utf-8")()

    def feed(self, chunk: str | bytes) -> Iterator[RilAction]:
        if self._closed:
            raise RilParseError("Parser is closed")
        try:
            if not isinstance(chunk, (str, bytes)):
                raise RilParseError("Expected text or UTF-8 bytes")
            if not chunk:
                return
            if self._chunk_type is not None and type(chunk) is not self._chunk_type:
                raise RilParseError("Cannot mix text and byte chunks")
            self._chunk_type = type(chunk)
            # Decode one character at a time so a bad suffix cannot hide an
            # already complete frame in the same chunk.
            characters = (
                (self._decoder.decode(bytes((byte,))) for byte in chunk)
                if isinstance(chunk, bytes)
                else iter(chunk)
            )
            for char in characters:
                if not char:
                    continue
                if self._frame is None:
                    if char == "[":
                        self._frame = []
                    elif char not in " \t\r\n":
                        raise RilParseError("Expected a frame opener")
                    continue
                if not self._quoted and char == "]":
                    action = _parse("".join(self._frame), *self._limits)
                    self._frame = None
                    yield action
                    continue
                if len(self._frame) >= _MAX_FRAME or (not self._quoted and char == "["):
                    raise RilParseError("Invalid frame boundary or oversized frame")
                self._frame.append(char)
                if self._escaped:
                    self._escaped = False
                elif self._quoted and char == "\\":
                    self._escaped = True
                elif char == '"':
                    self._quoted = not self._quoted
        except UnicodeError as exc:
            self._closed = True
            raise RilParseError("Invalid UTF-8") from exc
        except RilParseError:
            self._closed = True
            raise

    def finish(self) -> None:
        if self._closed:
            raise RilParseError("Parser is closed")
        self._closed = True
        if self._frame is not None or self._decoder.getstate()[0]:
            raise RilParseError("Truncated RIL stream")


class DesktopLoopStateWrapper:
    """Track action timing and gate packed frames against the last emitted frame.

    The delta threshold is the fraction of pixels with any changed channel.
    Supply a monotonic seconds clock to make replay timing deterministic.
    """

    def __init__(
        self,
        *,
        idle_heartbeat_ms: int = 1000,
        pixel_delta_threshold: float = 0.0,
        channels: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            idle_heartbeat_ms <= 0
            or not 0 <= pixel_delta_threshold <= 1
            or type(channels) is not int
            or channels < 1
        ):
            raise ValueError("Invalid idle gating configuration")
        self.idle_heartbeat_ms = idle_heartbeat_ms
        self.pixel_delta_threshold = pixel_delta_threshold
        self.channels = channels
        self._clock = clock
        self._last_action = clock()
        self._last_frame: bytes | None = None
        self._last_hash: bytes | None = None
        self._last_emitted = self._last_action

    def record_action(self) -> None:
        self._last_action = self._clock()

    @property
    def elapsed_ms_since_last_action(self) -> int:
        return max(0, round((self._clock() - self._last_action) * 1000))

    def prompt_metadata(self) -> str:
        return f"elapsed_ms_since_last_action: {self.elapsed_ms_since_last_action}"

    def should_emit_frame(self, frame: bytes) -> bool:
        if not frame or len(frame) % self.channels:
            raise ValueError("Expected nonempty packed pixels")
        frame = bytes(frame)
        digest = blake2b(frame, digest_size=16).digest()
        now = self._clock()
        previous = self._last_frame
        emit = (
            previous is None
            or len(frame) != len(previous)
            or now >= self._last_emitted + self.idle_heartbeat_ms / 1000
        )
        if not emit and digest != self._last_hash:
            channels = self.channels
            changed = sum(
                frame[i : i + channels] != previous[i : i + channels]
                for i in range(0, len(frame), channels)
            )
            emit = changed > self.pixel_delta_threshold * (len(frame) // channels)
        if emit:
            self._last_frame, self._last_hash, self._last_emitted = frame, digest, now
        return emit


@dataclass(frozen=True)
class DryRunResult:
    backend: str
    actions: tuple[RilAction, ...]
    pointer: tuple[int, int]
    clicks: tuple[tuple[int, int, str], ...]
    typed_text: str
    key_combos: tuple[str, ...]
    elapsed_ms: int
    framebuffer_hash: str


@contextmanager
def _private_canvas(
    executable: str, width: int, height: int
) -> Iterator[Callable[[tuple[int, int], str, bool], None]]:
    import tkinter
    from tempfile import TemporaryFile

    with TemporaryFile() as errors:
        # Use a pipe for readiness and let the server choose an unused display.
        read_fd, write_fd = os.pipe()
        try:
            with subprocess.Popen(
                [
                    executable,
                    "-displayfd",
                    str(write_fd),
                    "-nolisten",
                    "tcp",
                    "-screen",
                    "0",
                    f"{width}x{height}x24",
                ],
                pass_fds=(write_fd,),
                stdout=subprocess.DEVNULL,
                stderr=errors,
            ) as process:
                os.close(write_fd)
                write_fd = None
                try:
                    if not select.select([read_fd], [], [], 5)[0]:
                        raise RuntimeError("Xvfb did not become ready")
                    number = os.read(read_fd, 32).strip()
                    if not number.isdigit():
                        errors.seek(0)
                        detail = errors.read(4096).decode(errors="replace").strip()
                        raise RuntimeError(f"Xvfb failed to open a display: {detail}")
                    root = tkinter.Tk(screenName=f":{number.decode('ascii')}")
                    try:
                        root.overrideredirect(True)
                        root.geometry(f"{width}x{height}+0+0")
                        canvas = tkinter.Canvas(root, highlightthickness=0, background="black")
                        canvas.pack(fill="both", expand=True)
                        cursor = canvas.create_rectangle(0, 0, 4, 4, fill="lime")
                        label = canvas.create_text(0, 0, anchor="nw", fill="white")

                        def render(pointer: tuple[int, int], status: str, clicked: bool) -> None:
                            x, y = pointer
                            if clicked:
                                canvas.create_rectangle(x, y, x + 1, y + 1, outline="gray")
                                canvas.tag_raise(cursor)
                                canvas.tag_raise(label)
                            canvas.coords(cursor, x, y, x + 4, y + 4)
                            canvas.itemconfigure(label, text=status)
                            root.update()

                        yield render
                    finally:
                        root.destroy()
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
        finally:
            os.close(read_fd)
            if write_fd is not None:
                os.close(write_fd)


def run_xvfb_dry_run(
    scripted_replies: str | bytes | Iterable[str | bytes],
    *,
    width: int = 1920,
    height: int = 1080,
    max_wait_ms: int = 10000,
    use_xvfb: bool = True,
) -> DryRunResult:
    """Replay a fully validated script in a mock or render it on private Xvfb.

    Clicks and key combos are recorded as fixture events. Waits advance the
    virtual clock, and the harness never injects host input.
    """
    parser = RilStreamParser(width=width, height=height, max_wait_ms=max_wait_ms)
    if width > 4096 or height > 4096:
        raise ValueError("Dry-run framebuffer dimensions must be at most 4096 pixels")
    chunks = (scripted_replies,) if isinstance(scripted_replies, (str, bytes)) else scripted_replies
    actions = tuple(action for chunk in chunks for action in parser.feed(chunk))
    parser.finish()

    xvfb = shutil.which("Xvfb") if use_xvfb else None
    pointer = (0, 0)
    clicks = []
    typed = []
    keys = []
    elapsed_ms = 0
    framebuffer = bytearray(width * height)
    with _private_canvas(xvfb, width, height) if xvfb else nullcontext() as render:
        for action in actions:
            if action.kind in ("click", "move"):
                pointer = (action.x, action.y)
                if action.kind == "click":
                    clicks.append((*pointer, action.button))
                    framebuffer[action.y * width + action.x] = 128
            elif action.kind == "type":
                typed.append(action.text)
            elif action.kind == "key":
                keys.append(action.combo)
            elif action.kind == "wait":
                elapsed_ms += action.ms
            if render is not None:
                status = f"{''.join(typed)}\n{action.kind} {action.combo or ''}"
                render(pointer, status, action.kind == "click")
    x, y = pointer
    framebuffer[y * width + x] = 255
    return DryRunResult(
        "xvfb" if xvfb else "mock",
        actions,
        pointer,
        tuple(clicks),
        "".join(typed),
        tuple(keys),
        elapsed_ms,
        blake2b(framebuffer, digest_size=16).hexdigest(),
    )


@dataclass(frozen=True)
class RilTokenSavings:
    ril_counts: tuple[int, ...]
    json_counts: tuple[int, ...]

    @property
    def savings_percent(self) -> float:
        return 100 * (1 - sum(self.ril_counts) / sum(self.json_counts))


def measure_ril_vs_json_token_savings(
    actions: Iterable[RilAction],
    *,
    tokenize: Callable[[str], Sized],
    width: int = 1920,
    height: int = 1080,
    max_wait_ms: int = 10000,
) -> RilTokenSavings:
    """Count complete standalone replies without prompt or special tokens.

    The JSON baseline uses a desktop tool-call envelope with named parameters.
    Supply a model tokenizer configured with special tokens disabled.
    """
    ril_counts = []
    json_counts = []
    for action in actions:
        ril = encode_ril(action, width=width, height=height, max_wait_ms=max_wait_ms)
        params = {
            name: value
            for name in ("x", "y", "button", "text", "combo", "ms")
            if (value := getattr(action, name)) is not None
        }
        if action.kind == "click":
            params.setdefault("button", "left")
        verbose = json.dumps(
            {
                "tool_call": {
                    "type": "function",
                    "function": {
                        "name": "desktop_control",
                        "arguments": {"action": action.kind, "parameters": params},
                    },
                }
            },
            ensure_ascii=False,
        )
        ril_counts.append(len(tokenize(ril)))
        json_counts.append(len(tokenize(verbose)))
    if not ril_counts or min(min(ril_counts), min(json_counts)) <= 0:
        raise ValueError("Expected actions and nonempty tokenizer outputs")
    return RilTokenSavings(tuple(ril_counts), tuple(json_counts))


ANDROID_RIL_MAX_COORDINATE = 65535
ANDROID_RIL_MAX_NODE_ID = 2**63 - 1
ANDROID_RIL_MAX_TEXT = 4096
ANDROID_RIL_MAX_APP = 255

_ANDROID_RIL_SCHEMAS = {
    "tap": ("at", ("x", "y")),
    "long_press": ("al", ("x", "y", "duration_ms")),
    "swipe": ("as", ("x1", "y1", "x2", "y2", "duration_ms")),
    "set_text": ("ax", ("node_id", "text")),
    "back": ("ab", ()),
    "home": ("ah", ()),
    "recents": ("ar", ()),
    "open_app": ("ao", ("package_or_name",)),
}
_ANDROID_RIL_OPCODES = {
    opcode: (kind, fields) for kind, (opcode, fields) in _ANDROID_RIL_SCHEMAS.items()
}


def tap(x: int, y: int) -> dict:
    return {"kind": "tap", "x": x, "y": y}


def long_press(x: int, y: int, duration_ms: int = 600) -> dict:
    return {"kind": "long_press", "x": x, "y": y, "duration_ms": duration_ms}


def swipe(x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> dict:
    return {
        "kind": "swipe",
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "duration_ms": duration_ms,
    }


def set_text(node_id: int | str, text: str) -> dict:
    return {"kind": "set_text", "node_id": node_id, "text": text}


def back() -> dict:
    return {"kind": "back"}


def home() -> dict:
    return {"kind": "home"}


def recents() -> dict:
    return {"kind": "recents"}


def open_app(package_or_name: str) -> dict:
    return {"kind": "open_app", "package_or_name": package_or_name}


def _validate_android_ril_arg(field: str, value: object) -> None:
    if field == "duration_ms":
        valid = type(value) is int and 1 <= value <= 10000
    elif field == "node_id" and type(value) is int:
        valid = 0 <= value <= ANDROID_RIL_MAX_NODE_ID
    elif field in {"node_id", "package_or_name"}:
        valid = (
            type(value) is str
            and len(value) <= ANDROID_RIL_MAX_APP
            and bool(value.strip())
            and not re.search(r"[\x00-\x1f\x7f-\x9f]", value)
        )
    elif field == "text":
        valid = type(value) is str and len(value) <= ANDROID_RIL_MAX_TEXT
    else:
        valid = type(value) is int and 0 <= value <= ANDROID_RIL_MAX_COORDINATE
    if not valid:
        raise RilParseError(f"Invalid Android RIL {field}")
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeError as exc:
            raise RilParseError(f"Invalid Unicode in Android RIL {field}") from exc


def encode_android_ril_action(action: dict) -> str:
    """Encode a single mobile frame such as [at12,34] with JSON-escaped arguments."""
    kind = action.get("kind") if isinstance(action, dict) else None
    if not isinstance(kind, str) or kind not in _ANDROID_RIL_SCHEMAS:
        raise RilParseError("Unknown Android RIL action")
    opcode, fields = _ANDROID_RIL_SCHEMAS[kind]
    if action.keys() != {"kind", *fields}:
        raise RilParseError("Unexpected or missing Android RIL action fields")
    for field in fields:
        _validate_android_ril_arg(field, action[field])
    if kind == "swipe" and (action["x1"], action["y1"]) == (action["x2"], action["y2"]):
        raise RilParseError("Android RIL swipe needs distinct endpoints")
    payload = ",".join(json.dumps(action[field], ensure_ascii=False) for field in fields)
    return f"[{opcode}{payload}]"


def decode_android_ril_action(token: str) -> dict:
    """Decode one canonical mobile frame and enforce the action schema and limits."""
    if (
        not isinstance(token, str)
        or not 4 <= len(token) <= _MAX_FRAME
        or token[0] != "["
        or token[-1] != "]"
        or token[1:3] not in _ANDROID_RIL_OPCODES
    ):
        raise RilParseError("Invalid Android RIL frame")
    kind, fields = _ANDROID_RIL_OPCODES[token[1:3]]
    try:
        values = json.loads(f"[{token[3:-1]}]")
    except (ValueError, RecursionError) as exc:
        raise RilParseError("Malformed Android RIL arguments") from exc
    if len(values) != len(fields):
        raise RilParseError("Incorrect number of Android RIL arguments")
    action = {"kind": kind, **dict(zip(fields, values, strict=True))}
    if encode_android_ril_action(action) != token:
        raise RilParseError("Noncanonical Android RIL frame")
    return action
