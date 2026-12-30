"""Unified Linux CUA / T3 sandbox harness adapter (fail-closed, offline).

Pure-Python contract layer: never touches a live display, Wayland, D-Bus or GPU.
Real AT-SPI backends are injected as callables by the caller.

Permanent firewalls: no run_shell/js/eval tools, no plaintext http:// MCP
endpoints, no Skypro concealment drivers, no CAPTCHA solving (2captcha etc.).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

FORBIDDEN_TOOL_NAMES: frozenset[str] = frozenset({"run_shell", "js", "eval", "exec", "shell"})
_FORBIDDEN_FRAGMENTS: tuple[str, ...] = ("skypro", "2captcha", "anticaptcha", "capsolver")
_CAPTCHA_MARKERS = re.compile(
    r"captcha|recaptcha|hcaptcha|turnstile|are you a robot|verify you are human|cf-challenge",
    re.IGNORECASE,
)
CAPTCHA_SOLVER_ENABLED = False  # permanently disabled (D3)
TWOCAPTCHA_ENABLED = False


class ForbiddenCuaToolError(ValueError):
    """Forbidden tool, driver, or plaintext endpoint (fail-closed)."""


class CaptchaChallengeRefusedError(RuntimeError):
    """A CAPTCHA / anti-bot challenge was seen; solving is permanently refused."""


class StaleScreenGenerationError(RuntimeError):
    """Approval bound to an older screen generation / frame."""


class SeatApprovalError(RuntimeError):
    """Reconnect envelope or seat approval failed verification."""


def validate_cua_tool_call(tool_name: str, server_name: str = "", endpoint: str = "") -> None:
    """Raise ForbiddenCuaToolError for forbidden shell/js/Skypro/captcha/http usage."""
    low = (tool_name or "").strip().lower()
    if low in FORBIDDEN_TOOL_NAMES:
        raise ForbiddenCuaToolError(f"forbidden CUA tool {tool_name!r}")
    for text in (low, (server_name or "").lower(), (endpoint or "").lower()):
        for frag in _FORBIDDEN_FRAGMENTS:
            if frag in text:
                raise ForbiddenCuaToolError(f"forbidden CUA driver/solver {frag!r}")
        if "captcha" in text:
            raise ForbiddenCuaToolError("CAPTCHA tooling is permanently refused")
    if endpoint:
        validate_endpoint(endpoint)


def validate_endpoint(endpoint: str) -> None:
    if endpoint.strip().lower().startswith("http://"):
        raise ForbiddenCuaToolError("plaintext http:// MCP endpoint refused")


def find_plaintext_http(values: Iterable[str]) -> str | None:
    for value in values:
        if isinstance(value, str) and "http://" in value.lower():
            return value
    return None


def detect_and_refuse_challenge(content: str) -> None:
    """Fail closed if page/accessibility text looks like a CAPTCHA challenge."""
    if _CAPTCHA_MARKERS.search(content or ""):
        raise CaptchaChallengeRefusedError("CAPTCHA/anti-bot challenge refused; no solver exists")


@dataclass(frozen=True)
class EphemeralLinuxWorkspaceSpec:
    """Ephemeral isolated Wayland / D-Bus / overlay sandbox description."""

    workspace_id: str
    wayland_socket: str = "wayland-ufh-private"
    dbus_address: str = "unix:path=/run/ufh/private-bus"
    overlay_upper: str = "/run/ufh/overlay-upper"
    task_home: str = "/run/ufh/task-home"
    mcp_endpoints: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.workspace_id:
            raise ValueError("workspace_id required")
        for ep in self.mcp_endpoints:
            validate_endpoint(ep)
        object.__setattr__(self, "tools", self.sanitized_tools(self.tools))

    @staticmethod
    def sanitized_tools(tools: Iterable[str]) -> tuple[str, ...]:
        """Strip run_shell/js/eval; refuse Skypro/captcha drivers outright."""
        kept = []
        for tool in tools:
            low = tool.strip().lower()
            if low in FORBIDDEN_TOOL_NAMES:
                continue
            validate_cua_tool_call(tool)
            kept.append(tool)
        return tuple(kept)


@dataclass(frozen=True)
class ScreenGenerationApproval:
    token: str
    screen_generation: int
    frame_sha256: str


def frame_digest(frame: bytes) -> str:
    return hashlib.sha256(frame).hexdigest()


def verify_screen_generation(
    approval: ScreenGenerationApproval, current_generation: int, current_frame_sha256: str
) -> None:
    """Abort (StaleScreenGenerationError) unless approval matches the live screen."""
    if approval.screen_generation != current_generation:
        raise StaleScreenGenerationError(
            f"approval for generation {approval.screen_generation}, screen at {current_generation}"
        )
    if not hmac.compare_digest(approval.frame_sha256, current_frame_sha256):
        raise StaleScreenGenerationError("approval frame_sha256 does not match current frame")


@dataclass(frozen=True)
class FreshnessEnvelope:
    screenshot_sha256: str
    atspi_tree_hash: str
    generation_counter: int


@dataclass
class AtSpiLinuxCuaAdapter:
    """Accessibility-first controller wrapper over injected AT-SPI callables."""

    workspace: EphemeralLinuxWorkspaceSpec
    read_tree: Callable[[], Mapping[str, Any]]
    perform: Callable[[str, Mapping[str, Any]], Mapping[str, Any]]
    _generation: int = 0
    _frame_sha256: str = ""
    timings_ms: list[dict[str, Any]] = field(default_factory=list)

    # The backend supplies both artifacts from one sandbox observation.
    capture_pair: Callable[[], tuple[bytes, Mapping[str, Any]]] | None = None

    def paired_evidence(self, generation: int) -> FreshnessEnvelope:
        if self.capture_pair is None:
            raise StaleScreenGenerationError("paired screenshot and AT-SPI capture required")
        screenshot, tree = self.capture_pair()
        if not isinstance(screenshot, bytes) or not screenshot:
            raise StaleScreenGenerationError("missing screenshot evidence")
        detect_and_refuse_challenge(str(tree.get("text", "")))
        encoded = json.dumps(dict(tree), sort_keys=True, allow_nan=False).encode()
        return FreshnessEnvelope(frame_digest(screenshot), frame_digest(encoded), generation)

    def observe(self) -> dict[str, Any]:
        tree = dict(self.read_tree())
        detect_and_refuse_challenge(str(tree.get("text", "")))
        self._generation += 1  # monotonic
        self._frame_sha256 = frame_digest(repr(sorted(tree.items())).encode())
        return {
            "screen_generation": self._generation,
            "frame_sha256": self._frame_sha256,
            "tree": tree,
        }

    def act(
        self, action: str, params: Mapping[str, Any], approval: ScreenGenerationApproval
    ) -> dict[str, Any]:
        validate_cua_tool_call(action)
        verify_screen_generation(approval, self._generation, self._frame_sha256)
        return self._perform_verified(action, params)

    def _perform_verified(self, action: str, params: Mapping[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        result = dict(self.perform(action, params))
        self.timings_ms.append(
            {"action": action, "ril_ms": round((time.perf_counter() - start) * 1000, 3)}
        )
        detect_and_refuse_challenge(str(result.get("text", "")))
        # AT-SPI action verification: the backend must confirm the semantic action.
        result["verified"] = bool(result.get("ok")) and result.get("action") == action
        return result


def execute_action_plan(
    steps: Sequence[Mapping[str, Any]],
    run_step: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    event_hook: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run steps in order; stop on first failure (ZeroDive-style).

    Optional ``event_hook(kind, index, detail)`` observes rejection/completion;
    fail-closed errors are still always re-raised.
    """
    results: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        try:
            out = dict(run_step(step))
            ok = bool(out.get("verified", out.get("ok", False)))
        except (CaptchaChallengeRefusedError, ForbiddenCuaToolError, StaleScreenGenerationError) as exc:
            if event_hook is not None:
                event_hook("rejection", index, type(exc).__name__)
            raise
        except Exception as exc:  # noqa: BLE001 - step failure aborts the plan
            out, ok = {"error": f"{type(exc).__name__}: {exc}"}, False
        results.append({"index": index, "ok": ok, **out})
        if not ok:
            if event_hook is not None:
                event_hook("rejection", index, "step not verified")
            return {
                "completed": False,
                "failed_index": index,
                "results": results,
                "skipped": len(steps) - index - 1,
            }
    if event_hook is not None:
        event_hook("completion", len(steps), "all steps verified")
    return {"completed": True, "failed_index": None, "results": results, "skipped": 0}


@dataclass(frozen=True)
class ReconnectEnvelope:
    """dsh-Go / ds-harness-remote reconnect + seat-approval envelope."""

    seat_id: str
    session_id: str
    nonce: str
    screen_generation: int
    mac: str

    @staticmethod
    def _payload(seat_id: str, session_id: str, nonce: str, gen: int) -> bytes:
        return f"{seat_id}|{session_id}|{nonce}|{gen}".encode()

    @classmethod
    def issue(
        cls, key: bytes, seat_id: str, session_id: str, nonce: str, screen_generation: int
    ) -> ReconnectEnvelope:
        mac = hmac.new(
            key, cls._payload(seat_id, session_id, nonce, screen_generation), hashlib.sha256
        ).hexdigest()
        return cls(seat_id, session_id, nonce, screen_generation, mac)


def verify_seat_approval(
    envelope: ReconnectEnvelope,
    key: bytes,
    seen_nonces: set[str],
    current_generation: int,
) -> None:
    """Verify MAC, reject nonce replay and stale generations; records the nonce."""
    expected = hmac.new(
        key,
        ReconnectEnvelope._payload(
            envelope.seat_id, envelope.session_id, envelope.nonce, envelope.screen_generation
        ),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, envelope.mac):
        raise SeatApprovalError("bad seat-approval MAC")
    if envelope.nonce in seen_nonces:
        raise SeatApprovalError("replayed reconnect nonce")
    if envelope.screen_generation != current_generation:
        raise StaleScreenGenerationError("reconnect envelope bound to stale screen generation")
    seen_nonces.add(envelope.nonce)


def compact_ril_telemetry(timings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compact FlashCUA RIL timing summary."""
    vals = sorted(float(t["ril_ms"]) for t in timings)
    if not vals:
        return {"n": 0, "total_ms": 0.0, "p50_ms": 0.0, "max_ms": 0.0}
    return {
        "n": len(vals),
        "total_ms": round(sum(vals), 3),
        "p50_ms": vals[len(vals) // 2],
        "max_ms": vals[-1],
    }


@dataclass(frozen=True)
class SandboxedWidgetSpec:
    """Progressive widget spec; parameter order is fixed so partial streams render."""

    initial_height: int
    placeholder: str
    css: str = ""
    html: str = ""
    js_functions: str = ""
    js_expressions: str = ""

    ORDER = ("initial_height", "placeholder", "css", "html", "js_functions", "js_expressions")

    def __post_init__(self) -> None:
        # Sandboxed iframe: scripts only via the validated bridge, never remote/plaintext.
        if "http://" in (self.html + self.css + self.js_functions).lower():
            raise ForbiddenCuaToolError("plaintext http:// in widget refused")
        if re.search(r"\b(eval|Function)\s*\(", self.js_functions + self.js_expressions):
            raise ForbiddenCuaToolError("eval in widget refused")

    def progressive(self) -> list[tuple[str, Any]]:
        return [(name, getattr(self, name)) for name in self.ORDER]


def extract_local_document_provenance(path: str, data: bytes) -> dict[str, Any]:
    """Local-only provenance record; 2captcha / remote solvers are permanently disabled."""
    text = data.decode("utf-8", errors="replace")
    detect_and_refuse_challenge(text)
    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "line_count": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
        "remote_solver": False,
        "twocaptcha_enabled": TWOCAPTCHA_ENABLED,
    }


def build_duplex_gateway(
    *, auth_token: str, certfile: str, keyfile: str, bind_host: str = "127.0.0.1"
) -> Any:
    """Runtime entry point: build the loopback QwenDive duplex gateway.

    Imported lazily because the gateway itself depends on this module.
    """
    from src.cua.qwendive_duplex_gateway import QwendiveDuplexGateway

    return QwendiveDuplexGateway(
        auth_token=auth_token, certfile=certfile, keyfile=keyfile, bind_host=bind_host
    )


def build_bounded_envelope(run_step: Callable[[Mapping[str, Any]], Mapping[str, Any]], **bounds: Any) -> Any:
    """Optional entry point: wrap ``run_step`` in a BoundedExecutionEnvelope (lazy import)."""
    from src.cua.bounded_events_guards import BoundedExecutionEnvelope

    return BoundedExecutionEnvelope(run_step, **bounds)


def __getattr__(name: str) -> Any:
    """Lazy re-export of stateful fork / M+N manifest primitives (avoids import cycle)."""
    from src.cua import stateful_fork_sandbox as _s

    if name in {
        "StatefulSandbox", "SandboxSnapshot", "WorkspaceManifest", "ImageLayer",
        "capture_branch", "ReadOnlyMountError", "ManifestDigestError", "StaleForkGenerationError",
    }:
        return getattr(_s, name)
    raise AttributeError(name)
