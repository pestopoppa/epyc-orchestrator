"""UFH-CDOPD-MODE-AND-VERBOSITY-SLIDER-1: per-request LoRA mode + verbosity controls.

Two independent operator controls for the User-Facing Harness:

1. **Mode toggle** (``x_lora_mode``): a discrete 2-way switch for the CD-OPD adapter
   loaded on :8070 with ``--lora <cdopd>.gguf --lora-init-without-apply``.
   ``"conversational"`` (scale 0.0, base model) vs ``"specialist"`` (scale 1.0, terse
   specialist). Forwarded per request through llama-server's native
   ``"lora": [{"id": <adapter>, "scale": 0.0|1.0}]`` field
   (llama.cpp ``tools/server/server-schema.cpp``). Intermediate scales (e.g. 0.5) are a
   measured dead zone and are REJECTED, never clamped.
2. **Verbosity slider** (``x_verbosity``): ``terse`` / ``balanced`` / ``detailed``,
   implemented as a response-style + output-budget hint in the prompt layer. It is
   orthogonal to the mode, so an operator can stay in specialist mode (scale 1.0) and
   still ask for a detailed explanation.

Contract (backward compatibility):
  * With neither control set (and ``ORCHESTRATOR_UFH_DEFAULT_LORA_MODE`` unset) nothing
    changes: request prompts and backend payloads are byte-identical.
  * The ``lora`` field is only ever added for backends whose port is in
    ``ORCHESTRATOR_UFH_LORA_PORTS`` (default ``8070``), so non-LoRA servers never see it.
  * The controls ride a ContextVar bound by the API route; ``asyncio.to_thread`` and
    ``contextvars.copy_context`` hops carry it to the backend payload builders.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import os
from dataclasses import dataclass
from typing import Any, Iterator, Literal
from urllib.parse import urlsplit

LoraMode = Literal["conversational", "specialist"]
Verbosity = Literal["terse", "balanced", "detailed"]

#: Named modes -> the only two scales the adapter is ever driven at.
LORA_MODE_SCALES: dict[str, float] = {"conversational": 0.0, "specialist": 1.0}
VERBOSITY_LEVELS: tuple[str, ...] = ("terse", "balanced", "detailed")

LORA_PORTS_ENV = "ORCHESTRATOR_UFH_LORA_PORTS"
LORA_ADAPTER_ID_ENV = "ORCHESTRATOR_UFH_LORA_ADAPTER_ID"
DEFAULT_LORA_MODE_ENV = "ORCHESTRATOR_UFH_DEFAULT_LORA_MODE"
DEFAULT_LORA_PORTS: frozenset[int] = frozenset({8070})

#: The llama-server request key (array of {id, scale}).
SERVER_KEY = "lora"

#: Response-style + output-budget hints. Independent of the LoRA mode.
VERBOSITY_HINTS: dict[str, str] = {
    "terse": (
        "Response style: TERSE. Give only the answer or the minimal necessary steps; "
        "no preamble, no restating the question. Aim for at most ~80 words "
        "(code excepted)."
    ),
    "balanced": (
        "Response style: BALANCED. Give the answer first, then a short justification "
        "covering the key points. Aim for roughly 80-250 words (code excepted)."
    ),
    "detailed": (
        "Response style: DETAILED. Give the answer, then a thorough step-by-step "
        "explanation including reasoning, caveats and examples where useful. Up to "
        "~800 words is fine (code excepted)."
    ),
}
VERBOSITY_MARKER = "\n\n[Operator verbosity] "


def normalize_lora_mode(value: Any) -> float | None:
    """Map a mode value to its discrete scale (0.0 | 1.0); None passes through.

    Accepts ``"conversational"`` / ``"specialist"`` (case-insensitive) or a numeric
    0/1 (``0``, ``1``, ``0.0``, ``1.0``, ``"0"``, ``"1.0"``). Any other value, notably
    an intermediate dead-zone scale such as 0.5, raises ``ValueError``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("x_lora_mode must be 'conversational'|'specialist' or 0.0|1.0, not a bool")
    if isinstance(value, str):
        key = value.strip().lower()
        if key in LORA_MODE_SCALES:
            return LORA_MODE_SCALES[key]
        try:
            value = float(key)
        except ValueError:
            raise ValueError(
                f"x_lora_mode must be one of {sorted(LORA_MODE_SCALES)} or 0.0|1.0, got {value!r}"
            ) from None
    if isinstance(value, (int, float)):
        scale = float(value)
        if not math.isfinite(scale) or scale not in (0.0, 1.0):
            raise ValueError(
                f"x_lora_mode scale must be exactly 0.0 (conversational) or 1.0 (specialist); "
                f"intermediate scales such as {scale!r} are a dead zone and are rejected"
            )
        return scale
    raise ValueError(f"x_lora_mode has unsupported type {type(value).__name__}")


def normalize_verbosity(value: Any) -> str | None:
    """Validate a verbosity level; None passes through."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in VERBOSITY_LEVELS:
        return value.strip().lower()
    raise ValueError(f"x_verbosity must be one of {list(VERBOSITY_LEVELS)}, got {value!r}")


def lora_mode_name(scale: float | None) -> str | None:
    """Inverse of :func:`normalize_lora_mode` for telemetry/UI."""
    if scale is None:
        return None
    return "specialist" if scale == 1.0 else "conversational"


@dataclass(frozen=True)
class UFHControls:
    """Validated per-request controls (None = not requested)."""

    lora_scale: float | None = None
    verbosity: str | None = None
    #: ``x_terseness_scale`` (thinkingless LoRA); None/0.0 = OFF (legacy byte-identical).
    terseness_scale: float | None = None

    @classmethod
    def from_values(
        cls, lora_mode: Any = None, verbosity: Any = None, terseness_scale: Any = None
    ) -> UFHControls:
        return cls(
            lora_scale=normalize_lora_mode(lora_mode),
            verbosity=normalize_verbosity(verbosity),
            terseness_scale=normalize_terseness_scale(terseness_scale),
        )

    @property
    def active(self) -> bool:
        return (
            self.lora_scale is not None
            or self.verbosity is not None
            or bool(self.terseness_scale)
        )

    def metadata(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.lora_scale is not None:
            out["lora_mode"] = lora_mode_name(self.lora_scale)
            out["lora_scale"] = self.lora_scale
        if self.verbosity is not None:
            out["verbosity"] = self.verbosity
        if self.terseness_scale:
            out["terseness_scale"] = self.terseness_scale
        return out


_CONTROLS: contextvars.ContextVar[UFHControls | None] = contextvars.ContextVar(
    "ufh_cdopd_controls", default=None
)


def current_controls() -> UFHControls | None:
    return _CONTROLS.get()


def bind_controls(controls: UFHControls | None) -> None:
    """Bind controls for the rest of the current request context (no-op when inactive).

    ASGI servers run each request in its own task context, so binding in the route
    handler covers the handler and any StreamingResponse body it returns.
    """
    if controls is not None and controls.active:
        _CONTROLS.set(controls)


@contextlib.contextmanager
def controls_scope(controls: UFHControls | None) -> Iterator[None]:
    """Install ``controls`` for backend calls made within this block (None/inactive = no-op)."""
    if controls is None or not controls.active:
        yield
        return
    token = _CONTROLS.set(controls)
    try:
        yield
    finally:
        _CONTROLS.reset(token)


# -- verbosity (prompt layer) -----------------------------------------------------------


def verbosity_hint(verbosity: str | None) -> str | None:
    return VERBOSITY_HINTS.get(verbosity) if verbosity else None


def apply_verbosity_to_prompt(prompt: str, verbosity: str | None) -> str:
    """Append the response-style hint to a user prompt (unchanged when not requested)."""
    hint = verbosity_hint(verbosity)
    if not hint or VERBOSITY_MARKER in (prompt or ""):
        return prompt
    return f"{prompt}{VERBOSITY_MARKER}{hint}"


def apply_verbosity_to_messages(
    messages: list[dict[str, Any]], verbosity: str | None
) -> list[dict[str, Any]]:
    """Merge the hint into the leading system message (or prepend one); copy on write."""
    hint = verbosity_hint(verbosity)
    if not hint or not messages:
        return messages
    out = [dict(m) for m in messages]
    first = out[0]
    if first.get("role") == "system" and isinstance(first.get("content"), str):
        if VERBOSITY_MARKER not in first["content"]:
            first["content"] = f"{first['content']}{VERBOSITY_MARKER}{hint}"
        return out
    return [{"role": "system", "content": hint}, *out]


# -- LoRA mode (backend payload layer) --------------------------------------------------


def lora_ports() -> frozenset[int]:
    raw = os.environ.get(LORA_PORTS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_LORA_PORTS
    ports: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            ports.add(int(part))
    return frozenset(ports)


def lora_adapter_id() -> int:
    raw = (os.environ.get(LORA_ADAPTER_ID_ENV) or "").strip()
    return int(raw) if raw.isdigit() else 0


def configured_default_scale() -> float | None:
    """Operator-configured default mode for LoRA ports; None (unset/invalid) = no default."""
    raw = os.environ.get(DEFAULT_LORA_MODE_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        return normalize_lora_mode(raw)
    except ValueError:
        return None


def is_lora_backend(base_url: str | None) -> bool:
    if not base_url:
        return False
    try:
        port = urlsplit(base_url if "://" in base_url else f"http://{base_url}").port
    except ValueError:
        return False
    return port is not None and port in lora_ports()


def resolve_lora_scale(base_url: str | None) -> float | None:
    """The scale to forward to ``base_url`` for this call, or None (field omitted)."""
    if not is_lora_backend(base_url):
        return None
    controls = current_controls()
    if controls is not None and controls.lora_scale is not None:
        return controls.lora_scale
    return configured_default_scale()


def apply_lora_to_payload(payload: dict[str, Any], base_url: str | None) -> dict[str, Any]:
    """Add ``"lora": [{"id", "scale"}]`` for LoRA backends when a mode is requested/configured.

    An explicit caller-supplied ``lora`` field is never overwritten. When only a
    terseness scale (> 0.0) is bound, the thinkingless adapter entry is applied on LoRA
    ports and the application is recorded for :func:`thinkingless_application_probe`.
    """
    if SERVER_KEY in payload:
        return payload
    scale = resolve_lora_scale(base_url)
    if scale is not None:
        payload[SERVER_KEY] = [{"id": lora_adapter_id(), "scale": scale}]
        return payload
    controls = current_controls()
    terse = controls.terseness_scale if controls is not None else None
    if resolve_thinkingless_lora_application(terse, base_url):
        payload[SERVER_KEY] = [{"id": lora_adapter_id(), "scale": float(terse)}]
        probe = _APPLIED_PROBE.get()
        if probe is not None:
            probe["thinkingless_lora_applied"] = True
    return payload


def resolve_thinkingless_lora_application(scale: float | None, base_url: str | None) -> bool:
    """True ONLY when scale > 0.0 AND ``base_url``'s port is in :func:`lora_ports`."""
    if scale is None or isinstance(scale, bool):
        return False
    try:
        if not float(scale) > 0.0:
            return False
    except (TypeError, ValueError):
        return False
    return is_lora_backend(base_url)


_APPLIED_PROBE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "ufh_thinkingless_probe", default=None
)


@contextlib.contextmanager
def thinkingless_application_probe() -> Iterator[dict[str, Any]]:
    """Collect whether a backend payload actually received the thinkingless LoRA."""
    probe: dict[str, Any] = {"thinkingless_lora_applied": False}
    token = _APPLIED_PROBE.set(probe)
    try:
        yield probe
    finally:
        _APPLIED_PROBE.reset(token)


# -- Terseness / Thinkingless LoRA (UFH Slice 1; opt-in, default OFF) ---------------------

TERSENESS_MIN = 0.0
TERSENESS_MAX = 2.0
THINKINGLESS_ADAPTER = "thinkingless_lora.gguf"


def normalize_terseness_scale(value: Any) -> float | None:
    """Validate a terseness/drafter scale in [0.0, 2.0]; None passes through.

    Rejects bool, NaN/inf, non-numeric and out-of-range values (never clamps).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("terseness scale must be a float in [0.0, 2.0], not a bool")
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            raise ValueError(f"terseness scale must be numeric, got {value!r}") from None
    if not isinstance(value, (int, float)):
        raise ValueError(f"terseness scale has unsupported type {type(value).__name__}")
    scale = float(value)
    if not math.isfinite(scale) or not (TERSENESS_MIN <= scale <= TERSENESS_MAX):
        raise ValueError(f"terseness scale must be finite and within [0.0, 2.0], got {value!r}")
    return scale


def thinkingless_lora_payload(
    scale: float | None, adapter: str = THINKINGLESS_ADAPTER
) -> str | None:
    """Return ``"<adapter>:<scale>"`` or None when OFF (None or 0.0 => legacy-identical)."""
    norm = normalize_terseness_scale(scale)
    if norm is None or norm == 0.0:
        return None
    return f"{adapter}:{norm}"
