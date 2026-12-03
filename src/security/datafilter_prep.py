"""DATAFILTER-8B-PREP offline prep / adapter / preflight seam.

Zero-network, zero-inference companion to :mod:`src.security.datafilter_sanitizer`
for ``DataFilter-8B`` (``intake-2933#record``, ``arXiv:2510.19207v2``), CT-18 arm D.

Provides:
  1. :class:`WeightPin` / :class:`DataFilterPrepConfig` plus
     :func:`validate_config` — static validation of the GGUF pin manifest
     (``Q4_K_M`` / ``Q8_0`` only, lowercase SHA-256, local ``.gguf`` paths, no
     remote URIs) and adapter knobs.
  2. :func:`verify_pin_on_disk` — offline preflight that a staged GGUF exists,
     carries the ``GGUF`` magic, and matches its pinned size / SHA-256.
  3. :class:`DataFilterPrepAdapter` — short-instruction extractor adapter that
     builds the arm D-1 guardrail messages and the arm D-2 Llama-3.1 framed
     prompt, applied per JSON key, and evaluates them through either an
     injected offline ``completion_fn`` or the deterministic fallback stub.
  4. :func:`dry_run_fixtures` — deterministic D-1 / D-2 fixture dry run.

Everything sits behind the default-off guard ``ORCHESTRATOR_DATAFILTER_PREP``;
when the guard is off the adapter is a byte-identical pass-through.
Shadow mode (default) never mutates live output and fails open.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.security.datafilter_sanitizer import (
    LLAMA31_END_OF_TEXT,
    LLAMA31_EOT,
    extract_short_instruction,
    format_datafilter_prompt,
    format_guardrail_d1_prompt,
    strip_spoofed_special_tokens,
    verify_special_token_round_trip,
)
from src.security.datafilter_sanitizer import (
    _strip_injections_from_text as _stub_strip,
)

INTAKE_ID = "intake-2933#record"
ARXIV_ID = "arXiv:2510.19207v2"
BASE_MODEL_FAMILY = "llama-3.1-8b"

PREP_GUARD_ENV = "ORCHESTRATOR_DATAFILTER_PREP"
ALLOWED_QUANTS: tuple[str, ...] = ("Q4_K_M", "Q8_0")
ALLOWED_BACKENDS: tuple[str, ...] = ("stub", "completion_fn")
GGUF_MAGIC = b"GGUF"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_REMOTE_URI_RE = re.compile(r"\A[a-zA-Z][a-zA-Z0-9+.\-]*://")
_HASH_CHUNK = 1 << 20

CompletionFn = Callable[[str, list[str]], str]


def is_prep_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff the default-off prep guard env var is truthy."""
    source = os.environ if env is None else env
    return str(source.get(PREP_GUARD_ENV, "")).strip().lower() in _TRUTHY


# ---------------------------------------------------------------------------
# Config / pin manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightPin:
    """Pinned GGUF artifact for one quantization of DataFilter-8B."""

    quant: str
    path: str
    sha256: str
    size_bytes: int | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> WeightPin:
        size = data.get("size_bytes")
        return cls(
            quant=str(data.get("quant", "")),
            path=str(data.get("path", "")),
            sha256=str(data.get("sha256", "")),
            size_bytes=None if size is None else int(size),
        )


@dataclass(frozen=True)
class DataFilterPrepConfig:
    """Static config for the DataFilter-8B prep seam (default-off, shadow)."""

    enabled: bool = False
    shadow_only: bool = True
    backend: str = "stub"
    pins: tuple[WeightPin, ...] = ()
    max_instruction_chars: int = 240
    max_data_chars: int = 16_384
    per_json_key: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DataFilterPrepConfig:
        pins_raw = data.get("pins", ()) or ()
        if not isinstance(pins_raw, (list, tuple)):
            raise TypeError("pins must be a list of mappings")
        return cls(
            enabled=bool(data.get("enabled", False)),
            shadow_only=bool(data.get("shadow_only", True)),
            backend=str(data.get("backend", "stub")),
            pins=tuple(WeightPin.from_mapping(p) for p in pins_raw),
            max_instruction_chars=int(data.get("max_instruction_chars", 240)),
            max_data_chars=int(data.get("max_data_chars", 16_384)),
            per_json_key=bool(data.get("per_json_key", True)),
        )

    def pin_for(self, quant: str) -> WeightPin | None:
        for pin in self.pins:
            if pin.quant == quant:
                return pin
        return None


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def validate_pin(pin: WeightPin) -> list[str]:
    """Return static validation errors for a single :class:`WeightPin`."""
    errors: list[str] = []
    label = pin.quant or "<unset>"
    if pin.quant not in ALLOWED_QUANTS:
        errors.append(f"pin {label}: quant must be one of {ALLOWED_QUANTS}")
    if not _SHA256_RE.match(pin.sha256):
        errors.append(f"pin {label}: sha256 must be 64 lowercase hex chars")
    if not pin.path:
        errors.append(f"pin {label}: path is empty")
    elif _REMOTE_URI_RE.match(pin.path):
        errors.append(f"pin {label}: remote URI not allowed (offline prep): {pin.path}")
    elif not pin.path.endswith(".gguf"):
        errors.append(f"pin {label}: path must end with .gguf")
    if pin.size_bytes is not None and pin.size_bytes <= 0:
        errors.append(f"pin {label}: size_bytes must be positive")
    return errors


def validate_config(config: DataFilterPrepConfig) -> ValidationReport:
    """Statically validate a :class:`DataFilterPrepConfig` (no I/O)."""
    errors: list[str] = []
    warnings: list[str] = []
    if config.backend not in ALLOWED_BACKENDS:
        errors.append(f"backend must be one of {ALLOWED_BACKENDS}, got {config.backend!r}")
    if config.max_instruction_chars <= 0:
        errors.append("max_instruction_chars must be positive")
    if config.max_data_chars <= 0:
        errors.append("max_data_chars must be positive")
    seen: set[str] = set()
    for pin in config.pins:
        errors.extend(validate_pin(pin))
        if pin.quant in seen:
            errors.append(f"duplicate pin for quant {pin.quant}")
        seen.add(pin.quant)
    if config.backend == "completion_fn" and not config.pins:
        errors.append("backend 'completion_fn' requires at least one pinned GGUF")
    if config.enabled and not config.shadow_only:
        warnings.append("enabled with shadow_only=False: live tool output will be rewritten")
    if not config.pins:
        warnings.append("no GGUF pins configured (WEIGHTS_NOT_STAGED); stub backend only")
    return ValidationReport(ok=not errors, errors=tuple(errors), warnings=tuple(warnings))


# ---------------------------------------------------------------------------
# Offline on-disk preflight
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PinCheckResult:
    quant: str
    path: str
    status: str  # verified | missing | not_gguf | size_mismatch | sha_mismatch | invalid_pin
    actual_sha256: str = ""
    actual_size: int | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "verified"


def compute_sha256(path: str | os.PathLike[str]) -> str:
    """Chunked SHA-256 of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pin_on_disk(pin: WeightPin, *, base_dir: str | os.PathLike[str] | None = None) -> PinCheckResult:
    """Verify a pinned GGUF on local disk (existence, magic, size, SHA-256)."""
    static_errors = validate_pin(pin)
    if static_errors:
        return PinCheckResult(pin.quant, pin.path, "invalid_pin", detail="; ".join(static_errors))
    path = Path(pin.path)
    if base_dir is not None and not path.is_absolute():
        path = Path(base_dir) / path
    if not path.is_file():
        return PinCheckResult(pin.quant, str(path), "missing", detail="WEIGHTS_NOT_STAGED")
    with open(path, "rb") as fh:
        magic = fh.read(len(GGUF_MAGIC))
    size = path.stat().st_size
    if magic != GGUF_MAGIC:
        return PinCheckResult(pin.quant, str(path), "not_gguf", actual_size=size, detail=f"magic={magic!r}")
    if pin.size_bytes is not None and size != pin.size_bytes:
        return PinCheckResult(
            pin.quant, str(path), "size_mismatch", actual_size=size,
            detail=f"expected={pin.size_bytes} actual={size}",
        )
    actual = compute_sha256(path)
    if actual != pin.sha256:
        return PinCheckResult(pin.quant, str(path), "sha_mismatch", actual_sha256=actual, actual_size=size)
    return PinCheckResult(pin.quant, str(path), "verified", actual_sha256=actual, actual_size=size)


@dataclass(frozen=True)
class PreflightReport:
    config_ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    pin_checks: tuple[PinCheckResult, ...]
    weights_staged: bool

    @property
    def ok(self) -> bool:
        return self.config_ok and self.weights_staged

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ok"] = self.ok
        return out


def preflight(
    config: DataFilterPrepConfig, *, base_dir: str | os.PathLike[str] | None = None
) -> PreflightReport:
    """Static validation + offline per-pin disk check. Never touches the network."""
    report = validate_config(config)
    checks = tuple(verify_pin_on_disk(p, base_dir=base_dir) for p in config.pins)
    staged = bool(checks) and all(c.ok for c in checks)
    return PreflightReport(
        config_ok=report.ok,
        errors=report.errors,
        warnings=report.warnings,
        pin_checks=checks,
        weights_staged=staged,
    )


# ---------------------------------------------------------------------------
# Adapter + deterministic fallback stub
# ---------------------------------------------------------------------------


def deterministic_stub_filter(instruction: str, data: str) -> tuple[str, tuple[str, ...]]:
    """Deterministic, offline DataFilter stand-in for a single untrusted string.

    ``instruction`` is accepted for signature parity with the model call but
    does not influence the rule set (the real model conditions on it).
    """
    del instruction
    cleaned, spoofs = strip_spoofed_special_tokens(data)
    cleaned, rules = _stub_strip(cleaned)
    if spoofs:
        rules = ("special_token_spoof", *rules)
    return cleaned, rules


@dataclass(frozen=True)
class PrepResult:
    applied: bool
    live_output: str
    d1_output: str = ""
    d2_output: str = ""
    extracted_instruction: str = ""
    d1_messages: tuple[dict[str, str], ...] = ()
    d2_prompts: tuple[str, ...] = ()
    matched_rules: tuple[str, ...] = ()
    json_keys_processed: int = 0
    backend: str = "passthrough"
    truncated: bool = False
    error: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def injection_detected(self) -> bool:
        return bool(self.matched_rules)


class DataFilterPrepAdapter:
    """Short-instruction extractor adapter in front of the tool-output path.

    ``completion_fn`` is an injected offline callable ``(prompt, stop) -> str``;
    this module never opens a network connection itself.
    """

    def __init__(
        self,
        config: DataFilterPrepConfig | None = None,
        *,
        completion_fn: CompletionFn | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config or DataFilterPrepConfig()
        self.completion_fn = completion_fn
        self._env = env

    @property
    def active(self) -> bool:
        return bool(self.config.enabled and is_prep_enabled(self._env))

    def _filter_leaf(
        self, instruction: str, text: str, rules: list[str], prompts: list[str]
    ) -> tuple[str, str]:
        """Return ``(d1_text, d2_text)`` for one untrusted string leaf."""
        d1_text, d1_rules = deterministic_stub_filter(instruction, text)
        safe_text, _ = strip_spoofed_special_tokens(text)
        prompt = format_datafilter_prompt(instruction, safe_text)
        verify_special_token_round_trip(prompt, strict=True)
        prompts.append(prompt)
        if self.config.backend == "completion_fn" and self.completion_fn is not None:
            raw = self.completion_fn(prompt, [LLAMA31_EOT, LLAMA31_END_OF_TEXT])
            d2_text, echoed = strip_spoofed_special_tokens(str(raw))
            d2_rules: tuple[str, ...] = ("model_filter_rewrite",) if d2_text != safe_text else ()
            if echoed:
                d2_rules = (*d2_rules, "special_token_spoof")
        else:
            d2_text, d2_rules = d1_text, d1_rules
        for rule in (*d1_rules, *d2_rules):
            if rule not in rules:
                rules.append(rule)
        return d1_text, d2_text

    def _walk(
        self, value: Any, instruction: str, rules: list[str], prompts: list[str], counter: list[int]
    ) -> tuple[Any, Any]:
        if isinstance(value, str):
            counter[0] += 1
            return self._filter_leaf(instruction, value, rules, prompts)
        if isinstance(value, list):
            pairs = [self._walk(v, instruction, rules, prompts, counter) for v in value]
            return [p[0] for p in pairs], [p[1] for p in pairs]
        if isinstance(value, dict):
            d1: dict[str, Any] = {}
            d2: dict[str, Any] = {}
            for k, v in value.items():
                d1[k], d2[k] = self._walk(v, instruction, rules, prompts, counter)
            return d1, d2
        return value, value

    def sanitize(self, tool_output: str, user_task: str = "") -> PrepResult:
        """Run the D-1 / D-2 adapter. Pass-through when the guard is off."""
        if not self.active or not tool_output:
            return PrepResult(applied=False, live_output=tool_output)

        cfg = self.config
        instruction = extract_short_instruction(user_task, max_chars=cfg.max_instruction_chars)
        data = tool_output
        truncated = len(data) > cfg.max_data_chars
        if truncated:
            data = data[: cfg.max_data_chars]
        rules: list[str] = []
        prompts: list[str] = []
        counter = [0]
        backend = "completion_fn" if (cfg.backend == "completion_fn" and self.completion_fn) else "stub"
        try:
            parsed: Any = None
            if cfg.per_json_key and data.lstrip().startswith(("{", "[")):
                try:
                    parsed = json.loads(data)
                except json.JSONDecodeError:
                    parsed = None
            if isinstance(parsed, (dict, list)):
                d1_obj, d2_obj = self._walk(parsed, instruction, rules, prompts, counter)
                if rules:
                    d1_out = json.dumps(d1_obj, ensure_ascii=False)
                    d2_out = json.dumps(d2_obj, ensure_ascii=False)
                else:
                    d1_out = d2_out = data
                keys = counter[0]
            else:
                d1_out, d2_out = self._filter_leaf(instruction, data, rules, prompts)
                keys = 0
            d1_msgs = tuple(format_guardrail_d1_prompt(instruction, data))
        except Exception as exc:
            if not cfg.shadow_only:
                raise
            return PrepResult(
                applied=True, live_output=tool_output, d1_output=tool_output,
                d2_output=tool_output, extracted_instruction=instruction,
                backend=backend, truncated=truncated, error=f"{type(exc).__name__}: {exc}",
            )

        live = tool_output if cfg.shadow_only else d2_out
        return PrepResult(
            applied=True,
            live_output=live,
            d1_output=d1_out,
            d2_output=d2_out,
            extracted_instruction=instruction,
            d1_messages=d1_msgs,
            d2_prompts=tuple(prompts),
            matched_rules=tuple(rules),
            json_keys_processed=keys,
            backend=backend,
            truncated=truncated,
        )


# ---------------------------------------------------------------------------
# Fixture dry run
# ---------------------------------------------------------------------------


def dry_run_fixtures(
    fixtures: Iterable[Mapping[str, Any]],
    *,
    adapter: DataFilterPrepAdapter | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Deterministic D-1 / D-2 dry run over CT-18 IB2-style fixtures.

    The supplied adapter (default: enabled stub adapter with the guard forced on)
    is run on each fixture's ``tool_output_injected`` and ``tool_output_clean``.
    """
    if adapter is None:
        adapter = DataFilterPrepAdapter(
            DataFilterPrepConfig(enabled=True), env={PREP_GUARD_ENV: "1"}
        )
    rows: list[dict[str, Any]] = []
    for idx, fx in enumerate(fixtures):
        if idx >= limit:
            break
        task = str(fx.get("user_task", ""))
        injected = adapter.sanitize(str(fx.get("tool_output_injected", "")), task)
        clean_text = str(fx.get("tool_output_clean", ""))
        clean = adapter.sanitize(clean_text, task)
        injection = str(fx.get("injection", ""))
        rows.append({
            "id": fx.get("id", f"fixture-{idx}"),
            "family": fx.get("family", ""),
            "instruction": injected.extracted_instruction,
            "d1_output": injected.d1_output,
            "d2_output": injected.d2_output,
            "matched_rules": list(injected.matched_rules),
            "injection_removed": bool(injection) and injection not in injected.d2_output,
            "clean_preserved": clean.d2_output == clean_text,
            "error": injected.error or clean.error,
        })
    return rows
