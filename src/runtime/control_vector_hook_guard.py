"""RC-CVEC-HOOKS: fail-loud guard for control-vector (cvec) hook coverage.

A llama.cpp control vector is only applied by architectures whose graph builder
calls ``build_cvec`` per layer. At ffc1bac82 ``qwen35`` and ``qwen35moe`` do,
while ``qwen4exp`` (Qwen3.8-Flash-Next) does NOT -- a vector loaded there is
silently ignored. This module turns every such silent no-op into an explicit
:class:`ControlVectorHookError` carrying a stable ``code`` and diagnostics.

Guards (all raise a :class:`ControlVectorHookError` subclass):

``NO_CVEC_HOOK``        architecture has no ``build_cvec`` hook (e.g. ``qwen4exp``).
``UNKNOWN_ARCH``        architecture hook coverage is unresolved (strict mode).
``LAYER_COVERAGE``      requested layer range / vector layers not covered by the
                        model or by the arch hook, or ``n_embd`` mismatch.
``ZERO_VECTOR``         every applied layer has a (near-)zero vector or scale 0.
``SILENT_NOOP``         a loaded non-zero vector produced no measurable logit shift.
``BAD_ARGV``            malformed ``--control-vector*`` launch arguments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

DEFAULT_LOGIT_DIFF_THRESHOLD = 1e-6
DEFAULT_ZERO_NORM_EPS = 1e-9

# Architectures whose graph builder calls build_cvec on every repeating layer.
CVEC_HOOKED_ARCHS: frozenset[str] = frozenset(
    {"llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "qwen35", "qwen35moe"}
)
# Architectures verified to NOT call build_cvec (vector silently ignored).
NO_CVEC_HOOK_ARCHS: frozenset[str] = frozenset({"qwen4exp"})

_CVEC_FILE_FLAGS = ("--control-vector",)
_CVEC_SCALED_FLAGS = ("--control-vector-scaled",)
_CVEC_RANGE_FLAGS = ("--control-vector-layer-range",)


class ControlVectorHookError(RuntimeError):
    """Base fail-loud error; ``code`` is stable, ``diagnostics`` is a dict."""

    code = "CVEC_HOOK"

    def __init__(self, message: str, diagnostics: Mapping[str, Any] | None = None) -> None:
        self.diagnostics: dict[str, Any] = dict(diagnostics or {})
        super().__init__(f"[{self.code}] {message}")


class ControlVectorNoHookError(ControlVectorHookError):
    code = "NO_CVEC_HOOK"


class ControlVectorUnknownArchError(ControlVectorHookError):
    code = "UNKNOWN_ARCH"


class ControlVectorCoverageError(ControlVectorHookError):
    code = "LAYER_COVERAGE"


class ZeroControlVectorError(ControlVectorHookError):
    code = "ZERO_VECTOR"


class SilentNoOpControlVectorError(ControlVectorHookError):
    code = "SILENT_NOOP"


class ControlVectorArgvError(ControlVectorHookError):
    code = "BAD_ARGV"


# ---------------------------------------------------------------------------
# Arch hook resolution
# ---------------------------------------------------------------------------


def _norm_arch(arch: str) -> str:
    return (arch or "").strip().lower()


def resolve_hook_status(arch: str) -> str:
    """Return ``"hooked"``, ``"no_hook"`` or ``"unknown"`` for an architecture."""
    a = _norm_arch(arch)
    if a in NO_CVEC_HOOK_ARCHS:
        return "no_hook"
    if a in CVEC_HOOKED_ARCHS:
        return "hooked"
    return "unknown"


def check_arch_hook(arch: str, *, strict: bool = True) -> str:
    """Raise if ``arch`` cannot apply a control vector; return the hook status."""
    status = resolve_hook_status(arch)
    diag = {"arch": _norm_arch(arch), "hook_status": status}
    if status == "no_hook":
        raise ControlVectorNoHookError(
            f"architecture {arch!r} does not call build_cvec; a loaded control "
            "vector would be silently ignored",
            diag,
        )
    if status == "unknown" and strict:
        raise ControlVectorUnknownArchError(
            f"control-vector hook coverage for architecture {arch!r} is unresolved; "
            "verify build_cvec in its graph builder before loading a vector",
            diag,
        )
    return status


# ---------------------------------------------------------------------------
# Layer coverage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoverageReport:
    arch: str
    hook_status: str
    n_layer: int
    layer_start: int
    layer_end: int
    applied_layers: tuple[int, ...]
    zero_layers: tuple[int, ...]
    effective_layers: tuple[int, ...]
    scale: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "hook_status": self.hook_status,
            "n_layer": self.n_layer,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "applied_layers": list(self.applied_layers),
            "zero_layers": list(self.zero_layers),
            "effective_layers": list(self.effective_layers),
            "scale": self.scale,
            **self.diagnostics,
        }


def _l2(vec: Sequence[float]) -> float:
    total = 0.0
    for x in vec:
        fx = float(x)
        if not math.isfinite(fx):
            raise ControlVectorCoverageError("non-finite value in control vector")
        total += fx * fx
    return math.sqrt(total)


def validate_layer_coverage(
    *,
    arch: str,
    n_layer: int,
    n_embd: int,
    layer_vectors: Mapping[int, Sequence[float]],
    layer_range: tuple[int, int] | None = None,
    scale: float = 1.0,
    hooked_layers: Sequence[int] | None = None,
    strict_arch: bool = True,
    zero_eps: float = DEFAULT_ZERO_NORM_EPS,
) -> CoverageReport:
    """Validate that a control vector will actually perturb the forward pass.

    ``layer_vectors`` maps layer index (llama.cpp convention: 1..n_layer-1,
    layer 0 carries no direction) to its direction. ``hooked_layers`` overrides
    the default "every layer is hooked" assumption for partially hooked archs.
    """
    hook_status = check_arch_hook(arch, strict=strict_arch)
    if n_layer <= 1 or n_embd <= 0:
        raise ControlVectorCoverageError(
            f"invalid model shape n_layer={n_layer} n_embd={n_embd}",
            {"n_layer": n_layer, "n_embd": n_embd},
        )
    if not math.isfinite(float(scale)):
        raise ControlVectorCoverageError("non-finite control-vector scale", {"scale": scale})
    if not layer_vectors:
        raise ControlVectorCoverageError("control vector has no layer directions", {})

    layer_start, layer_end = layer_range if layer_range is not None else (1, n_layer - 1)
    diag: dict[str, Any] = {"arch": _norm_arch(arch), "n_layer": n_layer, "n_embd": n_embd,
                            "layer_start": layer_start, "layer_end": layer_end}
    if layer_start < 1 or layer_end > n_layer - 1 or layer_start > layer_end:
        raise ControlVectorCoverageError(
            f"layer range [{layer_start}, {layer_end}] outside model layers [1, {n_layer - 1}]",
            diag,
        )

    out_of_model = sorted(il for il in layer_vectors if il < 1 or il > n_layer - 1)
    if out_of_model:
        raise ControlVectorCoverageError(
            f"vector carries directions for layers outside the model: {out_of_model}",
            {**diag, "out_of_model_layers": out_of_model},
        )
    bad_dims = {il: len(v) for il, v in layer_vectors.items() if len(v) != n_embd}
    if bad_dims:
        raise ControlVectorCoverageError(
            f"n_embd mismatch for layers {sorted(bad_dims)} (expected {n_embd})",
            {**diag, "bad_dim_layers": bad_dims},
        )

    hooked = set(range(1, n_layer)) if hooked_layers is None else set(hooked_layers)
    in_range = sorted(il for il in layer_vectors if layer_start <= il <= layer_end)
    if not in_range:
        raise ControlVectorCoverageError(
            "no vector layer falls inside the requested layer range",
            {**diag, "vector_layers": sorted(layer_vectors)},
        )
    unhooked = [il for il in in_range if il not in hooked]
    if unhooked:
        raise ControlVectorCoverageError(
            f"layers {unhooked} carry a direction but are not hooked by build_cvec",
            {**diag, "unhooked_layers": unhooked, "hooked_layers": sorted(hooked)},
        )

    norms = {il: _l2(layer_vectors[il]) for il in in_range}
    zero_layers = tuple(il for il in in_range if norms[il] <= zero_eps)
    effective = tuple(il for il in in_range if norms[il] > zero_eps)
    diag["layer_norms"] = {il: round(n, 6) for il, n in norms.items()}
    if not effective or abs(float(scale)) <= zero_eps:
        raise ZeroControlVectorError(
            "control vector is a no-op: every applied layer is zero or scale is 0",
            {**diag, "scale": scale, "zero_layers": list(zero_layers)},
        )
    return CoverageReport(
        arch=_norm_arch(arch), hook_status=hook_status, n_layer=n_layer,
        layer_start=layer_start, layer_end=layer_end, applied_layers=tuple(in_range),
        zero_layers=zero_layers, effective_layers=effective, scale=float(scale),
        diagnostics={"layer_norms": diag["layer_norms"]},
    )


# ---------------------------------------------------------------------------
# Silent no-op (measurable logit shift)
# ---------------------------------------------------------------------------


def _softmax(xs: Sequence[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def _align(
    baseline: Sequence[float] | Mapping[str, float],
    candidate: Sequence[float] | Mapping[str, float],
) -> tuple[list[float], list[float]]:
    if isinstance(baseline, Mapping) != isinstance(candidate, Mapping):
        raise ValueError("baseline and candidate must both be mappings or both sequences")
    if isinstance(baseline, Mapping):
        assert isinstance(candidate, Mapping)
        keys = sorted(set(baseline) | set(candidate))
        if not keys:
            raise ValueError("logit mappings must be non-empty")
        vals = [float(v) for v in (*baseline.values(), *candidate.values())]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("non-finite logit")
        floor = min(vals) - 10.0
        return ([float(baseline.get(k, floor)) for k in keys],
                [float(candidate.get(k, floor)) for k in keys])
    b = [float(x) for x in baseline]
    c = [float(x) for x in candidate]
    if not b or len(b) != len(c):
        raise ValueError(f"logit vectors must be non-empty and equal length ({len(b)} vs {len(c)})")
    if not all(math.isfinite(v) for v in b + c):
        raise ValueError("non-finite logit")
    return b, c


@dataclass(frozen=True)
class LogitShiftReport:
    max_abs_logit_diff: float
    l1: float
    l2: float
    kl: float
    n: int
    threshold: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {"max_abs_logit_diff": self.max_abs_logit_diff, "l1": self.l1, "l2": self.l2,
                "kl": self.kl, "n": self.n, "threshold": self.threshold,
                "status": "PASS" if self.passed else "SILENT_NOOP"}


def measure_logit_shift(
    baseline_logits: Sequence[float] | Mapping[str, float],
    cvec_logits: Sequence[float] | Mapping[str, float],
    *,
    threshold: float = DEFAULT_LOGIT_DIFF_THRESHOLD,
) -> LogitShiftReport:
    b, c = _align(baseline_logits, cvec_logits)
    diffs = [abs(x - y) for x, y in zip(b, c)]
    p, q = _softmax(b), _softmax(c)
    kl = max(0.0, sum(pi * math.log(max(pi, 1e-12) / max(qi, 1e-12)) for pi, qi in zip(p, q) if pi > 0))
    mx = max(diffs)
    return LogitShiftReport(max_abs_logit_diff=mx, l1=sum(diffs),
                            l2=math.sqrt(sum(d * d for d in diffs)), kl=kl, n=len(b),
                            threshold=threshold, passed=mx > threshold)


def assert_logit_shift(
    baseline_logits: Sequence[float] | Mapping[str, float],
    cvec_logits: Sequence[float] | Mapping[str, float],
    *,
    scale: float,
    threshold: float = DEFAULT_LOGIT_DIFF_THRESHOLD,
    context: Mapping[str, Any] | None = None,
) -> LogitShiftReport:
    """Fail loud if a loaded (scale != 0) vector did not move the logits."""
    report = measure_logit_shift(baseline_logits, cvec_logits, threshold=threshold)
    if float(scale) != 0.0 and not report.passed:
        raise SilentNoOpControlVectorError(
            f"control vector loaded at scale={scale} but max |dlogit|="
            f"{report.max_abs_logit_diff:.3g} <= {threshold:.3g}; hook is a silent no-op",
            {**dict(context or {}), "scale": scale, **report.to_dict()},
        )
    return report


# ---------------------------------------------------------------------------
# Launch argv
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CvecLaunchSpec:
    vectors: tuple[tuple[str, float], ...]
    layer_range: tuple[int, int] | None

    @property
    def loaded(self) -> bool:
        return bool(self.vectors)


def _flag_value(argv: Sequence[str], i: int, flag: str, n: int) -> list[str]:
    vals = list(argv[i + 1:i + 1 + n])
    if len(vals) != n or any(v.startswith("--") for v in vals):
        raise ControlVectorArgvError(f"{flag} expects {n} value(s)", {"flag": flag, "got": vals})
    return vals


def parse_cvec_argv(argv: Sequence[str]) -> CvecLaunchSpec:
    """Extract control-vector args from a llama-server argv (space or ``=`` form)."""
    toks: list[str] = []
    for tok in argv:
        if tok.startswith("--control-vector") and "=" in tok:
            k, v = tok.split("=", 1)
            toks.extend([k, *v.split(",")] if k in _CVEC_SCALED_FLAGS + _CVEC_RANGE_FLAGS else [k, v])
        else:
            toks.append(tok)
    vectors: list[tuple[str, float]] = []
    layer_range: tuple[int, int] | None = None
    for i, tok in enumerate(toks):
        if tok in _CVEC_FILE_FLAGS:
            (path,) = _flag_value(toks, i, tok, 1)
            vectors.append((path, 1.0))
        elif tok in _CVEC_SCALED_FLAGS:
            path, s = _flag_value(toks, i, tok, 2)
            try:
                vectors.append((path, float(s)))
            except ValueError as exc:
                raise ControlVectorArgvError(f"bad scale {s!r}", {"flag": tok}) from exc
        elif tok in _CVEC_RANGE_FLAGS:
            a, b = _flag_value(toks, i, tok, 2)
            try:
                layer_range = (int(a), int(b))
            except ValueError as exc:
                raise ControlVectorArgvError(f"bad layer range {a!r} {b!r}", {"flag": tok}) from exc
    return CvecLaunchSpec(vectors=tuple(vectors), layer_range=layer_range)


def preflight_launch(argv: Sequence[str], *, arch: str, n_layer: int | None = None,
                     strict_arch: bool = True) -> CvecLaunchSpec:
    """Refuse to launch a server whose control vector cannot take effect."""
    spec = parse_cvec_argv(argv)
    if not spec.loaded:
        return spec
    check_arch_hook(arch, strict=strict_arch)
    if all(s == 0.0 for _, s in spec.vectors):
        raise ZeroControlVectorError("every --control-vector-scaled scale is 0",
                                     {"vectors": list(spec.vectors)})
    if spec.layer_range is not None and n_layer is not None:
        a, b = spec.layer_range
        if a < 1 or b > n_layer - 1 or a > b:
            raise ControlVectorCoverageError(
                f"--control-vector-layer-range {a} {b} outside [1, {n_layer - 1}]",
                {"layer_range": [a, b], "n_layer": n_layer},
            )
    return spec
