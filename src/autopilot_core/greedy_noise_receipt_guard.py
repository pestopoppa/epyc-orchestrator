"""EV-GREEDY-NOISE-RECEIPT-1: greedy-decoding noise provenance guard.

Reference: arXiv:2612.01085v1 Study B. Greedy decoding is not deterministic
across devices/concurrency: same-device A/A flip rates are 0-0.013%, while
cross-device (e.g. MI210 vs EPYC) variance is 3.8-5.0%. ABBA/KLD receipts must
therefore carry provenance, and cross-device comparisons must never be judged
against a single-device A/A floor.

Pure stdlib.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

STUDY_B_SAME_DEVICE_AA_FLOOR_PCT = (0.0, 0.013)
STUDY_B_CROSS_DEVICE_FLOOR_PCT = (3.8, 5.0)
REQUIRED_PROVENANCE_FIELDS = (
    "device",
    "concurrency",
    "request_order_seed",
    "cache_state",
    "same_device_aa_flip_rate_floor",
    "same_device_aa_n",
)

_NESTED_KEYS = ("provenance", "greedy_noise_provenance", "runtime", "meta")
_ALIASES = {
    "device": ("device",),
    "concurrency": ("concurrency", "np", "slots"),
    "request_order_seed": ("request_order_seed",),
    "cache_state": ("cache_state",),
    "same_device_aa_flip_rate_floor": (
        "same_device_aa_flip_rate_floor",
        "aa_flip_rate_floor",
        "aa_flip_rate_pct",
    ),
    "same_device_aa_n": ("same_device_aa_n", "aa_n"),
}
_SAME_DEVICE_SCOPES = ("same_device", "single_device", "same_device_aa")
_NUMPY_RANDOM_ALLOWED = {"default_rng", "RandomState", "Generator"}


@dataclass(frozen=True)
class ReceiptProvenanceVerdict:
    valid: bool
    missing_fields: tuple[str, ...]
    present_fields: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComparisonFloorVerdict:
    allowed: bool
    reason: str
    arm_a_device: str
    arm_b_device: str
    is_cross_device: bool


@dataclass(frozen=True)
class GlobalRngViolation:
    path: str
    lineno: int
    call: str


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _lookup(receipt: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[bool, Any]:
    containers: list[Mapping[str, Any]] = [receipt]
    for nk in _NESTED_KEYS:
        sub = receipt.get(nk)
        if isinstance(sub, Mapping):
            containers.append(sub)
    for c in containers:
        for k in keys:
            if k in c:
                return True, c[k]
    return False, None


def _floor_and_n(value: Any) -> tuple[bool, Any, Any]:
    """Return (floor_valid, floor_value, n_from_dict_or_None)."""
    if isinstance(value, Mapping):
        rate = None
        for k in ("flip_rate", "floor_pct"):
            if _is_num(value.get(k)):
                rate = value[k]
                break
        n = value.get("n")
        if rate is not None and rate >= 0.0 and _is_int(n) and n >= 1:
            return True, value, n
        return False, value, None
    if _is_num(value) and value >= 0.0:
        return True, value, None
    return False, value, None


def validate_receipt_provenance(receipt: Mapping[str, Any]) -> ReceiptProvenanceVerdict:
    missing: list[str] = []
    present: dict[str, Any] = {}
    if not isinstance(receipt, Mapping):
        return ReceiptProvenanceVerdict(False, tuple(REQUIRED_PROVENANCE_FIELDS), {})

    def ok(name: str, value: Any) -> None:
        present[name] = value

    found, v = _lookup(receipt, _ALIASES["device"])
    if found and isinstance(v, str) and v.strip():
        ok("device", v)
    else:
        missing.append("device")

    found, v = _lookup(receipt, _ALIASES["concurrency"])
    if found and _is_int(v) and v >= 1:
        ok("concurrency", v)
    else:
        missing.append("concurrency")

    found, v = _lookup(receipt, _ALIASES["request_order_seed"])
    if found and ((_is_int(v)) or (isinstance(v, str) and v.strip())):
        ok("request_order_seed", v)
    else:
        missing.append("request_order_seed")

    found, v = _lookup(receipt, _ALIASES["cache_state"])
    if found and isinstance(v, str) and v.strip():
        ok("cache_state", v)
    else:
        missing.append("cache_state")

    dict_n: Any = None
    found, v = _lookup(receipt, _ALIASES["same_device_aa_flip_rate_floor"])
    if found:
        good, val, dict_n = _floor_and_n(v)
        if good:
            ok("same_device_aa_flip_rate_floor", val)
        else:
            missing.append("same_device_aa_flip_rate_floor")
    else:
        missing.append("same_device_aa_flip_rate_floor")

    found, v = _lookup(receipt, _ALIASES["same_device_aa_n"])
    if found and _is_int(v) and v >= 1:
        ok("same_device_aa_n", v)
    elif dict_n is not None:
        ok("same_device_aa_n", dict_n)
    else:
        missing.append("same_device_aa_n")

    return ReceiptProvenanceVerdict(
        valid=len(missing) == 0, missing_fields=tuple(missing), present_fields=present
    )


def normalize_device_family(device: str) -> str:
    d = (device or "").strip().lower()
    if d.startswith("mi210") or d.startswith("rocm") or d.startswith("gfx90a"):
        return "mi210"
    if d.startswith("epyc") or d == "cpu" or d.startswith("zen"):
        return "epyc_cpu"
    return d


def validate_comparison_floor(
    arm_a_device: str,
    arm_b_device: str,
    *,
    floor_scope: str,
    same_device_aa_floor_pct: float | None = None,
    cross_device_floor_pct: float | None = None,
) -> ComparisonFloorVerdict:
    is_cross = normalize_device_family(arm_a_device) != normalize_device_family(arm_b_device)
    scope = (floor_scope or "").strip().lower()

    def verdict(allowed: bool, reason: str) -> ComparisonFloorVerdict:
        return ComparisonFloorVerdict(allowed, reason, arm_a_device, arm_b_device, is_cross)

    if is_cross and scope in _SAME_DEVICE_SCOPES:
        return verdict(
            False,
            "arXiv:2612.01085v1 Study B: cross-device comparison (e.g. MI210 vs EPYC) "
            "cannot be judged against a single-device A/A floor "
            "(0-0.013% same-device vs 3.8-5.0% cross-device variance).",
        )
    if is_cross and cross_device_floor_pct is None:
        return verdict(
            False,
            "Cross-device comparison requires an explicit cross-device floor "
            "measurement or a paired cross-device control.",
        )
    if not is_cross and same_device_aa_floor_pct is None:
        return verdict(
            False,
            "Same-device comparison requires a measured same-device A/A flip-rate floor with n.",
        )
    return verdict(True, "floor provenance sufficient for comparison scope")


def _dotted(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return list(reversed(parts))
    return None


def _scan_file(path: Path) -> list[GlobalRngViolation]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in ("random", "numpy", "numpy.random"):
                    if a.asname:
                        aliases[a.asname] = a.name
                    else:
                        root = a.name.split(".")[0]
                        aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module in ("random", "numpy", "numpy.random"):
                for a in node.names:
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    out: list[GlobalRngViolation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        parts = _dotted(node.func)
        if not parts or parts[0] not in aliases:
            continue
        canon = aliases[parts[0]].split(".") + parts[1:]
        flagged = False
        if canon[0] == "random" and len(canon) == 2:
            flagged = canon[1] != "Random"
        elif canon[:2] == ["numpy", "random"] and len(canon) == 3:
            flagged = canon[2] not in _NUMPY_RANDOM_ALLOWED
        if flagged:
            out.append(GlobalRngViolation(str(path), node.lineno, ".".join(parts)))
    return out


def find_global_rng_mutations(paths: Iterable[Path]) -> list[GlobalRngViolation]:
    violations: list[GlobalRngViolation] = []
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        for f in files:
            if f.suffix == ".py" and f.is_file():
                violations.extend(_scan_file(f))
    return violations
