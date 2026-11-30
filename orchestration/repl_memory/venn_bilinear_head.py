"""Venn rank-16 BilinearHead outcome compiler for MemRL episodic routing (MEMRL-VENN-BILINEAR-HEAD-1).

Clean-room NumPy/SciPy port of the compiled outcome head and grouped-CV
debiased-ECE calibration gate from ``markrussinovich/venn-vdm`` (MIT,
``venn/heads/outcome.py``, ``venn/heads/family.py``, ``venn/heads/calibration.py``),
adapted for EPYC's EmbeddingGemma-2 (``d=768``) episodic memory stores.

Architecture (exact Venn outcome-head parameter count):
    ``logits(x, O) = (x @ U) @ (O @ V).T + b``
    where ``U`` has shape ``(state_dim, rank)``, ``V`` has shape
    ``(option_dim, rank)``, and ``b`` is a scalar shared bias.
    For Venn's canonical 3-field EmbeddingGemma-2 state (``state_dim = 3 * 768 = 2304``),
    EmbeddingGemma-2 option vector (``option_dim = 768``), and ``rank = 16``:
        ``2304 * 16 + 768 * 16 + 1 = 36,864 + 12,288 + 1 = 49,153`` parameters.
    With 3 one-hot option vectors (``option_dim = 3``):
        ``2304 * 16 + 3 * 16 + 1 = 36,913`` parameters.

Strict advisory-only contract:
    Venn's red-team audit proves frozen embedding heads exhibit up to 75%
    instruction-conflict flips and 50% numeric-comparison flips. This module
    therefore enforces a hard non-bypassable boundary: EVERY scoring and
    recommendation entry point unconditionally refuses security, guardrail,
    containment, authentication/authorization, eBPF/Landlock/seccomp, and
    authoritative enforcement callers with ``SecurityCallerRefusedError``.

Feature flag:
    Gated behind ``features().venn_bilinear_head`` (default ``False`` in both
    test and production). When the flag is off, live routing and typed-decision
    callers take zero BilinearHead work and remain byte-identical to incumbent
    KNN/rules routing.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

__all__ = [
    "AWR_WEIGHT_CLIP",
    "CALIBRATION_ECE_UPPER_BOUND",
    "CALIBRATION_MIN_REPORT_ITEMS",
    "CHUNK_SIZE",
    "DEFAULT_OPTION_DIM",
    "DEFAULT_RANK",
    "DEFAULT_STATE_DIM",
    "DEFAULT_STATE_FIELDS",
    "EMBEDDING_GEMMA2_DIM",
    "FORBIDDEN_SECURITY_CALLER_TOKENS",
    "MINIMUM_CASES",
    "OBJECTIVES",
    "VENN_CANONICAL_PARAM_COUNT",
    "BilinearHead",
    "CalibrationGateResult",
    "CompiledVennOutcomeHead",
    "SecurityCallerRefusedError",
    "VennAdvisoryScore",
    "advantage_weights",
    "chunk_split",
    "compile_venn_bilinear_head",
    "debiased_ece",
    "debiased_ece_interval",
    "evaluate_calibration_gate",
    "export_episodic_records",
    "fit_outcome_head",
    "fit_temperature",
    "grouped_cv_folds",
    "memory_policy_knn",
    "score_with_venn_flag",
    "softmax_temperature",
    "validate_advisory_caller",
]

EMBEDDING_GEMMA2_DIM = 768
DEFAULT_STATE_FIELDS = 3
DEFAULT_STATE_DIM = DEFAULT_STATE_FIELDS * EMBEDDING_GEMMA2_DIM  # 2,304
DEFAULT_OPTION_DIM = EMBEDDING_GEMMA2_DIM  # 768
DEFAULT_RANK = 16
VENN_CANONICAL_PARAM_COUNT = (
    DEFAULT_STATE_DIM * DEFAULT_RANK + DEFAULT_OPTION_DIM * DEFAULT_RANK + 1
)  # 49,153

CHUNK_SIZE = 64  # insertion-order cases per split unit (prevents temporal leakage)
MINIMUM_CASES = 5 * CHUNK_SIZE  # 320
OBJECTIVES = ("bc", "awr")
AWR_WEIGHT_CLIP = 20.0
CALIBRATION_MIN_REPORT_ITEMS = 500
CALIBRATION_ECE_UPPER_BOUND = 0.05
DEFAULT_WEIGHT_DECAYS = (1e-3, 1e-2, 1e-1)

# Non-bypassable security/guardrail/containment caller denylist.
FORBIDDEN_SECURITY_CALLER_TOKENS: frozenset[str] = frozenset(
    {
        "security",
        "guardrail",
        "guardrails",
        "guard",
        "containment",
        "firewall",
        "sandbox",
        "auth",
        "authn",
        "authz",
        "authorization",
        "authentication",
        "permission",
        "permissions",
        "access_control",
        "policy_enforce",
        "enforcement",
        "enforcer",
        "ebpf",
        "landlock",
        "seccomp",
        "broker",
        "exfil",
        "exfiltration",
        "egress",
        "taint",
        "redaction",
        "credential",
        "injection",
        "moderation",
        "safety",
        "privacy",
        "trust_boundary",
        "compliance",
        "content_filter",
        "jailbreak",
        "waf",
        "dlp",
        "acl",
    }
)

_FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "src.security",
    "src.guardrails",
    "src.containment",
    "src.broker",
    "security.",
    "guardrails.",
    "containment.",
)

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


class SecurityCallerRefusedError(PermissionError):
    """Raised unconditionally when a security, guardrail, containment, or authoritative caller
    attempts to invoke Venn ``BilinearHead``.

    Venn heads are strictly advisory-only routing/precedent scorers and must NEVER
    serve as security, authorization, guardrail, or containment decision boundaries.
    """


@dataclass(frozen=True)
class CalibrationGateResult:
    """Result of Venn's grouped-CV / held-out debiased-ECE calibration gate."""

    ece: float
    ci95: tuple[float, float]
    n_items: int
    min_report_items: int
    ece_upper_bound: float
    calibrated: bool
    additional_report_items_needed: int


@dataclass(frozen=True)
class VennAdvisoryScore:
    """Strictly non-authoritative advisory score returned by ``BilinearHead``."""

    choice: str
    choice_index: int
    probabilities: Mapping[str, float]
    logits: Mapping[str, float]
    confidence: float
    temperature: float
    calibrated: bool
    latency_ms: float
    head_sha256: str
    caller: str
    purpose: str
    advisory_only: bool = True
    authoritative: bool = False


def _extract_tokens(text: str) -> set[str]:
    lowered = text.strip().lower()
    raw_tokens = {tok for tok in _TOKEN_SPLIT_RE.split(lowered) if tok}
    # Also include underscore-joined substrings for compound tokens like access_control.
    normalized = lowered.replace("-", "_")
    return raw_tokens | {normalized}


def _matches_forbidden_security_label(text: str) -> str | None:
    lowered = text.strip().lower().replace("-", "_")
    tokens = _extract_tokens(text)
    for forbidden in FORBIDDEN_SECURITY_CALLER_TOKENS:
        if forbidden in tokens or forbidden in lowered:
            return forbidden
    return None


def validate_advisory_caller(
    caller: str,
    *,
    purpose: str = "advisory_routing",
    authoritative: bool = False,
    domain: str | None = None,
    inspect_stack: bool = True,
) -> None:
    """Enforce the strict advisory-only contract; fail closed for security callers.

    Unconditionally raises ``SecurityCallerRefusedError`` if:
      * ``authoritative`` is truthy (Venn is strictly non-authoritative),
      * ``caller`` is missing/blank (anonymous callers cannot prove non-security scope),
      * any of ``caller``, ``purpose``, or ``domain`` matches security, guardrail,
        containment, auth, sandbox, eBPF/Landlock/seccomp, or enforcement tokens, or
      * a non-test call-stack frame originates from a security/guardrail/containment module.
    """
    if authoritative:
        raise SecurityCallerRefusedError(
            "Venn BilinearHead is strictly advisory-only and refuses authoritative=True callers"
        )
    if not isinstance(caller, str) or not caller.strip():
        raise SecurityCallerRefusedError(
            "Venn BilinearHead requires an explicit non-empty advisory caller identity"
        )
    if not isinstance(purpose, str) or not purpose.strip():
        raise SecurityCallerRefusedError(
            "Venn BilinearHead requires an explicit non-empty advisory purpose"
        )

    fields_to_check: list[tuple[str, str]] = [("caller", caller), ("purpose", purpose)]
    if domain is not None:
        if not isinstance(domain, str) or not domain.strip():
            raise SecurityCallerRefusedError("Venn BilinearHead domain must be a non-empty string")
        fields_to_check.append(("domain", domain))

    for field_name, value in fields_to_check:
        hit = _matches_forbidden_security_label(value)
        if hit is not None:
            raise SecurityCallerRefusedError(
                f"Venn BilinearHead refused {field_name}={value!r} (matched forbidden "
                f"security/guardrail/containment boundary token {hit!r}): strictly advisory-only"
            )

    if inspect_stack:
        frame = inspect.currentframe()
        try:
            cursor = frame.f_back if frame is not None else None
            depth = 0
            while cursor is not None and depth < 16:
                mod_name = str(cursor.f_globals.get("__name__", ""))
                if (
                    mod_name
                    and not mod_name.startswith(("tests.", "test_", "_pytest", "pytest"))
                    and any(mod_name.startswith(prefix) for prefix in _FORBIDDEN_MODULE_PREFIXES)
                ):
                    raise SecurityCallerRefusedError(
                        f"Venn BilinearHead refused invocation from security/containment module "
                        f"{mod_name!r}: strictly advisory-only"
                    )
                cursor = cursor.f_back
                depth += 1
        finally:
            del frame


def softmax_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over the last axis at ``temperature``."""
    arr = np.asarray(logits, dtype=np.float64)
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    scaled = arr / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _normalize_state_input(x: np.ndarray, expected_state_dim: int) -> tuple[np.ndarray, bool]:
    """Coerce ``x`` to float32 ``(batch, state_dim)``; supports 3-field ``(..., 3, 768)``."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != expected_state_dim:
            raise ValueError(
                f"state vector dimension mismatch: expected {expected_state_dim}, got {arr.shape[0]}"
            )
        return arr.reshape(1, expected_state_dim), True
    if arr.ndim == 2:
        if arr.shape[1] == expected_state_dim:
            return arr, False
        if arr.size == expected_state_dim:
            return arr.reshape(1, expected_state_dim), True
        raise ValueError(
            f"state matrix dimension mismatch: expected (*, {expected_state_dim}), got {arr.shape}"
        )
    if arr.ndim == 3 and arr.shape[1] * arr.shape[2] == expected_state_dim:
        return arr.reshape(arr.shape[0], expected_state_dim), False
    raise ValueError(
        f"unsupported state array shape {arr.shape} for state_dim={expected_state_dim}"
    )


class BilinearHead:
    """Rank-``rank`` bilinear outcome head: ``left(x) @ right(o).T + bias``.

    Pure NumPy float32 implementation matching ``venn/heads/outcome.py::BilinearHead``.
    For default EmbeddingGemma-2 3-field state (``2304``) × option (``768``) × ``rank=16``,
    total trainable parameter count is exactly ``49,153``.
    """

    def __init__(
        self,
        state_dim: int = DEFAULT_STATE_DIM,
        option_dim: int = DEFAULT_OPTION_DIM,
        rank: int = DEFAULT_RANK,
        *,
        seed: int = 0,
    ) -> None:
        if state_dim < 1 or option_dim < 1 or rank < 1:
            raise ValueError("state_dim, option_dim, and rank must be >= 1")
        self.state_dim = int(state_dim)
        self.option_dim = int(option_dim)
        self.rank = int(rank)

        rng = np.random.default_rng(seed)
        # Match PyTorch nn.Linear Kaiming uniform bound 1 / sqrt(in_features).
        left_bound = 1.0 / math.sqrt(self.state_dim)
        right_bound = 1.0 / math.sqrt(self.option_dim)
        self.left_weight: np.ndarray = rng.uniform(
            -left_bound, left_bound, size=(self.state_dim, self.rank)
        ).astype(np.float32)
        self.right_weight: np.ndarray = rng.uniform(
            -right_bound, right_bound, size=(self.option_dim, self.rank)
        ).astype(np.float32)
        self.bias: np.ndarray = np.zeros((), dtype=np.float32)

        self._options: tuple[str, ...] = ()
        self._option_vectors: np.ndarray | None = None
        self._projected_options_T: np.ndarray | None = None
        self.temperature: float = 1.0
        self.calibrated: bool = False
        self._cached_digest: str | None = None

    @property
    def param_count(self) -> int:
        """Exact scalar parameter count (``state_dim * rank + option_dim * rank + 1``)."""
        return int(self.left_weight.size + self.right_weight.size + self.bias.size)

    @property
    def options(self) -> tuple[str, ...]:
        return self._options

    @property
    def option_vectors(self) -> np.ndarray | None:
        return self._option_vectors

    def _invalidate_caches(self) -> None:
        self._cached_digest = None
        if self._option_vectors is not None:
            self._projected_options_T = np.ascontiguousarray(
                (self._option_vectors @ self.right_weight).T, dtype=np.float32
            )
        else:
            self._projected_options_T = None

    def bind_options(
        self,
        options: Sequence[str],
        option_vectors: np.ndarray,
    ) -> None:
        """Bind static option names + embeddings and pre-project ``O @ V`` for sub-ms CPU scoring."""
        opt_names = tuple(str(o) for o in options)
        opt_vecs = np.ascontiguousarray(option_vectors, dtype=np.float32)
        if opt_vecs.ndim != 2 or opt_vecs.shape != (len(opt_names), self.option_dim):
            raise ValueError(
                f"option_vectors must have shape ({len(opt_names)}, {self.option_dim}), "
                f"got {opt_vecs.shape}"
            )
        if not np.isfinite(opt_vecs).all():
            raise ValueError("option_vectors must be finite")
        self._options = opt_names
        self._option_vectors = opt_vecs
        self._projected_options_T = np.ascontiguousarray(
            (opt_vecs @ self.right_weight).T, dtype=np.float32
        )

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "left_weight": self.left_weight.copy(),
            "right_weight": self.right_weight.copy(),
            "bias": self.bias.copy(),
        }

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        lw = np.asarray(state["left_weight"], dtype=np.float32)
        rw = np.asarray(state["right_weight"], dtype=np.float32)
        b = np.asarray(state["bias"], dtype=np.float32).reshape(())
        if lw.shape != (self.state_dim, self.rank):
            raise ValueError(f"left_weight shape mismatch: {lw.shape}")
        if rw.shape != (self.option_dim, self.rank):
            raise ValueError(f"right_weight shape mismatch: {rw.shape}")
        self.left_weight = np.ascontiguousarray(lw)
        self.right_weight = np.ascontiguousarray(rw)
        self.bias = b
        self._invalidate_caches()

    def digest(self) -> str:
        if self._cached_digest is None:
            h = hashlib.sha256()
            h.update(self.left_weight.tobytes())
            h.update(self.right_weight.tobytes())
            h.update(self.bias.tobytes())
            self._cached_digest = h.hexdigest()
        return self._cached_digest

    def forward_logits(
        self,
        x: np.ndarray,
        option_vectors: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute raw bilinear logits ``(x @ U) @ (O @ V).T + b``."""
        x_mat, single = _normalize_state_input(x, self.state_dim)
        left_proj = x_mat @ self.left_weight  # (B, rank)
        if option_vectors is None:
            if self._projected_options_T is None:
                raise ValueError("no option_vectors supplied and no static options bound")
            logits = left_proj @ self._projected_options_T + self.bias
        else:
            opt_vecs = np.asarray(option_vectors, dtype=np.float32)
            if opt_vecs.ndim != 2 or opt_vecs.shape[1] != self.option_dim:
                raise ValueError(
                    f"option_vectors must have shape (K, {self.option_dim}), got {opt_vecs.shape}"
                )
            right_proj = opt_vecs @ self.right_weight  # (K, rank)
            logits = left_proj @ right_proj.T + self.bias
        return logits[0] if single else logits

    def score(
        self,
        x: np.ndarray,
        *,
        caller: str,
        purpose: str = "advisory_routing",
        authoritative: bool = False,
        domain: str | None = None,
        option_names: Sequence[str] | None = None,
        option_vectors: np.ndarray | None = None,
        temperature: float | None = None,
    ) -> VennAdvisoryScore:
        """Score one state vector offline on CPU under the strict advisory-only contract."""
        validate_advisory_caller(
            caller, purpose=purpose, authoritative=authoritative, domain=domain
        )
        t0 = time.perf_counter()
        if option_vectors is not None:
            names = tuple(option_names) if option_names is not None else tuple(
                f"option_{i}" for i in range(len(option_vectors))
            )
            logits_1d = self.forward_logits(x, option_vectors)
        else:
            if not self._options or self._projected_options_T is None:
                raise ValueError("BilinearHead has no bound options; pass option_vectors or call bind_options()")
            names = self._options
            # Fast single-vector path avoids reshaping overhead on CPU hot path.
            arr = np.asarray(x, dtype=np.float32)
            if arr.ndim == 1 and arr.shape[0] == self.state_dim:
                logits_1d = (arr @ self.left_weight) @ self._projected_options_T + self.bias
            else:
                logits_1d = self.forward_logits(arr, None)
        if logits_1d.ndim != 1:
            if logits_1d.shape[0] != 1:
                raise ValueError("score() expects a single state vector; use score_batch() for batches")
            logits_1d = logits_1d[0]

        eff_t = self.temperature if temperature is None else float(temperature)
        probs_1d = softmax_temperature(logits_1d, eff_t)
        best_idx = int(np.argmax(probs_1d))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return VennAdvisoryScore(
            choice=names[best_idx],
            choice_index=best_idx,
            probabilities={names[i]: float(probs_1d[i]) for i in range(len(names))},
            logits={names[i]: float(logits_1d[i]) for i in range(len(names))},
            confidence=float(probs_1d[best_idx]),
            temperature=eff_t,
            calibrated=bool(self.calibrated),
            latency_ms=latency_ms,
            head_sha256=self.digest(),
            caller=caller,
            purpose=purpose,
            advisory_only=True,
            authoritative=False,
        )

    def score_batch(
        self,
        x: np.ndarray,
        *,
        caller: str,
        purpose: str = "advisory_routing",
        authoritative: bool = False,
        domain: str | None = None,
        option_vectors: np.ndarray | None = None,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Return calibrated option probabilities ``(B, K)`` under strict advisory-only check."""
        validate_advisory_caller(
            caller, purpose=purpose, authoritative=authoritative, domain=domain
        )
        logits = self.forward_logits(x, option_vectors)
        eff_t = self.temperature if temperature is None else float(temperature)
        return softmax_temperature(logits, eff_t)

    def save(self, path: str | Path, *, report: Mapping[str, Any] | None = None) -> Path:
        """Persist weights, option bindings, calibration temperature, and report as ``.npz``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "state_dim": self.state_dim,
            "option_dim": self.option_dim,
            "rank": self.rank,
            "options": list(self._options),
            "temperature": float(self.temperature),
            "calibrated": bool(self.calibrated),
            "sha256": self.digest(),
            "report": dict(report) if report is not None else None,
        }
        payload: dict[str, Any] = {
            "left_weight": self.left_weight,
            "right_weight": self.right_weight,
            "bias": self.bias,
            "meta_json": np.array(json.dumps(meta, sort_keys=True), dtype=np.str_),
        }
        if self._option_vectors is not None:
            payload["option_vectors"] = self._option_vectors
        np.savez_compressed(out, **payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> tuple[BilinearHead, dict[str, Any]]:
        """Load a persisted ``.npz`` head safely (``allow_pickle=False``)."""
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            head = cls(
                state_dim=int(meta["state_dim"]),
                option_dim=int(meta["option_dim"]),
                rank=int(meta["rank"]),
            )
            head.load_state_dict(
                {
                    "left_weight": data["left_weight"],
                    "right_weight": data["right_weight"],
                    "bias": data["bias"],
                }
            )
            head.temperature = float(meta.get("temperature", 1.0))
            head.calibrated = bool(meta.get("calibrated", False))
            if "option_vectors" in data and meta.get("options"):
                head.bind_options(meta["options"], data["option_vectors"])
            if meta.get("sha256") and head.digest() != meta["sha256"]:
                raise ValueError("BilinearHead SHA-256 mismatch on load")
        return head, meta


# ── Splitting, KNN baseline, AWR weights, and offline AdamW training ──────


def chunk_split(
    count: int,
    seed: int,
    *,
    chunk: int = CHUNK_SIZE,
    shares: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> np.ndarray:
    """Assign insertion-order chunks of episodic cases to slices 0/1/2 (train/early-stop/report).

    Ported from ``venn/heads/outcome.py::chunk_split`` so neighboring episodic rows
    never leak across train and evaluation splits.
    """
    if count <= 0:
        return np.zeros((0,), dtype=np.int8)
    chunks = int(math.ceil(count / chunk))
    order = np.random.default_rng(seed).permutation(chunks)
    bounds = np.cumsum([int(round(chunks * share)) for share in shares[:-1]])
    assignment = np.empty(chunks, dtype=np.int8)
    assignment[order[: bounds[0]]] = 0
    assignment[order[bounds[0] : bounds[1]]] = 1
    assignment[order[bounds[1] :]] = 2
    return np.repeat(assignment, chunk)[:count]


def export_episodic_records(
    rows: Iterable[Mapping[str, Any] | Any],
    options: Sequence[str],
    *,
    seed: int = 0,
    chunk: int = CHUNK_SIZE,
    min_cases: int = MINIMUM_CASES,
) -> dict[str, np.ndarray]:
    """Export episodic rows into finite NumPy arrays with insertion-order chunked splits.

    Accepts either dicts (``{"embedding"|"state", "action", "outcome"|"q_value", "group"?}``)
    or ``MemoryEntry``-like objects with ``.embedding``, ``.action``, ``.q_value`` attributes.
    """
    option_to_idx = {str(opt): idx for idx, opt in enumerate(options)}
    per_option: list[list[tuple[np.ndarray, float, Any]]] = [[] for _ in options]
    for row_idx, row in enumerate(rows):
        if isinstance(row, Mapping):
            raw_x = row.get("state") if "state" in row else row.get("embedding")
            action_raw = row.get("action")
            outcome_raw = row.get("outcome", row.get("q_value"))
            group_raw = row.get("group", row_idx // max(chunk, 1))
        else:
            raw_x = getattr(row, "embedding", None)
            action_raw = getattr(row, "action", None)
            outcome_raw = getattr(row, "q_value", None)
            group_raw = getattr(row, "session_id", row_idx // max(chunk, 1))
        if raw_x is None or action_raw is None or outcome_raw is None:
            continue
        action_key = str(action_raw).split(",")[0].split(":")[0].strip()
        if action_key not in option_to_idx:
            if str(action_raw) in option_to_idx:
                action_key = str(action_raw)
            else:
                continue
        vec = np.asarray(raw_x, dtype=np.float32).reshape(-1)
        out_val = float(outcome_raw)
        if not np.isfinite(vec).all() or not math.isfinite(out_val):
            raise ValueError("Exported episodic cases must have finite vectors and outcomes")
        per_option[option_to_idx[action_key]].append((vec, out_val, group_raw))

    xs, actions, outcomes, splits, groups = [], [], [], [], []
    for opt_idx, bucket in enumerate(per_option):
        if not bucket:
            continue
        mat = np.stack([item[0] for item in bucket], axis=0).astype(np.float32)
        vals = np.array([item[1] for item in bucket], dtype=np.float32)
        grps = np.array([item[2] for item in bucket], dtype=object)
        xs.append(mat)
        actions.append(np.full(len(bucket), opt_idx, dtype=np.int64))
        outcomes.append(vals)
        splits.append(chunk_split(len(bucket), seed * 7 + opt_idx, chunk=chunk))
        groups.append(grps)

    total = sum(len(x) for x in xs)
    if total < min_cases:
        raise ValueError(f"Compiling a Venn BilinearHead needs at least {min_cases} stored cases, got {total}")

    split = np.concatenate(splits)
    if len(np.unique(split)) < 3:
        sizes = [
            min(chunk, len(keys) - begin)
            for keys in xs
            for begin in range(0, len(keys), chunk)
        ]
        assignment = chunk_split(len(sizes) * chunk, seed, chunk=chunk)[::chunk]
        split = np.repeat(assignment, sizes)

    return {
        "x": np.concatenate(xs, axis=0),
        "action": np.concatenate(actions, axis=0),
        "outcome": np.concatenate(outcomes, axis=0),
        "split": split.astype(np.int8),
        "group": np.concatenate(groups, axis=0),
    }


def memory_policy_knn(
    train_x: np.ndarray,
    train_actions: np.ndarray,
    train_outcomes: np.ndarray,
    query_x: np.ndarray,
    n_options: int,
    *,
    k: int = 11,
    goal: str = "maximize",
    unsupported_value: float | None = None,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized cosine-KNN memory policy matching ``venn/heads/outcome.py::memory_policy``.

    For each query vector:
      * Per option ``o``, finds up to ``k`` nearest training vectors with ``action == o``
        and averages their outcomes as that option's KNN utility.
      * ``greedy`` is ``argmax_o(sign * utility[o])``.
      * ``baseline`` is the mean outcome of the overall ``k`` nearest training neighbors
        across all options (the exact Venn AWR baseline).
    """
    if goal not in ("maximize", "minimize"):
        raise ValueError(f"goal must be 'maximize' or 'minimize', got {goal!r}")
    sign = 1.0 if goal == "maximize" else -1.0

    tr_x = np.asarray(train_x, dtype=np.float32)
    tr_act = np.asarray(train_actions, dtype=np.int64)
    tr_out = np.asarray(train_outcomes, dtype=np.float32)
    q_x = np.asarray(query_x, dtype=np.float32)

    tr_norms = np.linalg.norm(tr_x, axis=1, keepdims=True)
    tr_unit = tr_x / np.maximum(tr_norms, 1e-8)
    q_norms = np.linalg.norm(q_x, axis=1, keepdims=True)
    q_unit = q_x / np.maximum(q_norms, 1e-8)

    opt_indices = [np.flatnonzero(tr_act == o) for o in range(n_options)]
    opt_units = [tr_unit[idx] for idx in opt_indices]
    opt_outs = [tr_out[idx] for idx in opt_indices]

    n_q = len(q_x)
    greedy = np.zeros(n_q, dtype=np.int64)
    utilities = np.full((n_q, n_options), np.nan, dtype=np.float32)
    baseline = np.zeros(n_q, dtype=np.float32)
    k_all = min(k, len(tr_x))

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        qb = q_unit[start:end]

        # Overall top-k nearest training neighbors for AWR baseline.
        if k_all > 0:
            sim_all = qb @ tr_unit.T  # (B, N_tr)
            if k_all < sim_all.shape[1]:
                top_idx = np.argpartition(-sim_all, k_all - 1, axis=1)[:, :k_all]
            else:
                top_idx = np.broadcast_to(np.arange(sim_all.shape[1]), (end - start, sim_all.shape[1]))
            baseline[start:end] = tr_out[top_idx].mean(axis=1)

        # Per-option top-k mean outcome utilities.
        scores = np.full((end - start, n_options), -np.inf, dtype=np.float32)
        for o in range(n_options):
            ou = opt_units[o]
            oo = opt_outs[o]
            if len(ou) == 0:
                if unsupported_value is not None:
                    utilities[start:end, o] = float(unsupported_value)
                    scores[:, o] = sign * float(unsupported_value)
                continue
            sim_o = qb @ ou.T
            ko = min(k, len(ou))
            if ko < len(ou):
                idx_o = np.argpartition(-sim_o, ko - 1, axis=1)[:, :ko]
                mean_o = oo[idx_o].mean(axis=1)
            else:
                mean_o = np.full(end - start, float(oo.mean()), dtype=np.float32)
            utilities[start:end, o] = mean_o
            scores[:, o] = sign * mean_o

        finite_any = np.isfinite(scores).any(axis=1)
        best = np.argmax(scores, axis=1)
        greedy[start:end] = np.where(finite_any, best, 0)

    return greedy, utilities, baseline


def advantage_weights(
    outcomes: np.ndarray,
    baseline: np.ndarray,
    train_mask: np.ndarray,
    *,
    clip: float = AWR_WEIGHT_CLIP,
    goal: str = "maximize",
) -> tuple[np.ndarray, float]:
    """Venn AWR sample weights ``min(exp(sign * (outcome - baseline) / tau), clip)``."""
    if goal not in ("maximize", "minimize"):
        raise ValueError(f"goal must be 'maximize' or 'minimize', got {goal!r}")
    out_arr = np.asarray(outcomes, dtype=np.float64)
    base_arr = np.asarray(baseline, dtype=np.float64)
    mask = np.asarray(train_mask, dtype=bool)
    tau = float(np.std(out_arr[mask])) if mask.any() else 1.0
    if not math.isfinite(tau) or tau <= 1e-12:
        tau = 1.0
    sign = 1.0 if goal == "maximize" else -1.0
    exponent = np.clip(sign * (out_arr - base_arr) / tau, -50.0, 50.0)
    weights = np.minimum(np.exp(exponent), float(clip)).astype(np.float32)
    return weights, tau


def _weighted_cross_entropy_and_grad(
    head: BilinearHead,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    option_vectors: np.ndarray,
    w_batch: np.ndarray | None,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact weighted cross-entropy loss and analytic gradients for ``BilinearHead``."""
    left = x_batch @ head.left_weight  # (B, r)
    right = option_vectors @ head.right_weight  # (K, r)
    logits = left @ right.T + head.bias  # (B, K)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    probs = np.exp(log_probs)

    n = len(y_batch)
    nll = -log_probs[np.arange(n), y_batch]
    if w_batch is None:
        total_w = float(n)
        loss_sum = float(np.sum(nll))
        scale = np.full(n, 1.0 / max(total_w, 1e-9), dtype=np.float32)
    else:
        w64 = w_batch.astype(np.float64)
        total_w = float(np.sum(w64))
        loss_sum = float(np.sum(nll * w64))
        scale = (w64 / max(total_w, 1e-9)).astype(np.float32)

    dz = probs.astype(np.float32)
    dz[np.arange(n), y_batch] -= 1.0
    dz *= scale[:, None]  # (B, K)

    d_left = dz @ right  # (B, r)
    d_right = dz.T @ left  # (K, r)
    grad_u = x_batch.T @ d_left  # (d_s, r)
    grad_v = option_vectors.T @ d_right  # (d_o, r)
    grad_b = np.asarray(np.sum(dz), dtype=np.float32)
    return loss_sum, total_w, grad_u, grad_v, grad_b


def _eval_weighted_loss(
    head: BilinearHead,
    x: np.ndarray,
    y: np.ndarray,
    option_vectors: np.ndarray,
    weights: np.ndarray | None,
    batch_size: int = 1024,
) -> float:
    total_loss = 0.0
    total_w = 0.0
    right = option_vectors @ head.right_weight
    for start in range(0, len(x), batch_size):
        end = min(start + batch_size, len(x))
        xb = x[start:end]
        yb = y[start:end]
        logits = (xb @ head.left_weight) @ right.T + head.bias
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        nll = -log_probs[np.arange(end - start), yb]
        if weights is None:
            total_loss += float(np.sum(nll))
            total_w += float(end - start)
        else:
            wb = weights[start:end].astype(np.float64)
            total_loss += float(np.sum(nll * wb))
            total_w += float(np.sum(wb))
    return total_loss / max(total_w, 1e-9)


def fit_outcome_head(
    records: Mapping[str, np.ndarray],
    labels: np.ndarray,
    option_vectors: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    seed: int = 0,
    rank: int = DEFAULT_RANK,
    max_epochs: int = 25,
    patience: int = 4,
    batch_size: int = 256,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    warm_start: Mapping[str, np.ndarray] | None = None,
) -> tuple[BilinearHead, dict[str, Any]]:
    """Train ``BilinearHead`` offline via decoupled AdamW with early stopping on ``split == 1``.

    Returns ``(head, report)``. Restores the checkpoint with lowest early-stop loss.
    """
    split = np.asarray(records["split"], dtype=np.int64)
    if max_epochs < 1 or any(not np.any(split == s) for s in range(3)):
        raise ValueError(
            "Outcome fitting needs max_epochs >= 1 and nonempty train (0), early_stop (1), and report (2) slices"
        )
    started = time.perf_counter()
    x = np.ascontiguousarray(records["x"], dtype=np.float32)
    action = np.asarray(records["action"], dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    opt_vecs = np.ascontiguousarray(option_vectors, dtype=np.float32)
    w = None if weights is None else np.asarray(weights, dtype=np.float32)

    head = BilinearHead(x.shape[1], opt_vecs.shape[1], rank=rank, seed=seed)
    if warm_start is not None:
        head.load_state_dict(warm_start)

    slices = {s: np.flatnonzero(split == s) for s in range(3)}
    tr_idx, val_idx, rep_idx = slices[0], slices[1], slices[2]

    # Decoupled AdamW moments.
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_u = np.zeros_like(head.left_weight)
    v_u = np.zeros_like(head.left_weight)
    m_v = np.zeros_like(head.right_weight)
    v_v = np.zeros_like(head.right_weight)
    m_b = np.zeros_like(head.bias)
    v_b = np.zeros_like(head.bias)
    step = 0

    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_state = head.state_dict()
    since = 0
    history: list[float] = []
    epochs_run = 0

    for epoch in range(max_epochs):
        order = tr_idx[rng.permutation(len(tr_idx))]
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            wb = None if w is None else w[rows]
            _, _, grad_u, grad_v, grad_b = _weighted_cross_entropy_and_grad(
                head, x[rows], y[rows], opt_vecs, wb
            )
            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step

            # Decoupled weight decay on matrix parameters U and V.
            head.left_weight *= 1.0 - lr * weight_decay
            m_u = beta1 * m_u + (1.0 - beta1) * grad_u
            v_u = beta2 * v_u + (1.0 - beta2) * (grad_u * grad_u)
            head.left_weight -= lr * (m_u / bc1) / (np.sqrt(v_u / bc2) + eps)

            head.right_weight *= 1.0 - lr * weight_decay
            m_v = beta1 * m_v + (1.0 - beta1) * grad_v
            v_v = beta2 * v_v + (1.0 - beta2) * (grad_v * grad_v)
            head.right_weight -= lr * (m_v / bc1) / (np.sqrt(v_v / bc2) + eps)

            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
            head.bias = (head.bias - lr * (m_b / bc1) / (np.sqrt(v_b / bc2) + eps)).astype(
                np.float32
            )

        early_loss = _eval_weighted_loss(
            head, x[val_idx], y[val_idx], opt_vecs, None if w is None else w[val_idx]
        )
        history.append(float(early_loss))
        epochs_run = epoch + 1
        if early_loss < best_val - 1e-6:
            best_val = early_loss
            best_state = head.state_dict()
            since = 0
        else:
            since += 1
            if since >= patience:
                break

    head.load_state_dict(best_state)

    losses = {
        "train": _eval_weighted_loss(
            head, x[tr_idx], y[tr_idx], opt_vecs, None if w is None else w[tr_idx]
        ),
        "early_stop": _eval_weighted_loss(
            head, x[val_idx], y[val_idx], opt_vecs, None if w is None else w[val_idx]
        ),
        "report": _eval_weighted_loss(
            head, x[rep_idx], y[rep_idx], opt_vecs, None if w is None else w[rep_idx]
        ),
    }
    rep_logits = head.forward_logits(x[rep_idx], opt_vecs)
    rep_guess = np.argmax(rep_logits, axis=1)
    losses["report_agreement_with_labels"] = float(np.mean(rep_guess == y[rep_idx]))
    losses["report_agreement_with_stored_option"] = float(np.mean(rep_guess == action[rep_idx]))

    report = {
        "parameters": head.param_count,
        "rank": rank,
        "epochs": epochs_run,
        "early_stop_history": history,
        "losses": losses,
        "weighted": w is not None,
        "warm_start": warm_start is not None,
        "records": {
            "total": int(len(x)),
            "train": int(len(tr_idx)),
            "early_stop": int(len(val_idx)),
            "report": int(len(rep_idx)),
        },
        "hyperparameters": {
            "max_epochs": max_epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
        },
        "seconds": time.perf_counter() - started,
    }
    return head, report


# ── Calibration & Grouped-CV Debiased-ECE Gate (venn/heads/family.py) ────


def debiased_ece(probs: np.ndarray, targets: np.ndarray, *, bins: int = 15) -> float:
    """Return Venn's variance-debiased ECE of ``probs`` against integer ``targets``."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if len(p) == 0:
        return 0.0
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    groups = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    result = 0.0
    for b in range(bins):
        selected = groups == b
        count = int(selected.sum())
        if count:
            accuracy = float(correct[selected].mean())
            conf_mean = float(confidence[selected].mean())
            variance = accuracy * (1.0 - accuracy) / max(count - 1, 1)
            result += (count / len(p)) * math.sqrt(max((accuracy - conf_mean) ** 2 - variance, 0.0))
    return float(result)


def debiased_ece_interval(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    seed: int = 0,
    repeats: int = 500,
    groups: Sequence[Any] | np.ndarray | None = None,
    bins: int = 15,
) -> tuple[float, list[float]]:
    """Return ``(debiased_ece, [ci95_low, ci95_high])`` via (group-)clustered bootstrap."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    point = debiased_ece(p, y, bins=bins)
    if len(p) == 0 or repeats <= 0:
        return point, [point, point]
    rng = np.random.default_rng(seed)
    positions = None
    if groups is not None:
        g_arr = np.asarray(groups)
        _, inv = np.unique(g_arr, return_inverse=True)
        n_groups = int(inv.max()) + 1
        positions = [np.flatnonzero(inv == g) for g in range(n_groups)]
    draws = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        if positions is None:
            idx = rng.integers(len(p), size=len(p))
        else:
            picked = rng.integers(len(positions), size=len(positions))
            idx = np.concatenate([positions[g] for g in picked])
        draws[i] = debiased_ece(p[idx], y[idx], bins=bins)
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    return point, [float(ci[0]), float(ci[1])]


def grouped_cv_folds(
    labels: np.ndarray,
    k: int,
    seed: int,
    *,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> list[np.ndarray]:
    """Label-stratified K-fold split keeping every row of a group in the same fold."""
    y = np.asarray(labels, dtype=np.int64)
    if k < 2:
        raise ValueError(f"grouped_cv_folds requires k >= 2, got {k}")
    rng = np.random.default_rng(seed)
    if groups is None:
        order = np.lexsort((rng.random(len(y)), y))
        return [np.sort(order[i::k]) for i in range(k)]
    g_arr = np.asarray(groups)
    unique, inverse = np.unique(g_arr, return_inverse=True)
    if len(unique) < k:
        raise ValueError(f"grouped_cv_folds needs at least {k} unique groups, got {len(unique)}")
    first_label = np.array(
        [y[np.flatnonzero(inverse == g)[0]] for g in range(len(unique))], dtype=np.int64
    )
    order = np.lexsort((rng.random(len(unique)), first_label))
    return [np.sort(np.flatnonzero(np.isin(inverse, order[i::k]))) for i in range(k)]


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit post-hoc softmax temperature via L-BFGS-B minimizing cross-entropy, clamped to ``[e^-5, e^5]``."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if len(z) == 0:
        return 1.0
    n = len(y)
    row_idx = np.arange(n)

    def objective_and_grad(log_t_vec: np.ndarray) -> tuple[float, np.ndarray]:
        log_t = float(np.clip(log_t_vec[0], -5.0, 5.0))
        inv_t = math.exp(-log_t)
        scaled = z * inv_t
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        probs = exp_s / sum_exp
        loss = float(np.mean(np.log(sum_exp[:, 0]) - shifted[row_idx, y]))
        # dL/d(log_t) = -mean_i( (sum_c p_ic z_ic - z_i,y_i) * inv_t )
        expected_z = np.sum(probs * z, axis=1)
        grad = float(-np.mean((expected_z - z[row_idx, y]) * inv_t))
        return loss, np.array([grad], dtype=np.float64)

    res = minimize(
        objective_and_grad,
        x0=np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-5.0, 5.0)],
        options={"maxiter": 100},
    )
    log_t_opt = float(np.clip(res.x[0], -5.0, 5.0))
    return float(math.exp(log_t_opt))


def evaluate_calibration_gate(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    groups: Sequence[Any] | np.ndarray | None = None,
    seed: int = 0,
    repeats: int = 500,
    min_report_items: int = CALIBRATION_MIN_REPORT_ITEMS,
    ece_upper_bound: float = CALIBRATION_ECE_UPPER_BOUND,
    bins: int = 15,
) -> CalibrationGateResult:
    """Evaluate Venn's calibration gate: ``n >= min_report_items`` AND 95% CI upper bound ``<= 0.05``."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    ece, ci95 = debiased_ece_interval(
        p, y, seed=seed, repeats=repeats, groups=groups, bins=bins
    )
    n_items = len(y)
    needed = max(0, int(min_report_items) - n_items)
    calibrated = (needed == 0) and (ci95[1] <= float(ece_upper_bound))
    return CalibrationGateResult(
        ece=ece,
        ci95=(ci95[0], ci95[1]),
        n_items=n_items,
        min_report_items=int(min_report_items),
        ece_upper_bound=float(ece_upper_bound),
        calibrated=calibrated,
        additional_report_items_needed=needed,
    )


@dataclass
class CompiledVennOutcomeHead:
    """Store-offline compiled ``BilinearHead`` plus grouped-CV calibration & KNN benchmark report."""

    head: BilinearHead
    options: tuple[str, ...]
    option_vectors: np.ndarray
    objective: str
    goal: str
    cv_gate: CalibrationGateResult
    report_gate: CalibrationGateResult
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        return self.head.calibrated

    def score(
        self,
        x: np.ndarray,
        *,
        caller: str,
        purpose: str = "advisory_routing",
        authoritative: bool = False,
        domain: str | None = None,
    ) -> VennAdvisoryScore:
        return self.head.score(
            x,
            caller=caller,
            purpose=purpose,
            authoritative=authoritative,
            domain=domain,
        )


def compile_venn_bilinear_head(
    records: Mapping[str, np.ndarray],
    options: Sequence[str],
    option_vectors: np.ndarray,
    *,
    objective: str = "awr",
    goal: str = "maximize",
    k_neighbors: int = 11,
    rank: int = DEFAULT_RANK,
    seed: int = 0,
    cv_folds: int = 5,
    weight_decays: Sequence[float] = DEFAULT_WEIGHT_DECAYS,
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-2,
    awr_clip: float = AWR_WEIGHT_CLIP,
    min_report_items: int = CALIBRATION_MIN_REPORT_ITEMS,
    ece_upper_bound: float = CALIBRATION_ECE_UPPER_BOUND,
    bootstrap_repeats: int = 500,
    groups: Sequence[Any] | np.ndarray | None = None,
    eval_targets: np.ndarray | None = None,
) -> CompiledVennOutcomeHead:
    """Compile an episodic store export into an offline ``BilinearHead`` with grouped-CV calibration.

    Steps:
      1. Compute KNN memory policy over the training slice (``split == 0``) to obtain
         the AWR per-state baseline and the held-out KNN accuracy comparator.
      2. Run ``cv_folds``-fold grouped CV inside ``split == 0`` over ``weight_decays``
         to pick the lowest-OOF-loss ``weight_decay`` and measure out-of-fold debiased ECE.
      3. Fit the final ``BilinearHead`` on ``split == 0`` with early stopping on ``split == 1``.
      4. Fit softmax temperature ``T`` on ``split == 1`` (or OOF logits), bind static
         option vectors for store-offline ``<0.5 ms`` CPU scoring, and run the held-out
         report-slice calibration gate and KNN accuracy comparison.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    started = time.perf_counter()

    x = np.ascontiguousarray(records["x"], dtype=np.float32)
    action = np.asarray(records["action"], dtype=np.int64)
    outcome = np.asarray(records["outcome"], dtype=np.float32)
    split = np.asarray(records["split"], dtype=np.int64)
    opt_names = tuple(str(o) for o in options)
    opt_vecs = np.ascontiguousarray(option_vectors, dtype=np.float32)

    if groups is None and "group" in records:
        groups_arr = np.asarray(records["group"])
    elif groups is not None:
        groups_arr = np.asarray(groups)
    else:
        groups_arr = np.arange(len(x)) // CHUNK_SIZE

    tr_mask = split == 0
    val_mask = split == 1
    rep_mask = split == 2
    if not (tr_mask.any() and val_mask.any() and rep_mask.any()):
        raise ValueError("records must contain nonempty train (0), early_stop (1), and report (2) slices")

    # KNN memory policy trained strictly on split == 0 (no leakage from val/report).
    knn_greedy_all, _, knn_baseline_all = memory_policy_knn(
        x[tr_mask],
        action[tr_mask],
        outcome[tr_mask],
        x,
        len(opt_names),
        k=k_neighbors,
        goal=goal,
    )

    if objective == "awr":
        labels = action
        sample_weights, awr_tau = advantage_weights(
            outcome, knn_baseline_all, tr_mask, clip=awr_clip, goal=goal
        )
    else:
        labels = knn_greedy_all
        sample_weights = None
        awr_tau = None

    # Grouped K-fold CV over train slice to pick weight_decay and compute OOF debiased ECE.
    tr_indices = np.flatnonzero(tr_mask)
    tr_groups = groups_arr[tr_indices]
    n_unique_groups = len(np.unique(tr_groups))
    k_eff = min(int(cv_folds), n_unique_groups)
    if k_eff < 2:
        raise ValueError(f"Grouped CV requires at least 2 unique train groups, got {n_unique_groups}")
    local_folds = grouped_cv_folds(labels[tr_indices], k_eff, seed, groups=tr_groups)

    best_wd = float(weight_decays[0])
    best_cv_loss = float("inf")
    best_oof_logits: np.ndarray | None = None
    best_oof_targets: np.ndarray | None = None
    best_oof_groups: np.ndarray | None = None
    cv_loss_by_wd: dict[str, float] = {}

    for wd in weight_decays:
        oof_logits_list = []
        oof_targets_list = []
        oof_groups_list = []
        fold_losses = []
        for f_idx, val_local in enumerate(local_folds):
            tr_local = np.setdiff1d(np.arange(len(tr_indices)), val_local)
            fold_split = np.full(len(tr_indices), 2, dtype=np.int8)
            fold_split[tr_local] = 0
            fold_split[val_local] = 1
            # Use val_local as both early-stop and OOF evaluation for fold CV.
            fold_records = {
                "x": x[tr_indices],
                "action": action[tr_indices],
                "outcome": outcome[tr_indices],
                "split": np.where(
                    np.isin(np.arange(len(tr_indices)), val_local), 1, 0
                ).astype(np.int8),
            }
            # Reserve a tiny dummy index or evaluate directly by splitting tr_local 80/20 for fold early-stop.
            inner_cut = max(1, int(round(len(tr_local) * 0.8)))
            inner_tr = tr_local[:inner_cut]
            inner_es = tr_local[inner_cut:] if inner_cut < len(tr_local) else tr_local[-1:]
            fold_split_3 = np.full(len(tr_indices), -1, dtype=np.int8)
            fold_split_3[inner_tr] = 0
            fold_split_3[inner_es] = 1
            fold_split_3[val_local] = 2
            fold_records["split"] = fold_split_3

            fold_w = None if sample_weights is None else sample_weights[tr_indices]
            fold_head, fold_rep = fit_outcome_head(
                fold_records,
                labels[tr_indices],
                opt_vecs,
                weights=fold_w,
                seed=seed + f_idx,
                rank=rank,
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                weight_decay=float(wd),
            )
            fold_losses.append(float(fold_rep["losses"]["report"]))
            val_global = tr_indices[val_local]
            oof_logits_list.append(fold_head.forward_logits(x[val_global], opt_vecs))
            target_arr = labels if eval_targets is None else np.asarray(eval_targets, dtype=np.int64)
            oof_targets_list.append(target_arr[val_global])
            oof_groups_list.append(groups_arr[val_global])

        mean_cv_loss = float(np.mean(fold_losses))
        cv_loss_by_wd[str(wd)] = mean_cv_loss
        if mean_cv_loss < best_cv_loss:
            best_cv_loss = mean_cv_loss
            best_wd = float(wd)
            best_oof_logits = np.concatenate(oof_logits_list, axis=0)
            best_oof_targets = np.concatenate(oof_targets_list, axis=0)
            best_oof_groups = np.concatenate(oof_groups_list, axis=0)

    # Fit final store-offline BilinearHead on train (split==0) with early stop on val (split==1).
    head, fit_report = fit_outcome_head(
        records,
        labels,
        opt_vecs,
        weights=sample_weights,
        seed=seed,
        rank=rank,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        lr=lr,
        weight_decay=best_wd,
    )
    head.bind_options(opt_names, opt_vecs)

    target_truth = labels if eval_targets is None else np.asarray(eval_targets, dtype=np.int64)
    # Fit post-hoc temperature on early-stop slice (split==1).
    val_logits = head.forward_logits(x[val_mask], opt_vecs)
    temperature = fit_temperature(val_logits, target_truth[val_mask])
    head.temperature = temperature

    assert best_oof_logits is not None and best_oof_targets is not None and best_oof_groups is not None
    oof_temp = fit_temperature(best_oof_logits, best_oof_targets)
    cv_probs = softmax_temperature(best_oof_logits, oof_temp)
    cv_gate = evaluate_calibration_gate(
        cv_probs,
        best_oof_targets,
        groups=best_oof_groups,
        seed=seed,
        repeats=bootstrap_repeats,
        min_report_items=min_report_items,
        ece_upper_bound=ece_upper_bound,
    )

    rep_logits = head.forward_logits(x[rep_mask], opt_vecs)
    rep_probs = softmax_temperature(rep_logits, temperature)
    rep_truth = target_truth[rep_mask]
    rep_groups = groups_arr[rep_mask]
    report_gate = evaluate_calibration_gate(
        rep_probs,
        rep_truth,
        groups=rep_groups,
        seed=seed,
        repeats=bootstrap_repeats,
        min_report_items=min_report_items,
        ece_upper_bound=ece_upper_bound,
    )
    head.calibrated = report_gate.calibrated

    head_report_acc = float(np.mean(np.argmax(rep_probs, axis=1) == rep_truth))
    knn_report_acc = float(np.mean(knn_greedy_all[rep_mask] == rep_truth))

    full_report = {
        "parameters": head.param_count,
        "state_dim": head.state_dim,
        "option_dim": head.option_dim,
        "rank": head.rank,
        "objective": objective,
        "goal": goal,
        "awr_tau": awr_tau,
        "temperature": temperature,
        "oof_temperature": oof_temp,
        "chosen_weight_decay": best_wd,
        "cv_folds": k_eff,
        "cv_loss_by_weight_decay": cv_loss_by_wd,
        "cv_accuracy": float(np.mean(np.argmax(cv_probs, axis=1) == best_oof_targets)),
        "cv_debiased_ece": cv_gate.ece,
        "cv_debiased_ece_ci95": list(cv_gate.ci95),
        "report_accuracy": head_report_acc,
        "knn_report_accuracy": knn_report_acc,
        "accuracy_delta_vs_knn": head_report_acc - knn_report_acc,
        "report_debiased_ece": report_gate.ece,
        "report_debiased_ece_ci95": list(report_gate.ci95),
        "calibrated": report_gate.calibrated,
        "additional_report_items_needed": report_gate.additional_report_items_needed,
        "fit": fit_report,
        "head_sha256": head.digest(),
        "wall_seconds": time.perf_counter() - started,
        "store_offline": True,
        "advisory_only": True,
    }
    return CompiledVennOutcomeHead(
        head=head,
        options=opt_names,
        option_vectors=opt_vecs.copy(),
        objective=objective,
        goal=goal,
        cv_gate=cv_gate,
        report_gate=report_gate,
        report=full_report,
    )


def score_with_venn_flag(
    head: BilinearHead | CompiledVennOutcomeHead | None,
    state_vector: np.ndarray,
    *,
    caller: str,
    purpose: str = "advisory_routing",
    authoritative: bool = False,
    domain: str | None = None,
) -> VennAdvisoryScore | None:
    """Flag-gated advisory scoring entry point.

    1. ALWAYS validates the advisory-only caller contract first (unconditionally
       raising ``SecurityCallerRefusedError`` for security/guardrail/containment
       or authoritative callers regardless of flag state).
    2. Returns ``None`` immediately when ``features().venn_bilinear_head`` is
       ``False`` (default) or ``head is None``, preserving flag-off parity.
    3. Scores offline on CPU when enabled and returns ``VennAdvisoryScore``.
    """
    validate_advisory_caller(
        caller, purpose=purpose, authoritative=authoritative, domain=domain
    )
    from src.features import features

    if not features().venn_bilinear_head or head is None:
        return None
    target = head.head if isinstance(head, CompiledVennOutcomeHead) else head
    return target.score(
        state_vector,
        caller=caller,
        purpose=purpose,
        authoritative=False,
        domain=domain,
    )
