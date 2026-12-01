"""DAR-4: Bilinear descriptor-conditioned predictor for cold-start model routing.

Predicts routing quality/success probability via:

    Q(prompt, model) = sigmoid(v_model^T W v_prompt + b)

where:
- ``v_model`` is built from real compiled model descriptors
  (``orchestration/model_descriptors.yaml`` enriched optionally by
  ``orchestration/derived/stack_priors.yaml``): parameter count, active
  parameters, MoE indicator, quantization bits, memory footprint, context
  window, speculative-decoding capability, GPU/CPU serving tier, hot/warm
  residency tier, vision modality, and provenance-masked speed/quality priors.
- ``v_prompt`` is dimension-flexible, built from normalized prompt embeddings
  and/or lightweight prompt heuristic features (NumPy + stdlib only).
- ``W`` (shape ``(model_dim, prompt_dim)``) and ``b`` (scalar) are learned
  via L2-regularized batch L-BFGS (``fit``) and online/mini-batch SGD
  (``partial_fit``) on logistic loss.

Feature-flagged behind ``features().dar4_bilinear_predictor``
(``ORCHESTRATOR_DAR4_BILINEAR_PREDICTOR``), default ``False`` in both test and
production.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DESCRIPTORS_PATH = _REPO_ROOT / "orchestration" / "model_descriptors.yaml"
DEFAULT_STACK_PRIORS_PATH = _REPO_ROOT / "orchestration" / "derived" / "stack_priors.yaml"
DEFAULT_MODEL_REGISTRY_PATH = _REPO_ROOT / "orchestration" / "model_registry.yaml"
DEFAULT_CHECKPOINT_PATH = (
    _REPO_ROOT / "orchestration" / "repl_memory" / "dar4_bilinear_predictor.npz"
)

PREDICTOR_FORMAT_VERSION = 1

MODEL_DESCRIPTOR_FEATURE_NAMES: tuple[str, ...] = (
    "log_params_b",
    "params_known",
    "log_active_b",
    "active_known",
    "is_moe",
    "quant_bits_norm",
    "log_mem_gb",
    "log_ctx",
    "has_spec_dec",
    "is_gpu",
    "is_hot_tier",
    "is_vision",
    "tps_norm",
    "tps_known",
    "quality_prior",
    "quality_known",
)
MODEL_DESCRIPTOR_DIM = len(MODEL_DESCRIPTOR_FEATURE_NAMES)

PROMPT_HEURISTIC_FEATURE_NAMES: tuple[str, ...] = (
    "log_prompt_len",
    "code_present",
    "math_present",
    "multi_step",
    "constraints",
    "questions",
    "nesting",
    "ambiguity",
    "log_context_len",
    "has_images",
)
PROMPT_HEURISTIC_DIM = len(PROMPT_HEURISTIC_FEATURE_NAMES)


def _sigmoid_scalar(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    exp_x = math.exp(max(x, -60.0))
    return exp_x / (1.0 + exp_x)


def _sigmoid_array(x: np.ndarray) -> np.ndarray:
    """Numerically stable vectorized sigmoid."""
    clipped = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    out = np.empty_like(clipped, dtype=np.float64)
    pos = clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-clipped[pos]))
    exp_neg = np.exp(clipped[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _canonical_role_name(role: str) -> str:
    """Canonicalize legacy role aliases when src.roles is available."""
    cleaned = str(role or "").strip()
    if not cleaned:
        return ""
    try:
        from src.roles import Role

        parsed = Role.from_string(cleaned)
        return parsed.value if parsed is not None else cleaned
    except Exception:
        return cleaned


def parse_quant_bits(quant: Any) -> float:
    """Parse quantization string (e.g. Q4_K_M, UD-IQ4_XS, Q8_0, BF16) to bit-width."""
    raw = str(quant or "").strip().upper()
    if not raw:
        return 4.0
    if any(tok in raw for tok in ("BF16", "FP16", "F16")):
        return 16.0
    if any(tok in raw for tok in ("FP32", "F32")):
        return 32.0
    match = re.search(r"IQ(\d)|Q(\d+)", raw)
    if match:
        digits = match.group(1) or match.group(2)
        bits = float(int(digits))
        if match.group(1) and bits < 4.0:
            return bits + 0.5
        return bits
    return 4.0


def _finite_positive(value: Any) -> float | None:
    """Return float(value) if finite and > 0, else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return num


def _finite_unit_float(value: Any) -> float | None:
    """Return float(value) if finite and in [0, 1], else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    if 1.0 < num <= 100.0:
        num /= 100.0
    if 0.0 <= num <= 1.0:
        return num
    return None


@dataclass(frozen=True)
class ModelDescriptorFeatures:
    """Normalized descriptor representation for one physical model or bound role."""

    model_id: str
    roles: tuple[str, ...] = ()
    params_b: float | None = None
    active_b: float | None = None
    is_moe: bool = False
    quant_bits: float = 4.0
    mem_gb: float | None = None
    ctx_tokens: int = 32768
    spec_type: str = "baseline"
    has_spec_dec: bool = False
    is_gpu: bool = False
    is_hot_tier: bool = True
    is_vision: bool = False
    tps: float | None = None
    quality: float | None = None

    def to_vector(self, *, normalize: bool = False) -> np.ndarray:
        """Convert to a fixed-width ``MODEL_DESCRIPTOR_DIM`` float64 vector."""
        vec = np.array(
            [
                math.log2(max(self.params_b, 1.0)) / 10.0 if self.params_b else 0.0,
                1.0 if self.params_b else 0.0,
                math.log2(max(self.active_b, 1.0)) / 10.0 if self.active_b else 0.0,
                1.0 if self.active_b else 0.0,
                1.0 if self.is_moe else 0.0,
                min(max(self.quant_bits, 1.0), 32.0) / 16.0,
                math.log2(max(self.mem_gb, 1.0)) / 10.0 if self.mem_gb else 0.0,
                math.log2(max(float(self.ctx_tokens), 1024.0)) / 20.0,
                1.0 if self.has_spec_dec else 0.0,
                1.0 if self.is_gpu else 0.0,
                1.0 if self.is_hot_tier else 0.0,
                1.0 if self.is_vision else 0.0,
                min(self.tps, 200.0) / 100.0 if self.tps else 0.0,
                1.0 if self.tps else 0.0,
                float(self.quality) if self.quality is not None else 0.0,
                1.0 if self.quality is not None else 0.0,
            ],
            dtype=np.float64,
        )
        if normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
        return vec


def _infer_gpu_tier(
    descriptor: Mapping[str, Any],
    stack_prior: Mapping[str, Any] | None = None,
) -> bool:
    """Infer GPU vs CPU serving tier from compiled descriptor and optional stack prior."""
    if isinstance(stack_prior, Mapping):
        serving_sp = stack_prior.get("serving") or {}
        launch = serving_sp.get("launch") or {}
        runtime = launch.get("runtime") or {}
        flags = runtime.get("flags") or {}
        device = str(flags.get("device") or "").strip().lower()
        if device and device not in {"none", "cpu"}:
            return True
        ngl = flags.get("n_gpu_layers")
        if isinstance(ngl, str) and ngl.strip().lower() in {"all", "max"}:
            return True
        if isinstance(ngl, (int, float)) and not isinstance(ngl, bool) and ngl > 0:
            return True
        binary_path = str(runtime.get("binary_path") or "").lower()
        if "/gpu-" in binary_path or "build-hip" in binary_path:
            return True

    serving = descriptor.get("serving") or {}
    if isinstance(serving, Mapping):
        explicit_gpu = serving.get("is_gpu")
        if isinstance(explicit_gpu, bool):
            return explicit_gpu
        dev = str(serving.get("device") or serving.get("hardware_tier") or "").strip().lower()
        if dev and any(tok in dev for tok in ("gpu", "rocm", "cuda", "vulkan", "mi210")):
            return True
        ngl = serving.get("n_gpu_layers")
        if isinstance(ngl, str) and ngl.strip().lower() in {"all", "max"}:
            return True
        if isinstance(ngl, (int, float)) and not isinstance(ngl, bool) and ngl > 0:
            return True
        ports = serving.get("ports") or []
        if isinstance(ports, Sequence) and not isinstance(ports, (str, bytes)):
            # 8083 is the MI210 GPU architect_critic/coder_escalation server when
            # stack_priors is absent; still avoid over-claiming on unknown ports.
            if any(p == 8083 for p in ports):
                return True

    quality = descriptor.get("quality") or {}
    measured = quality.get("measured") if isinstance(quality, Mapping) else None
    if isinstance(measured, list):
        for entry in measured:
            if not isinstance(entry, Mapping):
                continue
            val = entry.get("value")
            if isinstance(val, Mapping) and (
                val.get("vram_gib") is not None or val.get("vram_mb") is not None
            ):
                # Only treat VRAM measurement as active GPU serving if not explicitly
                # marked cpu/server_default-cpu; note worker_vision is CPU despite vram history
                numa = str(serving.get("numa_policy") or "").lower() if isinstance(serving, Mapping) else ""
                if numa == "single_96t" and serving.get("mlock") is False:
                    return True
    return False


def _extract_quality_and_tps(
    descriptor: Mapping[str, Any],
    stack_prior: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None]:
    """Extract provenance-safe (tps, quality) priors without fabricating missing values."""
    tps: float | None = None
    quality_val: float | None = None

    if isinstance(stack_prior, Mapping):
        priors = stack_prior.get("priors") or {}
        if isinstance(priors, Mapping):
            tps = _finite_positive(priors.get("throughput_tps"))
            quality_val = _finite_unit_float(priors.get("quality_overall"))
            if quality_val is None:
                q_role = priors.get("quality_for_role")
                if isinstance(q_role, Mapping):
                    quality_val = _finite_unit_float(q_role.get("value"))

    if tps is None:
        speed = descriptor.get("speed") or {}
        if isinstance(speed, Mapping):
            for key in ("optimized_tps", "solo_96t_tps", "quarter_48t_tps"):
                tps = _finite_positive(speed.get(key))
                if tps is not None:
                    break

    if quality_val is None:
        qual = descriptor.get("quality") or {}
        if isinstance(qual, Mapping):
            for_role = qual.get("for_role")
            if isinstance(for_role, Mapping):
                quality_val = _finite_unit_float(for_role.get("comparable_value"))
                if quality_val is None:
                    quality_val = _finite_unit_float(for_role.get("value"))
            if quality_val is None:
                suite_vec = qual.get("suite_vector")
                if isinstance(suite_vec, Mapping):
                    quality_val = _finite_unit_float(suite_vec.get("overall"))
                    if quality_val is None:
                        vals = [
                            v for v in (_finite_unit_float(x) for x in suite_vec.values()) if v is not None
                        ]
                        if vals:
                            quality_val = float(sum(vals) / len(vals))

    return tps, quality_val


def build_model_descriptor_vector(
    descriptor: Mapping[str, Any],
    *,
    stack_prior: Mapping[str, Any] | None = None,
) -> ModelDescriptorFeatures:
    """Build ``ModelDescriptorFeatures`` from one compiled model descriptor record."""
    model_id = str(descriptor.get("model_id") or descriptor.get("id") or "unknown").strip()
    sp_model = stack_prior.get("model", {}) if isinstance(stack_prior, Mapping) else {}
    sp_serving = stack_prior.get("serving", {}) if isinstance(stack_prior, Mapping) else {}
    sp_accel = stack_prior.get("acceleration", {}) if isinstance(stack_prior, Mapping) else {}

    arch = str(descriptor.get("arch") or sp_model.get("arch") or "").lower()
    params_b = _finite_positive(descriptor.get("params_b")) or _finite_positive(
        sp_model.get("params_b")
    )
    active_b = _finite_positive(descriptor.get("active_b")) or _finite_positive(
        sp_model.get("active_b")
    )
    is_moe = "moe" in arch or (
        active_b is not None and params_b is not None and active_b < params_b
    )
    if active_b is None and params_b is not None and not is_moe:
        active_b = params_b

    quant = descriptor.get("quant") or sp_model.get("quant")
    quant_bits = parse_quant_bits(quant)
    mem_gb = _finite_positive(descriptor.get("mem_gb")) or _finite_positive(
        sp_model.get("mem_gb")
    )

    ctx_candidates = (
        sp_serving.get("effective_context_tokens") if isinstance(sp_serving, Mapping) else None,
        descriptor.get("ctx_max"),
        sp_model.get("ctx_max") if isinstance(sp_model, Mapping) else None,
        descriptor.get("ctx_model_max"),
    )
    ctx_tokens = 32768
    for c in ctx_candidates:
        c_val = _finite_positive(c)
        if c_val is not None:
            ctx_tokens = int(c_val)
            break

    accel = descriptor.get("acceleration") or sp_accel or {}
    spec_type = str(
        (accel.get("spec_type") if isinstance(accel, Mapping) else None)
        or (sp_accel.get("spec_type") if isinstance(sp_accel, Mapping) else None)
        or "baseline"
    ).strip()
    has_spec_dec = spec_type.lower() not in {"", "none", "baseline", "off"}

    serving = descriptor.get("serving") or {}
    tier_raw = str(
        (sp_serving.get("tier") if isinstance(sp_serving, Mapping) else None)
        or (serving.get("tier") if isinstance(serving, Mapping) else None)
        or ""
    ).strip().lower()
    if tier_raw:
        is_hot_tier = tier_raw == "hot"
    else:
        # Infer from mlock / role if tier omitted
        mlock = serving.get("mlock") if isinstance(serving, Mapping) else None
        is_hot_tier = bool(mlock) if isinstance(mlock, bool) else True

    is_gpu = _infer_gpu_tier(descriptor, stack_prior)

    modalities = descriptor.get("modalities") or sp_model.get("modalities") or ["text"]
    is_vision = any(str(m).lower() == "vision" for m in modalities) if isinstance(modalities, Sequence) else False

    bindings = descriptor.get("role_bindings") or {}
    roles_list: list[str] = []
    if isinstance(bindings, Mapping):
        for field in ("roles", "server_roles", "runtime_aliases"):
            vals = bindings.get(field)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for role in vals:
                    canon = _canonical_role_name(str(role))
                    if canon and canon not in roles_list:
                        roles_list.append(canon)

    tps, quality_val = _extract_quality_and_tps(descriptor, stack_prior)

    return ModelDescriptorFeatures(
        model_id=model_id,
        roles=tuple(roles_list),
        params_b=params_b,
        active_b=active_b,
        is_moe=is_moe,
        quant_bits=quant_bits,
        mem_gb=mem_gb,
        ctx_tokens=ctx_tokens,
        spec_type=spec_type,
        has_spec_dec=has_spec_dec,
        is_gpu=is_gpu,
        is_hot_tier=is_hot_tier,
        is_vision=is_vision,
        tps=tps,
        quality=quality_val,
    )


def load_compiled_model_descriptors(
    descriptors_path: Path = DEFAULT_DESCRIPTORS_PATH,
    *,
    stack_priors_path: Path = DEFAULT_STACK_PRIORS_PATH,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
    key_by: str = "both",
) -> dict[str, ModelDescriptorFeatures]:
    """Load ``ModelDescriptorFeatures`` from compiled descriptors & stack priors.

    Args:
        descriptors_path: Path to ``orchestration/model_descriptors.yaml``.
        stack_priors_path: Optional path to ``orchestration/derived/stack_priors.yaml``.
        registry_path: Fallback lean registry path if ``descriptors_path`` is absent.
        key_by: ``"model_id"``, ``"role"``, or ``"both"``.

    Returns:
        Dictionary mapping model_id and/or canonical role names to
        ``ModelDescriptorFeatures``.
    """
    if key_by not in {"model_id", "role", "both"}:
        raise ValueError(f"Unsupported key_by={key_by!r}")

    descriptors_doc: dict[str, Any] = {}
    if descriptors_path.exists():
        loaded = yaml.safe_load(descriptors_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            descriptors_doc = loaded
    elif registry_path.exists():
        try:
            from src.registry.model_descriptors import compile_model_descriptors

            descriptors_doc = compile_model_descriptors(
                lean_registry_path=registry_path,
                research_registry_path=None,
                allow_incomplete=True,
            )
        except Exception as exc:
            logger.debug("Fallback compile_model_descriptors failed: %s", exc)

    stack_roles: dict[str, Mapping[str, Any]] = {}
    if stack_priors_path.exists():
        try:
            sp_doc = yaml.safe_load(stack_priors_path.read_text(encoding="utf-8"))
            if isinstance(sp_doc, dict) and isinstance(sp_doc.get("roles"), dict):
                stack_roles = {
                    _canonical_role_name(str(role)): rec
                    for role, rec in sp_doc["roles"].items()
                    if isinstance(rec, Mapping)
                }
        except Exception as exc:
            logger.debug("Could not read stack priors %s: %s", stack_priors_path, exc)

    by_model_id: dict[str, ModelDescriptorFeatures] = {}
    by_role: dict[str, ModelDescriptorFeatures] = {}

    models = descriptors_doc.get("models")
    if isinstance(models, list):
        for desc in models:
            if not isinstance(desc, Mapping):
                continue
            model_id = str(desc.get("model_id") or "").strip()
            if not model_id:
                continue
            # Find any matching stack_prior for model-level enrichment
            matched_sp: Mapping[str, Any] | None = None
            bindings = desc.get("role_bindings") or {}
            candidate_roles: list[str] = []
            if isinstance(bindings, Mapping):
                for field in ("server_roles", "roles", "runtime_aliases"):
                    vals = bindings.get(field)
                    if isinstance(vals, list):
                        for r in vals:
                            canon = _canonical_role_name(str(r))
                            if canon and canon not in candidate_roles:
                                candidate_roles.append(canon)
            for r in candidate_roles:
                if r in stack_roles:
                    matched_sp = stack_roles[r]
                    break
            feat = build_model_descriptor_vector(desc, stack_prior=matched_sp)
            by_model_id[model_id] = feat
            for r in candidate_roles:
                role_sp = stack_roles.get(r, matched_sp)
                by_role[r] = build_model_descriptor_vector(desc, stack_prior=role_sp)

    # Also include any stack_priors roles not explicitly in descriptor role_bindings
    for role, sp_rec in stack_roles.items():
        if role not in by_role:
            synthetic_desc = {
                "model_id": sp_rec.get("model_id") or role,
                "role_bindings": {"roles": [role]},
            }
            feat = build_model_descriptor_vector(synthetic_desc, stack_prior=sp_rec)
            by_role[role] = feat
            by_model_id.setdefault(feat.model_id, feat)

    if key_by == "model_id":
        return by_model_id
    if key_by == "role":
        return by_role
    merged: dict[str, ModelDescriptorFeatures] = {}
    merged.update(by_model_id)
    merged.update(by_role)
    return merged


def extract_prompt_heuristic_features(task_ir: Mapping[str, Any] | None) -> np.ndarray:
    """Extract normalized 10-d prompt heuristic features from a TaskIR mapping."""
    if not isinstance(task_ir, Mapping):
        return np.zeros(PROMPT_HEURISTIC_DIM, dtype=np.float64)

    objective = str(task_ir.get("objective") or "")
    task_type = str(task_ir.get("task_type") or "")
    combined = f"{objective} {task_type}".lower()

    prompt_len = math.log(max(len(combined.strip()), 1)) / 10.0
    code_present = float(
        any(kw in combined for kw in ("```", "def ", "class ", "import ", "function", "coder"))
    )
    math_present = float(
        any(kw in combined for kw in ("solve", "equation", "integral", "derivative", "proof", "math"))
    )
    multi_step = float(
        any(kw in combined for kw in ("step by step", "first", "then", "finally", "analyze and"))
    )
    constraints = (
        min(combined.count("must") + combined.count("should") + combined.count("ensure"), 5) / 5.0
    )
    questions = min(combined.count("?"), 3) / 3.0
    nesting = min(combined.count("(") + combined.count("[") + combined.count("{"), 5) / 5.0
    ambiguity = float(
        any(kw in combined for kw in ("might", "perhaps", "could be", "unclear"))
    )
    raw_ctx = task_ir.get("context_length")
    ctx_val = 0.0
    if isinstance(raw_ctx, (int, float)) and not isinstance(raw_ctx, bool) and math.isfinite(raw_ctx):
        ctx_val = math.log1p(max(float(raw_ctx), 0.0)) / 14.0
    has_images = 1.0 if bool(task_ir.get("has_images", False)) else 0.0

    return np.array(
        [
            min(prompt_len, 2.0),
            code_present,
            math_present,
            multi_step,
            constraints,
            questions,
            nesting,
            ambiguity,
            min(ctx_val, 2.0),
            has_images,
        ],
        dtype=np.float64,
    )


def build_prompt_vector(
    task_ir: Mapping[str, Any] | None = None,
    *,
    embedding: np.ndarray | Sequence[float] | None = None,
    include_heuristics: bool = True,
    l2_normalize: bool = True,
) -> np.ndarray:
    """Build a dimension-flexible normalized prompt vector ``v_prompt``.

    Supports:
    - Embedding only (``include_heuristics=False``) for any dimension (e.g. 256, 768, 1024).
    - Embedding + heuristic features (``include_heuristics=True``).
    - Heuristic features only when ``embedding`` is ``None`` (and absent from ``task_ir``).
    """
    emb_source = embedding
    if emb_source is None and isinstance(task_ir, Mapping):
        emb_source = task_ir.get("embedding")

    parts: list[np.ndarray] = []
    if emb_source is not None:
        emb = np.asarray(emb_source, dtype=np.float64).reshape(-1)
        emb = np.where(np.isfinite(emb), emb, 0.0)
        if l2_normalize:
            norm = float(np.linalg.norm(emb))
            if norm > 1e-12:
                emb = emb / norm
        parts.append(emb)

    if include_heuristics or not parts:
        heur = extract_prompt_heuristic_features(task_ir)
        parts.append(heur)

    vec = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    if l2_normalize:
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
    return np.asarray(vec, dtype=np.float64)


def reward_to_target(reward: float | np.ndarray) -> float | np.ndarray:
    """Map scalar/array reward in ``[-1, 1]`` cleanly to probability target in ``[0, 1]``."""
    if isinstance(reward, np.ndarray):
        return np.clip(0.5 + 0.5 * reward.astype(np.float64), 0.0, 1.0)
    return max(0.0, min(1.0, 0.5 + 0.5 * float(reward)))


class BilinearDescriptorPredictor:
    """Bilinear descriptor-conditioned predictor ``Q(prompt, model) = sigmoid(v_m^T W v_p + b)``.

    Args:
        model_features: Optional mapping of model_id/role -> ``ModelDescriptorFeatures``
            or 1-D numpy descriptor vector.
        model_dim: Descriptor vector dimension (defaults to ``MODEL_DESCRIPTOR_DIM``).
        prompt_dim: Prompt vector dimension, or ``None`` to infer on first fit/update.
        l2_reg: L2 regularization penalty on ``W``.
        learning_rate: Step size for online/mini-batch ``partial_fit`` updates.
        normalize_model_vectors: Whether to L2-normalize ``v_model`` internally.
    """

    def __init__(
        self,
        model_features: Mapping[str, ModelDescriptorFeatures | np.ndarray] | None = None,
        *,
        model_dim: int = MODEL_DESCRIPTOR_DIM,
        prompt_dim: int | None = None,
        l2_reg: float = 1e-3,
        learning_rate: float = 0.05,
        normalize_model_vectors: bool = False,
    ) -> None:
        if model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if prompt_dim is not None and prompt_dim <= 0:
            raise ValueError("prompt_dim must be positive when specified")
        if l2_reg < 0.0 or not math.isfinite(l2_reg):
            raise ValueError("l2_reg must be finite and >= 0")
        if learning_rate <= 0.0 or not math.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and > 0")

        self.model_dim = int(model_dim)
        self.prompt_dim = int(prompt_dim) if prompt_dim is not None else None
        self.l2_reg = float(l2_reg)
        self.learning_rate = float(learning_rate)
        self.normalize_model_vectors = bool(normalize_model_vectors)

        self.model_vectors: dict[str, np.ndarray] = {}
        self.model_descriptors: dict[str, ModelDescriptorFeatures] = {}
        if model_features:
            for key, value in model_features.items():
                self.register_model(key, value)

        self.W: np.ndarray | None = (
            np.zeros((self.model_dim, self.prompt_dim), dtype=np.float64)
            if self.prompt_dim is not None
            else None
        )
        self.b: float = 0.0
        self.updates: int = 0

    def register_model(
        self,
        key: str,
        features: ModelDescriptorFeatures | np.ndarray | Sequence[float],
    ) -> None:
        """Register or update a model/role descriptor vector (supports unseen hot-added models)."""
        canonical = _canonical_role_name(key) or str(key).strip()
        if not canonical:
            raise ValueError("Model key must be non-empty")
        if isinstance(features, ModelDescriptorFeatures):
            vec = features.to_vector(normalize=self.normalize_model_vectors)
            self.model_descriptors[canonical] = features
        else:
            vec = np.asarray(features, dtype=np.float64).reshape(-1)
            if self.normalize_model_vectors:
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12:
                    vec = vec / norm
        if vec.shape != (self.model_dim,) or not np.isfinite(vec).all():
            raise ValueError(
                f"Model descriptor for {canonical!r} must be finite with shape ({self.model_dim},)"
            )
        self.model_vectors[canonical] = vec.astype(np.float64, copy=True)

    def _resolve_model_vector(
        self, model: str | ModelDescriptorFeatures | np.ndarray | Sequence[float]
    ) -> np.ndarray | None:
        if isinstance(model, ModelDescriptorFeatures):
            vec = model.to_vector(normalize=self.normalize_model_vectors)
            return vec if vec.shape == (self.model_dim,) and np.isfinite(vec).all() else None
        if isinstance(model, str):
            raw_key = model.strip()
            if raw_key in self.model_vectors:
                return self.model_vectors[raw_key]
            canon = _canonical_role_name(raw_key)
            return self.model_vectors.get(canon)
        vec = np.asarray(model, dtype=np.float64).reshape(-1)
        if self.normalize_model_vectors:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
        if vec.shape != (self.model_dim,) or not np.isfinite(vec).all():
            return None
        return vec

    def _ensure_initialized(self, prompt_dim: int) -> None:
        if prompt_dim <= 0:
            raise ValueError("prompt_dim must be positive")
        if self.prompt_dim is None:
            self.prompt_dim = int(prompt_dim)
            self.W = np.zeros((self.model_dim, self.prompt_dim), dtype=np.float64)
        elif self.prompt_dim != prompt_dim:
            raise ValueError(
                f"Expected prompt_dim={self.prompt_dim}, got {prompt_dim}"
            )
        elif self.W is None:
            self.W = np.zeros((self.model_dim, self.prompt_dim), dtype=np.float64)

    @property
    def selection_ready(self) -> bool:
        """True only when trained on >=1 update with finite, dimension-valid parameters."""
        if self.updates <= 0 or self.prompt_dim is None or self.W is None:
            return False
        if self.W.shape != (self.model_dim, self.prompt_dim):
            return False
        if not np.isfinite(self.W).all() or not math.isfinite(float(self.b)):
            return False
        return all(
            vec.shape == (self.model_dim,) and np.isfinite(vec).all()
            for vec in self.model_vectors.values()
        )

    def _coerce_prompt_matrix(self, v_prompt: np.ndarray | Sequence[float]) -> np.ndarray:
        arr = np.asarray(v_prompt, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Prompt vectors must be finite 1-D or 2-D arrays")
        return arr

    def _coerce_model_matrix(
        self, models: np.ndarray | Sequence[str | ModelDescriptorFeatures | np.ndarray]
    ) -> np.ndarray:
        if isinstance(models, np.ndarray):
            arr = np.asarray(models, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2 or arr.shape[1] != self.model_dim or not np.isfinite(arr).all():
                raise ValueError(f"Expected finite model matrix of width {self.model_dim}")
            if self.normalize_model_vectors:
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                arr = np.where(norms > 1e-12, arr / np.maximum(norms, 1e-12), arr)
            return arr
        rows: list[np.ndarray] = []
        for item in models:
            vec = self._resolve_model_vector(item)
            if vec is None:
                raise KeyError(f"Unknown or invalid model descriptor: {item!r}")
            rows.append(vec)
        return np.vstack(rows)

    def predict_logit(
        self,
        v_prompt: np.ndarray | Sequence[float],
        model: str | ModelDescriptorFeatures | np.ndarray | Sequence[float],
    ) -> float:
        """Compute raw bilinear logit ``v_model^T W v_prompt + b``."""
        if self.W is None or self.prompt_dim is None:
            return 0.0
        v_m = self._resolve_model_vector(model)
        if v_m is None:
            return 0.0
        v_p = np.asarray(v_prompt, dtype=np.float64).reshape(-1)
        if v_p.shape != (self.prompt_dim,) or not np.isfinite(v_p).all():
            raise ValueError(f"Expected finite prompt vector of shape ({self.prompt_dim},)")
        return float(v_m @ self.W @ v_p + self.b)

    def predict_q(
        self,
        v_prompt: np.ndarray | Sequence[float],
        model: str | ModelDescriptorFeatures | np.ndarray | Sequence[float],
    ) -> float:
        """Predict ``Q(prompt, model) = sigmoid(v_model^T W v_prompt + b)`` in ``[0, 1]``."""
        if self.W is None or self.prompt_dim is None:
            return 0.5
        v_m = self._resolve_model_vector(model)
        if v_m is None:
            return 0.5
        v_p = np.asarray(v_prompt, dtype=np.float64).reshape(-1)
        if v_p.shape != (self.prompt_dim,) or not np.isfinite(v_p).all():
            raise ValueError(f"Expected finite prompt vector of shape ({self.prompt_dim},)")
        return _sigmoid_scalar(float(v_m @ self.W @ v_p + self.b))

    def predict_q_batch(
        self,
        V_prompt: np.ndarray,
        models: np.ndarray | Sequence[str | ModelDescriptorFeatures | np.ndarray],
    ) -> np.ndarray:
        """Vectorized ``Q(prompt, model)`` predictions for aligned batches."""
        Vp = self._coerce_prompt_matrix(V_prompt)
        Vm = self._coerce_model_matrix(models)
        if Vp.shape[0] != Vm.shape[0]:
            raise ValueError("V_prompt and models batch lengths must match")
        if self.W is None or self.prompt_dim is None:
            return np.full(Vp.shape[0], 0.5, dtype=np.float64)
        if Vp.shape[1] != self.prompt_dim:
            raise ValueError(f"Expected prompt_dim={self.prompt_dim}, got {Vp.shape[1]}")
        logits = np.sum((Vm @ self.W) * Vp, axis=1) + self.b
        return _sigmoid_array(logits)

    def rank_models(
        self,
        v_prompt: np.ndarray | Sequence[float],
        candidates: (
            Sequence[str]
            | Mapping[str, ModelDescriptorFeatures | np.ndarray | Sequence[float]]
            | None
        ) = None,
    ) -> list[tuple[str, float]]:
        """Rank candidate models descending by predicted ``Q(prompt, model)``."""
        if candidates is None:
            cand_map: dict[str, str | ModelDescriptorFeatures | np.ndarray] = {
                k: v for k, v in self.model_vectors.items()
            }
        elif isinstance(candidates, Mapping):
            cand_map = dict(candidates)
        else:
            cand_map = {str(name): str(name) for name in candidates}

        scored: list[tuple[str, float]] = []
        for name, spec in cand_map.items():
            q_val = self.predict_q(v_prompt, spec)
            scored.append((name, float(q_val)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def fit(
        self,
        V_prompt: np.ndarray,
        models: np.ndarray | Sequence[str | ModelDescriptorFeatures | np.ndarray],
        targets: np.ndarray | Sequence[float],
        *,
        sample_weight: np.ndarray | Sequence[float] | None = None,
        l2_reg: float | None = None,
        max_iter: int = 80,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Fit ``W`` and ``b`` by L2-regularized batch logistic optimization (pure-NumPy L-BFGS)."""
        Vp = self._coerce_prompt_matrix(V_prompt)
        Vm = self._coerce_model_matrix(models)
        y = np.asarray(targets, dtype=np.float64).reshape(-1)
        if Vp.shape[0] != Vm.shape[0] or Vp.shape[0] != y.shape[0]:
            raise ValueError("V_prompt, models, and targets must share sample count")
        if Vp.shape[0] == 0:
            raise ValueError("Cannot fit on empty dataset")
        if not np.isfinite(y).all() or ((y < 0.0) | (y > 1.0)).any():
            raise ValueError("Logistic targets must lie in [0, 1]")

        if sample_weight is None:
            sw = np.ones(len(y), dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if sw.shape != y.shape or not np.isfinite(sw).all() or (sw < 0.0).any():
                raise ValueError("sample_weight must be non-negative and finite")
        weight_sum = float(np.sum(sw))
        if weight_sum <= 0.0:
            raise ValueError("Sum of sample_weight must be positive")
        norm_w = sw / weight_sum

        self._ensure_initialized(Vp.shape[1])
        reg = self.l2_reg if l2_reg is None else float(l2_reg)
        if reg < 0.0 or not math.isfinite(reg):
            raise ValueError("l2_reg must be finite and >= 0")

        dm, dp = self.model_dim, int(self.prompt_dim)

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w_mat = theta[:-1].reshape(dm, dp)
            b_val = float(theta[-1])
            logits = np.clip(np.sum((Vm @ w_mat) * Vp, axis=1) + b_val, -30.0, 30.0)
            probs = _sigmoid_array(logits)
            bce = -(
                y * np.log(np.clip(probs, 1e-12, 1.0))
                + (1.0 - y) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))
            )
            loss = float(np.sum(norm_w * bce) + 0.5 * reg * np.sum(w_mat * w_mat))
            err = norm_w * (probs - y)
            grad_w = Vm.T @ (err[:, None] * Vp) + reg * w_mat
            grad_b = float(np.sum(err))
            return loss, np.concatenate([grad_w.ravel(), [grad_b]])

        theta = np.zeros(dm * dp + 1, dtype=np.float64)
        mean_y = float(np.sum(norm_w * y))
        p0 = min(max(mean_y, 1e-4), 1.0 - 1e-4)
        theta[-1] = math.log(p0 / (1.0 - p0))

        s_hist: list[np.ndarray] = []
        y_hist: list[np.ndarray] = []
        rho_hist: list[float] = []
        m_hist = 10

        f, g = loss_and_grad(theta)
        iters_used = 0
        for it in range(max_iter):
            grad_norm = float(np.linalg.norm(g))
            if grad_norm <= tol:
                break
            iters_used = it + 1
            q = g.copy()
            alphas: list[float] = []
            for s_k, y_k, rho_k in reversed(list(zip(s_hist, y_hist, rho_hist))):
                alpha_k = rho_k * float(np.dot(s_k, q))
                alphas.append(alpha_k)
                q -= alpha_k * y_k
            gamma = (
                float(np.dot(s_hist[-1], y_hist[-1]) / max(np.dot(y_hist[-1], y_hist[-1]), 1e-16))
                if y_hist
                else 1.0
            )
            direction = gamma * q
            for (s_k, y_k, rho_k), alpha_k in zip(
                zip(s_hist, y_hist, rho_hist), reversed(alphas)
            ):
                beta_k = rho_k * float(np.dot(y_k, direction))
                direction += s_k * (alpha_k - beta_k)
            direction = -direction
            dg = float(np.dot(direction, g))
            if dg >= 0.0:
                direction = -g
                dg = float(np.dot(direction, g))

            step = 1.0
            theta_new = theta
            f_new, g_new = f, g
            accepted = False
            for _ in range(25):
                cand = theta + step * direction
                f_cand, g_cand = loss_and_grad(cand)
                if f_cand <= f + 1e-4 * step * dg:
                    theta_new, f_new, g_new = cand, f_cand, g_cand
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break

            s_vec = theta_new - theta
            y_vec = g_new - g
            sy = float(np.dot(s_vec, y_vec))
            if sy > 1e-12:
                if len(s_hist) >= m_hist:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)
            theta, f, g = theta_new, f_new, g_new

        self.W = theta[:-1].reshape(dm, dp).copy()
        self.b = float(theta[-1])
        self.updates += int(len(y))
        return {
            "iterations": iters_used,
            "loss": float(f),
            "grad_norm": float(np.linalg.norm(g)),
            "n_samples": int(len(y)),
            "model_dim": dm,
            "prompt_dim": dp,
        }

    def partial_fit(
        self,
        v_prompt: np.ndarray | Sequence[float],
        model: str | ModelDescriptorFeatures | np.ndarray | Sequence[Any],
        target: float | np.ndarray | Sequence[float],
        *,
        sample_weight: float | np.ndarray | Sequence[float] | None = None,
        lr: float | None = None,
    ) -> float:
        """Online / mini-batch L2-regularized logistic SGD update.

        Returns the updated predicted Q-value (scalar input) or mean batch BCE loss.
        """
        Vp = self._coerce_prompt_matrix(v_prompt)
        single_mode = isinstance(model, (str, ModelDescriptorFeatures)) or (
            isinstance(model, np.ndarray) and model.ndim == 1
        )
        if single_mode and Vp.shape[0] == 1:
            v_m = self._resolve_model_vector(model)
            if v_m is None:
                return 0.5
            Vm = v_m.reshape(1, -1)
        else:
            Vm = self._coerce_model_matrix(model)  # type: ignore[arg-type]

        y = np.asarray(target, dtype=np.float64).reshape(-1)
        if Vp.shape[0] != Vm.shape[0] or Vp.shape[0] != y.shape[0]:
            raise ValueError("Batch dimensions of v_prompt, model, and target must match")
        if not np.isfinite(y).all() or ((y < 0.0) | (y > 1.0)).any():
            raise ValueError("target must lie in [0, 1]")

        if sample_weight is None:
            norm_w = np.full(len(y), 1.0 / len(y), dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if sw.shape != y.shape or not np.isfinite(sw).all() or (sw < 0.0).any():
                raise ValueError("sample_weight must be non-negative and finite")
            w_sum = float(np.sum(sw))
            if w_sum <= 0.0:
                raise ValueError("Sum of sample_weight must be positive")
            norm_w = sw / w_sum

        self._ensure_initialized(Vp.shape[1])
        assert self.W is not None

        step_lr = self.learning_rate if lr is None else float(lr)
        if step_lr <= 0.0 or not math.isfinite(step_lr):
            raise ValueError("lr must be finite and > 0")

        logits = np.clip(np.sum((Vm @ self.W) * Vp, axis=1) + self.b, -30.0, 30.0)
        probs = _sigmoid_array(logits)
        err = norm_w * (probs - y)
        grad_w = Vm.T @ (err[:, None] * Vp) + self.l2_reg * self.W
        grad_b = float(np.sum(err))

        self.W -= step_lr * grad_w
        self.b -= step_lr * grad_b
        self.updates += int(len(y))

        if single_mode and Vp.shape[0] == 1:
            return self.predict_q(Vp[0], Vm[0])
        updated_probs = _sigmoid_array(np.sum((Vm @ self.W) * Vp, axis=1) + self.b)
        return compute_log_loss(y, updated_probs)

    def save(self, path: str | Path) -> None:
        """Persist versioned predictor weights and metadata safely to ``.npz``."""
        if self.W is None or self.prompt_dim is None:
            raise ValueError("Cannot save an uninitialized BilinearDescriptorPredictor")
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            dest,
            W=self.W.astype(np.float64),
            b=np.array([float(self.b)], dtype=np.float64),
            updates=np.array([int(self.updates)], dtype=np.int64),
            format_version=np.array([PREDICTOR_FORMAT_VERSION], dtype=np.int64),
            model_dim=np.array([int(self.model_dim)], dtype=np.int64),
            prompt_dim=np.array([int(self.prompt_dim)], dtype=np.int64),
            l2_reg=np.array([float(self.l2_reg)], dtype=np.float64),
            learning_rate=np.array([float(self.learning_rate)], dtype=np.float64),
        )

    def load(self, path: str | Path) -> bool:
        """Load predictor weights from ``.npz`` fail-closed without mutating on error."""
        from zipfile import BadZipFile

        def _read_int(data: Any, key: str) -> int:
            arr = np.asarray(data[key])
            if (
                arr.shape != (1,)
                or not np.issubdtype(arr.dtype, np.integer)
                or np.issubdtype(arr.dtype, np.bool_)
            ):
                raise ValueError(f"{key} must be a 1-element integer array")
            return int(arr[0])

        try:
            with np.load(path, allow_pickle=False) as data:
                version = _read_int(data, "format_version")
                model_dim = _read_int(data, "model_dim")
                prompt_dim = _read_int(data, "prompt_dim")
                updates = _read_int(data, "updates")
                weights = np.asarray(data["W"], dtype=np.float64)
                bias_arr = np.asarray(data["b"], dtype=np.float64).reshape(-1)
                l2_reg = (
                    float(np.asarray(data["l2_reg"], dtype=np.float64).reshape(-1)[0])
                    if "l2_reg" in data
                    else self.l2_reg
                )
                lr = (
                    float(np.asarray(data["learning_rate"], dtype=np.float64).reshape(-1)[0])
                    if "learning_rate" in data
                    else self.learning_rate
                )
            if (
                version != PREDICTOR_FORMAT_VERSION
                or model_dim != self.model_dim
                or prompt_dim <= 0
                or updates <= 0
                or weights.shape != (model_dim, prompt_dim)
                or bias_arr.size != 1
                or not np.isfinite(weights).all()
                or not np.isfinite(bias_arr).all()
                or not math.isfinite(l2_reg)
                or not math.isfinite(lr)
            ):
                return False
            self.prompt_dim = prompt_dim
            self.W = weights.copy()
            self.b = float(bias_arr[0])
            self.updates = updates
            self.l2_reg = l2_reg
            self.learning_rate = lr
            return True
        except (
            FileNotFoundError,
            KeyError,
            ValueError,
            IndexError,
            TypeError,
            OSError,
            EOFError,
            BadZipFile,
        ):
            return False


def compute_binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney AUROC with average-rank tie handling."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(yt > 0.5))
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    y_sorted = yt[order] > 0.5
    s_sorted = ys[order]
    ranks = np.arange(1, len(yt) + 1, dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = float(np.mean(ranks[i:j]))
        i = j
    u_stat = float(np.sum(ranks[y_sorted]) - n_pos * (n_pos + 1) / 2.0)
    return float(u_stat / (n_pos * n_neg))


def compute_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary cross-entropy / log-loss for targets in [0, 1]."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))


def paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Compute paired bootstrap confidence interval for ``metric(a) - metric(b)``."""
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)
    n = len(yt)
    if n == 0 or len(pa) != n or len(pb) != n:
        raise ValueError("y_true, pred_a, and pred_b must share non-zero length")

    point_a = float(metric_fn(yt, pa))
    point_b = float(metric_fn(yt, pb))
    point_diff = point_a - point_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        sample = rng.integers(0, n, size=n)
        diffs[idx] = float(metric_fn(yt[sample], pa[sample]) - metric_fn(yt[sample], pb[sample]))

    ci_low = float(np.quantile(diffs, alpha / 2.0))
    ci_high = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    p_non_improve = (
        float(np.mean(diffs <= 0.0)) if higher_is_better else float(np.mean(diffs >= 0.0))
    )
    return {
        "metric_a": point_a,
        "metric_b": point_b,
        "diff": point_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_non_improvement": p_non_improve,
    }
