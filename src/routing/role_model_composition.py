"""TR-4.1 role-aware model composition (tri-role-coordinator-architecture).

Zero-inference plumbing: composes the per-call Trinity role axis with model
selection via the TR-1.3 decoupled ``(L + 3)`` action space — an independent
softmax over L physical models and an independent softmax over 3 roles, with
a model-keyed affinity bias coupling them. The affinity table is keyed by
*physical model* (descriptor-v3 model key), never by orchestrator role alias,
because several aliases share one physical model.

Everything here is pure; callers gate on ``role_aware_routing_enabled()``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.classifiers.role_taxonomy import (
    VALID_TRINITY_ROLES,
    TrinityRole,
    normalise_role,
    role_aware_routing_enabled,
)

TEMPLATE_PLANNING = "planning"
TEMPLATE_EXECUTION = "execution"
TEMPLATE_VERIFICATION = "verification"

_TEMPLATE_BY_ROLE: dict[str, str] = {
    TrinityRole.THINKER.value: TEMPLATE_PLANNING,
    TrinityRole.WORKER.value: TEMPLATE_EXECUTION,
    TrinityRole.VERIFIER.value: TEMPLATE_VERIFICATION,
}

# Additive logit bias per (descriptor-v3 physical model, trinity role).
# Models absent from the table are neutral (0.0). Keys are descriptor-v3
# physical model IDs from orchestration/model_descriptors.yaml, never role
# aliases (multiple aliases share one physical model).
DEFAULT_PHYSICAL_MODEL_ROLE_AFFINITY: dict[str, dict[str, float]] = {
    "qwen3.6-35b-a3b-mtp-q8_0": {"worker": 0.5, "thinker": -0.25, "verifier": 0.0},
    "qwen3.8-27b-q8_0": {"verifier": 0.5, "thinker": 0.35, "worker": 0.1},
    "qwen3.8-flash-next-ud-iq4_xs": {"thinker": 0.65, "verifier": 0.35, "worker": -0.25},
    "qwen3-vl-30b-a3b-q4_k_m": {"worker": 0.35, "verifier": 0.1, "thinker": -0.25},
}

# Optional static override map; when empty, resolve_physical_model consults
# orchestration/derived/stack_priors.yaml via load_stack_priors_physical_model_map().
DEFAULT_ROLE_ALIAS_TO_PHYSICAL_MODEL: dict[str, str] = {}

_DEFAULT_STACK_PRIORS_PATH = (
    Path(__file__).resolve().parents[2] / "orchestration" / "derived" / "stack_priors.yaml"
)


@lru_cache(maxsize=4)
def load_stack_priors_physical_model_map(
    priors_path: Path | None = None,
) -> dict[str, str]:
    """Load role-alias -> descriptor-v3 physical model ID map from stack_priors.yaml."""
    path = priors_path or _DEFAULT_STACK_PRIORS_PATH
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    roles = data.get("roles")
    if not isinstance(roles, Mapping):
        return {}
    mapping: dict[str, str] = {}
    for role_name, entry in roles.items():
        if not isinstance(entry, Mapping):
            continue
        identity = entry.get("identity")
        mid = (
            entry.get("model_id")
            or (identity.get("model_id") if isinstance(identity, Mapping) else None)
            or entry.get("physical_model")
        )
        if isinstance(mid, str) and mid.strip():
            mapping[str(role_name)] = mid.strip()
    return mapping

_PRIOR_ROLE_BONUS = 0.5
_SELECTED_LOGIT = 1.0

PhysicalModelResolver = Callable[[str], str]


@dataclass(frozen=True)
class RoleModelComposition:
    assigned_role: str
    physical_model: str
    selected_server_role: str
    model_probs: dict[str, float] = field(default_factory=dict)
    role_probs: dict[str, float] = field(default_factory=dict)
    prior_role: str | None = None
    template_mode: str = TEMPLATE_EXECUTION
    short_circuit_dispatch: bool = False
    short_circuit_reason: str | None = None
    flag_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def softmax(logits: Mapping[str, float]) -> dict[str, float]:
    if not logits:
        return {}
    peak = max(logits.values())
    exps = {k: math.exp(v - peak) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def role_template_mode(role: str) -> str:
    """thinker->planning, worker->execution, verifier->verification."""
    return _TEMPLATE_BY_ROLE[normalise_role(role)]


def resolve_physical_model(server_role: str, resolver: PhysicalModelResolver | None = None) -> str:
    if resolver is not None:
        return resolver(server_role)
    if server_role in DEFAULT_ROLE_ALIAS_TO_PHYSICAL_MODEL:
        return DEFAULT_ROLE_ALIAS_TO_PHYSICAL_MODEL[server_role]
    return load_stack_priors_physical_model_map().get(server_role, server_role)


def extract_prior_turn_role(source: Any) -> str | None:
    """Read the prior turn's ``assigned_role`` from history or metadata.

    Accepts a mapping (``assigned_role`` / ``prior_assigned_role`` keys) or a
    sequence of turn mappings/objects (latest last). Returns None on a first
    turn or when no turn carries a valid role (legacy pre-TR-2 turns).
    """
    if source is None:
        return None

    def _role_of(item: Any) -> str | None:
        if isinstance(item, Mapping):
            raw = item.get("assigned_role") or item.get("prior_assigned_role")
        else:
            raw = getattr(item, "assigned_role", None)
        if not isinstance(raw, str):
            return None
        cand = raw.strip().lower()
        return cand if cand in VALID_TRINITY_ROLES else None

    if isinstance(source, Mapping):
        return _role_of(source)
    if isinstance(source, (list, tuple)):
        for item in reversed(source):
            role = _role_of(item)
            if role is not None:
                return role
    return None


_ACCEPT_RE = re.compile(r"\baccept(?:ed|s)?\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|don't|do\s+not|won't|unable\s+to|"
    r"reject(?:ed|s)?|revise|revision|needs?[\s_]work|fail(?:ed|s)?)\b",
    re.IGNORECASE,
)


def should_short_circuit_verifier_accept(
    assigned_role: str, verdict_text: str | None
) -> tuple[bool, str | None]:
    """Fail-closed: only an explicit, un-negated ACCEPT from a Verifier."""
    if not isinstance(assigned_role, str) or (
        assigned_role.strip().lower() != TrinityRole.VERIFIER.value
    ):
        return False, None
    if not verdict_text or not _ACCEPT_RE.search(verdict_text):
        return False, None
    if _NEGATION_RE.search(verdict_text):
        return False, None
    return True, "verifier_accept"


def compose_role_and_model(
    *,
    assigned_role: str,
    selected_server_role: str,
    candidate_server_roles: list[str] | None = None,
    prior_role: str | None = None,
    verdict_text: str | None = None,
    affinity: Mapping[str, Mapping[str, float]] | None = None,
    resolver: PhysicalModelResolver | None = None,
    flag_enabled: bool = True,
) -> RoleModelComposition:
    """TR-1.3 independent role + model softmax with model-keyed affinity bias."""
    table = DEFAULT_PHYSICAL_MODEL_ROLE_AFFINITY if affinity is None else affinity
    role = normalise_role(assigned_role)
    prior = prior_role.strip().lower() if isinstance(prior_role, str) else None
    if prior not in VALID_TRINITY_ROLES:
        prior = None

    selected_model = resolve_physical_model(selected_server_role, resolver)
    models: list[str] = [selected_model]
    for cand in candidate_server_roles or []:
        m = resolve_physical_model(cand, resolver)
        if m not in models:
            models.append(m)

    model_logits = {
        m: (_SELECTED_LOGIT if m == selected_model else 0.0) + float(table.get(m, {}).get(role, 0.0))
        for m in models
    }
    role_logits = {r: 0.0 for r in sorted(VALID_TRINITY_ROLES)}
    role_logits[role] += _SELECTED_LOGIT
    if prior is not None:
        role_logits[prior] += _PRIOR_ROLE_BONUS

    stop, reason = should_short_circuit_verifier_accept(role, verdict_text)
    return RoleModelComposition(
        assigned_role=role,
        physical_model=selected_model,
        selected_server_role=selected_server_role,
        model_probs=softmax(model_logits),
        role_probs=softmax(role_logits),
        prior_role=prior,
        template_mode=role_template_mode(role),
        short_circuit_dispatch=stop,
        short_circuit_reason=reason,
        flag_enabled=flag_enabled,
    )


ROLE_TEMPLATE_DIRECTIVES: dict[str, str] = {
    TEMPLATE_PLANNING: (
        "Decompose the task into a concise, ordered plan; identify risks and "
        "dependencies before committing to an approach."
    ),
    TEMPLATE_EXECUTION: (
        "Carry out the task directly and completely; produce the requested "
        "artifact or answer without re-planning."
    ),
    TEMPLATE_VERIFICATION: (
        "Check the work against the task requirements; reply with an explicit "
        "ACCEPT or REJECT verdict and a brief justification."
    ),
}


def _composition_field(composition: Any, name: str) -> Any:
    if isinstance(composition, Mapping):
        return composition.get(name)
    return getattr(composition, name, None)


def apply_role_template_guidance(
    prompt: str, composition: Mapping[str, Any] | RoleModelComposition | None
) -> str:
    """Prepend ``[ROLE:<mode>] <directive>``; byte-identical no-op when flag OFF."""
    if composition is None or not role_aware_routing_enabled():
        return prompt
    mode = _composition_field(composition, "template_mode")
    directive = ROLE_TEMPLATE_DIRECTIVES.get(mode) if isinstance(mode, str) else None
    if directive is None:
        return prompt
    header = f"[ROLE:{mode}] {directive}"
    if prompt.startswith(header):
        return prompt
    return f"{header}\n\n{prompt}"


def evaluate_verifier_short_circuit(
    composition: Mapping[str, Any] | RoleModelComposition | None,
    verdict_text: str | None,
) -> tuple[bool, str | None]:
    """Flag-gated wrapper over ``should_short_circuit_verifier_accept``."""
    if composition is None or not role_aware_routing_enabled():
        return False, None
    role = _composition_field(composition, "assigned_role")
    if not isinstance(role, str):
        return False, None
    return should_short_circuit_verifier_accept(role, verdict_text)


def extract_prior_role_from_request(request: Any) -> str | None:
    """Prior-turn assigned_role from request metadata/messages/history (read-only)."""
    for attr in ("metadata", "messages", "history", "context"):
        source = getattr(request, attr, None)
        if not isinstance(source, (Mapping, list, tuple)):
            continue
        role = extract_prior_turn_role(source)
        if role is not None:
            return role
        if isinstance(source, Mapping):
            for key in ("history", "session_history", "turns", "messages"):
                nested = source.get(key)
                if isinstance(nested, (list, tuple)):
                    role = extract_prior_turn_role(nested)
                    if role is not None:
                        return role
    return None


# --- SPEC-DFLY21-SHARED-KV-INDEX-DESIGN-1: shared target KV vs drafter scratch ---
# ``RoleProfile`` itself lives in vram_bandwidth_admission.py (out of scope for
# this change), so the split accounting is a backwards-compatible wrapper that
# defaults both new fields to 0.

DFLY21_SPARSE_KEY_WINDOW = 2048  # ~2K constant sparse-key drafter window


@dataclass(frozen=True)
class SharedKVAccounting:
    """Shared target KV (owned by target) vs incremental drafter scratch."""

    shared_target_kv_bytes: int = 0
    incremental_drafter_scratch_bytes: int = 0

    def __post_init__(self) -> None:
        if self.shared_target_kv_bytes < 0 or self.incremental_drafter_scratch_bytes < 0:
            raise ValueError("byte counts must be >= 0")

    @property
    def total_bytes(self) -> int:
        return self.shared_target_kv_bytes + self.incremental_drafter_scratch_bytes


def compute_dfly21_shared_kv_vram(
    target_kv_bytes_per_token: int,
    target_ctx_tokens: int,
    drafter_scratch_bytes_per_key: int,
    sparse_key_window: int = DFLY21_SPARSE_KEY_WINDOW,
) -> SharedKVAccounting:
    """Target KV is counted once; the drafter adds only a constant-window scratch."""
    if min(target_kv_bytes_per_token, target_ctx_tokens, drafter_scratch_bytes_per_key, sparse_key_window) < 0:
        raise ValueError("inputs must be >= 0")
    return SharedKVAccounting(
        shared_target_kv_bytes=target_kv_bytes_per_token * target_ctx_tokens,
        incremental_drafter_scratch_bytes=drafter_scratch_bytes_per_key * sparse_key_window,
    )
