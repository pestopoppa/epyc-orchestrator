"""First-class ``(model, effort)`` reasoning-level routing action space (TD-34).

Implements the non-inference action-space contract from
``handoffs/active/routing-program.md:87-88``:

1. Action space is keyed by **physical model identity** (the 4 physical models in
   ``orchestration/model_descriptors.yaml``), never by logical role labels.
2. Effort levels are gated against ``orchestration/reasoning_effort_certifications.yaml``
   when present, with explicit fail-closed defaults (``("off",)`` when uncertified).
3. Enforces the Qwen3.6+ constraint: effort ``"off"`` / ``"none"`` MUST set
   ``enable_thinking=False`` via ``chat_template_kwargs`` on the chat-completions
   lane and MUST NEVER rely on ``thinking_budget_tokens=0``.
4. Strictly gated behind ``features().reasoning_level_routing_action`` (default
   ``False``): when OFF, live routing kwargs remain 100% unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DESCRIPTORS_PATH = _REPO_ROOT / "orchestration" / "model_descriptors.yaml"
DEFAULT_CERTIFICATIONS_PATH = (
    _REPO_ROOT / "orchestration" / "reasoning_effort_certifications.yaml"
)

OFF_EFFORTS: frozenset[str] = frozenset({"off", "none"})
THINKING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
EFFORT_ORDER: tuple[str, ...] = ("off", "none", *THINKING_EFFORTS)
VALID_EFFORTS: frozenset[str] = frozenset(EFFORT_ORDER)
FAIL_CLOSED_DEFAULT_EFFORTS: tuple[str, ...] = ("off",)

_EFFORT_RANK: dict[str, int] = {
    "off": 0,
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "xhigh": 4,
}

_COMPLEXITY_BAND_TARGET: dict[str, str] = {
    "off": "off",
    "none": "off",
    "trivial": "off",
    "simple": "off",
    "low": "low",
    "easy": "low",
    "medium": "medium",
    "moderate": "medium",
    "standard": "medium",
    "high": "high",
    "hard": "high",
    "complex": "high",
    "xhigh": "xhigh",
    "extreme": "xhigh",
    "frontier": "xhigh",
}

# Compatibility mapping for E-1 ladder IDs if referenced in certifications.
_LADDER_ID_TO_EFFORT: dict[str, str] = {
    "l0": "off",
    "l1": "off",
    "l2": "off",
    "l3": "off",
    "l4": "medium",
}


def reasoning_level_routing_action_enabled() -> bool:
    """Return True iff ``features().reasoning_level_routing_action`` is enabled."""
    try:
        from src.features import features as _get_features

        return bool(_get_features().reasoning_level_routing_action)
    except Exception:  # noqa: BLE001 - fail closed when features unavailable
        return False


def _normalize_effort(effort: Any) -> str:
    if not isinstance(effort, str):
        raise ValueError(f"effort must be a string, got {effort!r}")
    norm = effort.strip().lower()
    if norm in _LADDER_ID_TO_EFFORT:
        norm = _LADDER_ID_TO_EFFORT[norm]
    if norm not in VALID_EFFORTS:
        raise ValueError(
            f"unsupported reasoning effort {effort!r}; expected one of {EFFORT_ORDER}"
        )
    return norm


def _validate_and_normalize_kwargs(
    effort: str,
    enable_thinking: bool,
    raw_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(enable_thinking, bool):
        raise ValueError(f"enable_thinking must be a bool, got {enable_thinking!r}")

    ctk = dict(raw_kwargs or {})
    if "thinking_budget_tokens" in ctk:
        raise ValueError(
            "thinking_budget_tokens must not appear in chat_template_kwargs; "
            "Qwen3.6+ off/none effort requires chat_template_kwargs.enable_thinking=False"
        )

    if effort in OFF_EFFORTS:
        if enable_thinking is not False:
            raise ValueError(
                f"effort={effort!r} requires enable_thinking=False (Qwen3.6+ invariant)"
            )
        if "enable_thinking" in ctk and ctk["enable_thinking"] is not False:
            raise ValueError(
                f"effort={effort!r} requires chat_template_kwargs['enable_thinking']=False"
            )
        ctk["enable_thinking"] = False
        ctk.pop("reasoning_effort", None)
        return ctk

    if enable_thinking is not True:
        raise ValueError(
            f"thinking effort={effort!r} requires enable_thinking=True"
        )
    if "enable_thinking" in ctk and ctk["enable_thinking"] is not True:
        raise ValueError(
            f"thinking effort={effort!r} requires chat_template_kwargs['enable_thinking']=True"
        )
    if "reasoning_effort" in ctk:
        existing = str(ctk["reasoning_effort"]).strip().lower()
        if existing != effort:
            raise ValueError(
                f"chat_template_kwargs['reasoning_effort']={existing!r} conflicts with effort={effort!r}"
            )
    ctk["enable_thinking"] = True
    ctk["reasoning_effort"] = effort
    return ctk


@dataclass(frozen=True)
class PhysicalModelDescriptor:
    """Minimal physical model record loaded from ``orchestration/model_descriptors.yaml``."""

    model_id: str
    family: str
    display_name: str
    roles: tuple[str, ...]
    default_enable_thinking: bool | None
    thinking_control_mode: str | None
    thinking_control_source: str | None


@dataclass(frozen=True)
class ReasoningAction:
    """First-class ``(model_id, effort)`` action with Qwen3.6+ chat-template enforcement."""

    model_id: str
    effort: str
    enable_thinking: bool
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        model_key = str(self.model_id or "").strip()
        if not model_key:
            raise ValueError("model_id must be a non-empty physical model identifier")
        norm_effort = _normalize_effort(self.effort)
        normalized_ctk = _validate_and_normalize_kwargs(
            norm_effort,
            self.enable_thinking,
            self.chat_template_kwargs,
        )
        object.__setattr__(self, "model_id", model_key)
        object.__setattr__(self, "effort", norm_effort)
        object.__setattr__(self, "chat_template_kwargs", normalized_ctk)


def build_reasoning_action(
    model_id: str,
    effort: str,
    *,
    extra_chat_template_kwargs: Mapping[str, Any] | None = None,
) -> ReasoningAction:
    """Construct a validated ``ReasoningAction`` enforcing the Qwen3.6+ thinking invariant."""
    norm_effort = _normalize_effort(effort)
    enable_thinking = norm_effort not in OFF_EFFORTS
    ctk = dict(extra_chat_template_kwargs or {})
    ctk["enable_thinking"] = enable_thinking
    if enable_thinking:
        ctk["reasoning_effort"] = norm_effort
    return ReasoningAction(
        model_id=model_id,
        effort=norm_effort,
        enable_thinking=enable_thinking,
        chat_template_kwargs=ctk,
    )


def load_physical_models(
    descriptors_path: Path | None = None,
) -> tuple[PhysicalModelDescriptor, ...]:
    """Load the physical model lineup from ``orchestration/model_descriptors.yaml``."""
    target = descriptors_path or DEFAULT_MODEL_DESCRIPTORS_PATH
    if not target.exists():
        raise ValueError(f"model_descriptors.yaml missing at {target}")
    try:
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"failed to load {target}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), list):
        raise ValueError(f"{target} missing 'models' list")

    out: list[PhysicalModelDescriptor] = []
    seen: set[str] = set()
    for row in doc["models"]:
        if not isinstance(row, dict):
            continue
        model_id = str(row.get("model_id") or "").strip()
        if not model_id:
            raise ValueError(f"{target} contains model entry without model_id")
        if model_id in seen:
            raise ValueError(f"{target} contains duplicate model_id {model_id!r}")
        seen.add(model_id)
        role_bindings = row.get("role_bindings")
        roles_raw = (
            role_bindings.get("roles") if isinstance(role_bindings, dict) else ()
        ) or ()
        roles = tuple(str(r).strip() for r in roles_raw if str(r).strip())
        accel = row.get("acceleration") if isinstance(row.get("acceleration"), dict) else {}
        tc = (
            accel.get("thinking_control")
            if isinstance(accel.get("thinking_control"), dict)
            else {}
        )
        raw_enable = accel.get("enable_thinking")
        enable_thinking = raw_enable if isinstance(raw_enable, bool) else None
        out.append(
            PhysicalModelDescriptor(
                model_id=model_id,
                family=str(row.get("family") or "").strip(),
                display_name=str(row.get("display_name") or model_id).strip(),
                roles=roles,
                default_enable_thinking=enable_thinking,
                thinking_control_mode=(
                    str(tc["mode"]).strip() if tc.get("mode") is not None else None
                ),
                thinking_control_source=(
                    str(tc["source"]).strip() if tc.get("source") is not None else None
                ),
            )
        )
    if not out:
        raise ValueError(f"{target} defines zero physical models")
    return tuple(out)


def _extract_efforts_from_cert_entry(entry: Any) -> list[str]:
    if isinstance(entry, str):
        return [_normalize_effort(entry)]
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        return [_normalize_effort(item) for item in entry]
    if not isinstance(entry, dict):
        return []

    raw_efforts: list[Any] = []
    for list_key in ("efforts", "certified_efforts", "levels"):
        val = entry.get(list_key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            raw_efforts.extend(val)
    for scalar_key in ("effort", "level"):
        val = entry.get(scalar_key)
        if isinstance(val, str) and val.strip():
            raw_efforts.append(val)
    return [_normalize_effort(item) for item in raw_efforts]


def _ordered_unique_efforts(efforts: Sequence[str]) -> tuple[str, ...]:
    normalized = {_normalize_effort(e) for e in efforts}
    return tuple(e for e in EFFORT_ORDER if e in normalized)


def load_certified_effort_map(
    descriptors_path: Path | None = None,
    certifications_path: Path | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build ``{model_id: certified_efforts}`` with explicit fail-closed defaults.

    Reads physical models from ``model_descriptors.yaml`` and overlays any certified
    efforts recorded in ``reasoning_effort_certifications.yaml`` (``model_certifications``
    or ``role_certifications`` mapped back to physical ``model_id``). Any uncertified or
    missing model fails closed to ``("off",)``.
    """
    models = load_physical_models(descriptors_path)
    role_to_model: dict[str, str] = {}
    for model in models:
        for role in model.roles:
            role_to_model.setdefault(role, model.model_id)

    cert_path = certifications_path or DEFAULT_CERTIFICATIONS_PATH
    discovered: dict[str, list[str]] = {model.model_id: [] for model in models}

    if cert_path.exists():
        try:
            ledger = yaml.safe_load(cert_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning(
                "Unreadable reasoning_effort_certifications.yaml at %s (%s); failing closed to %s",
                cert_path,
                exc,
                FAIL_CLOSED_DEFAULT_EFFORTS,
            )
            ledger = None

        if isinstance(ledger, dict):
            model_certs = ledger.get("model_certifications")
            if isinstance(model_certs, dict):
                for model_id, entry in model_certs.items():
                    if model_id in discovered:
                        try:
                            discovered[model_id].extend(
                                _extract_efforts_from_cert_entry(entry)
                            )
                        except ValueError as exc:
                            logger.warning(
                                "Invalid certification entry for model %s (%s); ignoring",
                                model_id,
                                exc,
                            )

            role_certs = ledger.get("role_certifications")
            if isinstance(role_certs, dict):
                for role_name, entry in role_certs.items():
                    model_id = role_to_model.get(str(role_name))
                    if model_id is not None:
                        try:
                            discovered[model_id].extend(
                                _extract_efforts_from_cert_entry(entry)
                            )
                        except ValueError as exc:
                            logger.warning(
                                "Invalid certification entry for role %s (%s); ignoring",
                                role_name,
                                exc,
                            )

    certified_map: dict[str, tuple[str, ...]] = {}
    for model in models:
        efforts = discovered[model.model_id]
        if efforts:
            certified_map[model.model_id] = _ordered_unique_efforts(efforts)
        else:
            certified_map[model.model_id] = FAIL_CLOSED_DEFAULT_EFFORTS
    return certified_map


def enumerate_certified_actions(
    descriptors_path: Path | None = None,
    certifications_path: Path | None = None,
    *,
    certified_map: Mapping[str, Sequence[str]] | None = None,
) -> tuple[ReasoningAction, ...]:
    """Enumerate all valid ``ReasoningAction`` tuples over ``physical_models x certified_efforts``."""
    models = load_physical_models(descriptors_path)
    resolved_map = (
        {
            k: (_ordered_unique_efforts(v) if v else FAIL_CLOSED_DEFAULT_EFFORTS)
            for k, v in certified_map.items()
        }
        if certified_map is not None
        else load_certified_effort_map(descriptors_path, certifications_path)
    )

    actions: list[ReasoningAction] = []
    for model in models:
        efforts = resolved_map.get(model.model_id) or FAIL_CLOSED_DEFAULT_EFFORTS
        for effort in efforts:
            actions.append(build_reasoning_action(model.model_id, effort))
    return tuple(actions)


def select_reasoning_action(
    model_id: str,
    complexity_band: str,
    certified_map: Mapping[str, Sequence[str]] | None = None,
    *,
    descriptors_path: Path | None = None,
    certifications_path: Path | None = None,
) -> ReasoningAction:
    """Select a certified ``ReasoningAction`` for ``(model_id, complexity_band)``.

    Fails closed:
    - Rejects unknown or role-named ``model_id`` values not in ``model_descriptors.yaml``.
    - Falls back to ``effort="off"`` (``enable_thinking=False``) when ``model_id`` has no
      certified efforts or ``complexity_band`` is unknown.
    - Picks the highest certified effort at or below the requested complexity target.
    """
    models = load_physical_models(descriptors_path)
    valid_model_ids = {m.model_id for m in models}
    model_key = str(model_id or "").strip()
    if model_key not in valid_model_ids:
        raise ValueError(
            f"unknown physical model_id {model_id!r}; action space requires one of {sorted(valid_model_ids)}"
        )

    resolved_map = (
        certified_map
        if certified_map is not None
        else load_certified_effort_map(descriptors_path, certifications_path)
    )
    raw_efforts = resolved_map.get(model_key) if isinstance(resolved_map, Mapping) else None
    if not raw_efforts:
        return build_reasoning_action(model_key, "off")

    certified = _ordered_unique_efforts(raw_efforts)
    band_key = str(complexity_band or "").strip().lower()
    target_effort = _COMPLEXITY_BAND_TARGET.get(band_key, "off")
    target_rank = _EFFORT_RANK[target_effort]

    eligible = [e for e in certified if _EFFORT_RANK[e] <= target_rank]
    chosen = eligible[-1] if eligible else certified[0]
    return build_reasoning_action(model_key, chosen)


def action_to_serving_kwargs(action: ReasoningAction) -> dict[str, Any]:
    """Convert a ``ReasoningAction`` into ``/v1/chat/completions`` request kwargs.

    Enforces the Qwen3.6+ constraint: ``off`` / ``none`` efforts emit
    ``chat_template_kwargs={"enable_thinking": False}`` and NEVER emit
    ``thinking_budget_tokens=0``.
    """
    validated = ReasoningAction(
        model_id=action.model_id,
        effort=action.effort,
        enable_thinking=action.enable_thinking,
        chat_template_kwargs=action.chat_template_kwargs,
    )
    return {
        "chat_template_kwargs": dict(validated.chat_template_kwargs),
    }


def apply_reasoning_action_if_enabled(
    request_kwargs: Mapping[str, Any] | None,
    *,
    action: ReasoningAction | None = None,
    model_id: str | None = None,
    complexity_band: str = "medium",
    certified_map: Mapping[str, Sequence[str]] | None = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Apply ``action`` to ``request_kwargs`` only when ``reasoning_level_routing_action`` is ON.

    When OFF (the default), returns a shallow copy of ``request_kwargs`` with zero mutation.
    """
    base = dict(request_kwargs or {})
    active = reasoning_level_routing_action_enabled() if enabled is None else bool(enabled)
    if not active:
        return base

    chosen = action
    if chosen is None:
        if not model_id:
            raise ValueError("model_id or action is required when reasoning_level_routing_action is ON")
        chosen = select_reasoning_action(model_id, complexity_band, certified_map)

    serving_kwargs = action_to_serving_kwargs(chosen)
    existing_ctk = base.get("chat_template_kwargs")
    merged_ctk = dict(existing_ctk) if isinstance(existing_ctk, Mapping) else {}
    merged_ctk.update(serving_kwargs["chat_template_kwargs"])
    if chosen.effort in OFF_EFFORTS:
        merged_ctk.pop("reasoning_effort", None)
        merged_ctk["enable_thinking"] = False
    base["chat_template_kwargs"] = merged_ctk
    base.pop("thinking_budget_tokens", None)
    return base
