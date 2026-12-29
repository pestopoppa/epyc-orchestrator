"""Option C unified CPU typed-decision sidecar profile registry & family resolver.

Operator-approved Option C (2026-11-30, ``RFC-LOOPED-QWEN35-ELEPHANT1-20261130``):
run BOTH #40a damped Forward-Euler latent-loop-optimized ``Q8_0`` models on EPYC
CPU (``0 MiB`` MI210 VRAM; ``13.2 GiB`` combined host RAM = ``1.1%`` of ``1.13 TB``)
and dispatch every typed-decision call by question family:

* ``routing_decider_domain`` — **elephant-1** (``Q8_0``, ``8.9 GiB``, non-causal
  two-block ``openjev``): ``LLAMA_QWEN35_EULER_LOOP=14:18:2:block:0.0:overwrite``
  (``known 81.85%``, ``fresh_known 81.95%``, ``ECE 0.0368``; ``qwen35.cpp``
  commits ``858ab4376`` / ``59536262b``). Handles:
  ``domain``, ``coherence``, ``tool_selection``, ``routing``, ``prepared_action``,
  ``tool_args``, ``codemode_tools``, ``credibility_judge``.
* ``routing_decider_priority`` — **KnowLine-4B-Gen5.5** (``Q8_0``, ``4.3 GiB``,
  causal ``--header`` mode, weight-folded RMSNorm ``T=1.50`` -> external ``T=1.0``):
  ``LLAMA_QWEN35_EULER_LOOP=12:16:2:block:0.0:overwrite`` (``pfc 55.15%``,
  ``pwu 56.20%``, ``+10 pp`` over ``elephant-1``, ``0.978`` allowed mass).
  Handles: ``priority``, ``triage``, ``ood``, ``fast_gate``.

Gating contract:
    All runtime routing changes are strictly gated behind the default-False
    feature flag ``typed_decisions_cpu_sidecar`` in ``src/features.py``. When
    the flag is ``False``, :func:`resolve_sidecar_route` returns ``enabled=False``
    with the caller's ``fallback_role`` unchanged so 100% existing behavior is
    preserved with zero regressions.

Zero-process guarantee:
    This module NEVER launches, stops, or signals any ``llama-server`` process
    and performs zero network I/O. It owns pure configuration, question-family
    resolution, registry cross-checking, and backend-pin verification.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from src.features import features
from src.typed_decisions.decision_backend_pin import (
    EULER_LOOP_ENV,
    parse_euler_loop_spec,
)
from src.typed_decisions.types import Question, QuestionKind

#: Registry / stack role identifiers matching
#: ``orchestration/model_registry.yaml::champion_kernel_profiles.profiles.c26_20261130.roles``.
ROLE_DOMAIN = "routing_decider_domain"
ROLE_PRIORITY = "routing_decider_priority"

#: Feature-flag name gating Option C runtime routing.
FEATURE_FLAG_NAME = "typed_decisions_cpu_sidecar"

#: Authoritative kernel profile and #40a commits carrying damped Forward-Euler looping.
KERNEL_PROFILE_ID = "c26_20261130"
PHASE1_EULER_COMMITS: tuple[str, ...] = ("858ab4376", "59536262b")

#: Host footprint summary (CPU Q8_0 only; 0 MiB MI210 VRAM).
COMBINED_RAM_GIB = 13.2
HOST_RAM_TB = 1.13
VRAM_MIB = 0

#: Optional operator URL env overrides for the two CPU sidecar endpoints.
ENV_DOMAIN_SIDECAR_URL = "ORCHESTRATOR_TYPED_DECISIONS_DOMAIN_SIDECAR_URL"
ENV_PRIORITY_SIDECAR_URL = "ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_SIDECAR_URL"
DEFAULT_DOMAIN_SIDECAR_URL = "http://127.0.0.1:8197"
DEFAULT_PRIORITY_SIDECAR_URL = "http://127.0.0.1:8198"

#: Canonical Option C ``LLAMA_QWEN35_EULER_LOOP`` values.
ELEPHANT1_EULER_LOOP_SPEC = "14:18:2:block:0.0:overwrite"
KNOWLINE4B_EULER_LOOP_SPEC = "12:16:2:block:0.0:overwrite"


class QuestionFamily(str, Enum):
    """All Option C typed-decision question families across the 7 entry points."""

    # Handled by elephant-1 (routing_decider_domain, 14:18:2:block:0.0:overwrite)
    DOMAIN = "domain"
    COHERENCE = "coherence"
    TOOL_SELECTION = "tool_selection"
    ROUTING = "routing"
    PREPARED_ACTION = "prepared_action"
    TOOL_ARGS = "tool_args"
    CODEMODE_TOOLS = "codemode_tools"
    CREDIBILITY_JUDGE = "credibility_judge"

    # Handled by KnowLine-4B-Gen5.5 (routing_decider_priority, 12:16:2:block:0.0:overwrite)
    PRIORITY = "priority"
    TRIAGE = "triage"
    OOD = "ood"
    FAST_GATE = "fast_gate"


#: Domain-family set routed to ``elephant-1`` (``routing_decider_domain``).
DOMAIN_FAMILIES: frozenset[QuestionFamily] = frozenset(
    {
        QuestionFamily.DOMAIN,
        QuestionFamily.COHERENCE,
        QuestionFamily.TOOL_SELECTION,
        QuestionFamily.ROUTING,
        QuestionFamily.PREPARED_ACTION,
        QuestionFamily.TOOL_ARGS,
        QuestionFamily.CODEMODE_TOOLS,
        QuestionFamily.CREDIBILITY_JUDGE,
    }
)

#: Priority/triage/OOD/fast-gate set routed to ``KnowLine-4B-Gen5.5`` (``routing_decider_priority``).
PRIORITY_FAMILIES: frozenset[QuestionFamily] = frozenset(
    {
        QuestionFamily.PRIORITY,
        QuestionFamily.TRIAGE,
        QuestionFamily.OOD,
        QuestionFamily.FAST_GATE,
    }
)

#: Canonical question-family -> sidecar role map (total over :class:`QuestionFamily`).
QUESTION_FAMILY_TO_ROLE: Mapping[QuestionFamily, str] = {
    **{fam: ROLE_DOMAIN for fam in DOMAIN_FAMILIES},
    **{fam: ROLE_PRIORITY for fam in PRIORITY_FAMILIES},
}

#: Alias table normalizing hyphenated/surface/split names to :class:`QuestionFamily`.
_FAMILY_ALIASES: Mapping[str, QuestionFamily] = {
    # Domain / elephant-1 aliases
    "domain": QuestionFamily.DOMAIN,
    "known": QuestionFamily.DOMAIN,
    "fresh_known": QuestionFamily.DOMAIN,
    "factual": QuestionFamily.DOMAIN,
    "coherence": QuestionFamily.COHERENCE,
    "coherence_judge": QuestionFamily.COHERENCE,
    "coherence-judge": QuestionFamily.COHERENCE,
    "typed_judge": QuestionFamily.COHERENCE,
    "typed-judge": QuestionFamily.COHERENCE,
    "tool_selection": QuestionFamily.TOOL_SELECTION,
    "tool-selection": QuestionFamily.TOOL_SELECTION,
    "tool_selector": QuestionFamily.TOOL_SELECTION,
    "tool-selector": QuestionFamily.TOOL_SELECTION,
    "routing": QuestionFamily.ROUTING,
    "route": QuestionFamily.ROUTING,
    "chat_pipeline.routing": QuestionFamily.ROUTING,
    "routing_replay": QuestionFamily.ROUTING,
    "prepared_action": QuestionFamily.PREPARED_ACTION,
    "prepared-action": QuestionFamily.PREPARED_ACTION,
    "tool_args": QuestionFamily.TOOL_ARGS,
    "tool-args": QuestionFamily.TOOL_ARGS,
    "tool_choice_args": QuestionFamily.TOOL_ARGS,
    "tool-choice-args": QuestionFamily.TOOL_ARGS,
    "codemode_tools": QuestionFamily.CODEMODE_TOOLS,
    "codemode-tools": QuestionFamily.CODEMODE_TOOLS,
    "codemode": QuestionFamily.CODEMODE_TOOLS,
    "repl_classify": QuestionFamily.CODEMODE_TOOLS,
    "credibility_judge": QuestionFamily.CREDIBILITY_JUDGE,
    "credibility-judge": QuestionFamily.CREDIBILITY_JUDGE,
    "credibility": QuestionFamily.CREDIBILITY_JUDGE,
    "pilot_judge": QuestionFamily.CREDIBILITY_JUDGE,
    # Priority / KnowLine-4B-Gen5.5 aliases
    "priority": QuestionFamily.PRIORITY,
    "pfc": QuestionFamily.PRIORITY,
    "pwu": QuestionFamily.PRIORITY,
    "priority_forced_choice": QuestionFamily.PRIORITY,
    "priority_with_unknown": QuestionFamily.PRIORITY,
    "triage": QuestionFamily.TRIAGE,
    "escalation": QuestionFamily.TRIAGE,
    "ood": QuestionFamily.OOD,
    "jev_ood": QuestionFamily.OOD,
    "jev_ood_calibration": QuestionFamily.OOD,
    "tier_ablated": QuestionFamily.OOD,
    "unknown_abstention": QuestionFamily.OOD,
    "fast_gate": QuestionFamily.FAST_GATE,
    "fast-gate": QuestionFamily.FAST_GATE,
    "gate": QuestionFamily.FAST_GATE,
}

#: Question-id keywords indicating priority / triage / OOD / fast-gate handling.
_PRIORITY_QUESTION_ID_TOKENS: tuple[str, ...] = (
    "priority",
    "urgency",
    "triage",
    "severity",
    "escalat",
    "ood",
    "unknown",
    "abstain",
    "fast_gate",
    "fast-gate",
    "gate",
)


@dataclass(frozen=True)
class EulerLoopSpec:
    """Parsed #40a damped Forward-Euler latent loop configuration."""

    start_layer: int
    end_layer: int
    k: int
    mode: str
    cd_omega: float
    kv_mode: str

    def __post_init__(self) -> None:
        # Validate through the single stdlib parser shared with decision_backend_pin.
        parse_euler_loop_spec(self.to_env_value())

    @classmethod
    def parse(cls, raw: str) -> EulerLoopSpec:
        parsed = parse_euler_loop_spec(raw)
        return cls(
            start_layer=int(parsed["start_layer"]),
            end_layer=int(parsed["end_layer"]),
            k=int(parsed["k"]),
            mode=str(parsed["mode"]),
            cd_omega=float(parsed["cd_omega"]),
            kv_mode=str(parsed["kv_mode"]),
        )

    def to_env_value(self) -> str:
        return (
            f"{self.start_layer}:{self.end_layer}:{self.k}:"
            f"{self.mode}:{self.cd_omega}:{self.kv_mode}"
        )

    def to_env_dict(self) -> dict[str, str]:
        return {EULER_LOOP_ENV: self.to_env_value()}


@dataclass(frozen=True)
class SidecarProfile:
    """Immutable CPU Q8_0 sidecar profile for one half of the Option C pair."""

    role: str
    model_name: str
    model_file: str
    quant: str
    ram_gib: float
    vram_mib: int
    device: str
    recommended_topology: str
    attention_causal: bool
    use_header: bool
    prompt_mode: str
    euler_loop: EulerLoopSpec
    cli_flags: tuple[str, ...]
    noncausal_safety_flags: tuple[str, ...] = ()
    folded_norm_temperature: float | None = None
    external_temperature: float = 1.0
    kernel_commits: tuple[str, ...] = PHASE1_EULER_COMMITS
    kernel_profile: str = KERNEL_PROFILE_ID
    url_env: str = ""
    default_url: str = ""
    families: frozenset[QuestionFamily] = field(default_factory=frozenset)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    @property
    def euler_loop_spec(self) -> str:
        return self.euler_loop.to_env_value()

    def env_dict(self) -> dict[str, str]:
        return self.euler_loop.to_env_dict()

    def launch_cli_flags(self) -> tuple[str, ...]:
        """CPU-only CLI flags including required non-causal safety flags when applicable."""
        return self.cli_flags + self.noncausal_safety_flags

    def resolved_url(self, environ: Mapping[str, str] | None = None) -> str:
        env = os.environ if environ is None else environ
        raw = str(env.get(self.url_env, "") or "").strip() if self.url_env else ""
        if not raw and self.role in (ROLE_DOMAIN, ROLE_PRIORITY):
            from src.typed_decisions.mobius_client import (
                BACKEND_MOBIUS_LLAMACPP,
                ENV_DM_BACKEND,
                resolve_mobius_dm_url,
            )

            if str(env.get(ENV_DM_BACKEND, "") or "").strip().lower() == BACKEND_MOBIUS_LLAMACPP:
                return resolve_mobius_dm_url(env)
        return (raw or self.default_url).rstrip("/")

    def to_metadata_dict(self, *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
        return {
            "role": self.role,
            "model_name": self.model_name,
            "model_file": self.model_file,
            "quant": self.quant,
            "ram_gib": self.ram_gib,
            "vram_mib": self.vram_mib,
            "device": self.device,
            "recommended_topology": self.recommended_topology,
            "attention_causal": self.attention_causal,
            "use_header": self.use_header,
            "prompt_mode": self.prompt_mode,
            "euler_loop_env_key": EULER_LOOP_ENV,
            "euler_loop_spec": self.euler_loop_spec,
            "env": self.env_dict(),
            "cli_flags": list(self.cli_flags),
            "launch_cli_flags": list(self.launch_cli_flags()),
            "folded_norm_temperature": self.folded_norm_temperature,
            "external_temperature": self.external_temperature,
            "kernel_commits": list(self.kernel_commits),
            "kernel_profile": self.kernel_profile,
            "url": self.resolved_url(environ),
        }


#: Domain / general / coherence / tool / routing / judge profile (`elephant-1`).
ELEPHANT1_PROFILE = SidecarProfile(
    role=ROLE_DOMAIN,
    model_name="elephant-1",
    model_file="elephant-1.Q8_0.gguf",
    quant="Q8_0",
    ram_gib=8.9,
    vram_mib=VRAM_MIB,
    device="CPU",
    recommended_topology="half_cpu",
    attention_causal=False,
    use_header=False,
    prompt_mode="openjev_two_block",
    euler_loop=EulerLoopSpec.parse(ELEPHANT1_EULER_LOOP_SPEC),
    cli_flags=("-ngl", "0", "-dev", "none", "-t", "48"),
    noncausal_safety_flags=("--ctx-checkpoints", "0"),
    folded_norm_temperature=None,
    external_temperature=1.0,
    kernel_commits=PHASE1_EULER_COMMITS,
    kernel_profile=KERNEL_PROFILE_ID,
    url_env=ENV_DOMAIN_SIDECAR_URL,
    default_url=DEFAULT_DOMAIN_SIDECAR_URL,
    families=DOMAIN_FAMILIES,
    evidence={
        "known_acc_pct": 81.85,
        "known_gain_pp": 1.62,
        "fresh_known_acc_pct": 81.95,
        "ece": 0.0368,
        "cpu_48t_p50_ms": 1205,
        "cpu_24t_p50_ms": 1584,
        "gpu_cpu_parity": "150/150 (100.0%)",
        "vram_mib": 0,
    },
)

#: Priority / triage / OOD / fast-gate profile (`KnowLine-4B-Gen5.5`).
KNOWLINE4B_PROFILE = SidecarProfile(
    role=ROLE_PRIORITY,
    model_name="KnowLine-4B-Gen5.5",
    model_file="KnowLine-4B-Gen5.5.Q8_0.gguf",
    quant="Q8_0",
    ram_gib=4.3,
    vram_mib=VRAM_MIB,
    device="CPU",
    recommended_topology="half_cpu",
    attention_causal=True,
    use_header=True,
    prompt_mode="causal_header",
    euler_loop=EulerLoopSpec.parse(KNOWLINE4B_EULER_LOOP_SPEC),
    cli_flags=("-ngl", "0", "-dev", "none", "-t", "48"),
    noncausal_safety_flags=(),
    folded_norm_temperature=1.50,
    external_temperature=1.0,
    kernel_commits=PHASE1_EULER_COMMITS,
    kernel_profile=KERNEL_PROFILE_ID,
    url_env=ENV_PRIORITY_SIDECAR_URL,
    default_url=DEFAULT_PRIORITY_SIDECAR_URL,
    families=PRIORITY_FAMILIES,
    evidence={
        "pfc_acc_pct": 55.15,
        "pfc_gain_pp": 0.63,
        "pwu_acc_pct": 56.20,
        "pwu_gain_pp": 2.46,
        "priority_gain_vs_elephant1_pp": 10.0,
        "allowed_mass": 0.978,
        "tier_ablated_acc_pct": 79.30,
        "known_acc_pct": 76.24,
        "cpu_48t_p50_ms": 806,
        "cpu_24t_p50_ms": 1130,
        "gpu_cpu_parity": "150/150 (100.0%)",
        "vram_mib": 0,
    },
)

#: Role-indexed Option C sidecar profiles.
OPTION_C_PROFILES: Mapping[str, SidecarProfile] = {
    ROLE_DOMAIN: ELEPHANT1_PROFILE,
    ROLE_PRIORITY: KNOWLINE4B_PROFILE,
}


@dataclass(frozen=True)
class SidecarRouteResolution:
    """Resolved Option C dispatch target for a single typed-decision call."""

    enabled: bool
    family: QuestionFamily
    role: str
    profile: SidecarProfile | None
    use_header: bool
    euler_loop_spec: str | None
    env: Mapping[str, str]
    model_name: str | None
    model_file: str | None
    attention_causal: bool | None
    external_temperature: float
    url: str | None

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "question_family": self.family.value,
            "role": self.role,
            "model_name": self.model_name,
            "model_file": self.model_file,
            "euler_loop_env_key": EULER_LOOP_ENV if self.euler_loop_spec else None,
            "euler_loop_spec": self.euler_loop_spec,
            "use_header": self.use_header,
            "attention_causal": self.attention_causal,
            "external_temperature": self.external_temperature,
            "vram_mib": self.profile.vram_mib if self.profile is not None else None,
            "ram_gib": self.profile.ram_gib if self.profile is not None else None,
            "url": self.url,
        }


def cpu_sidecar_enabled() -> bool:
    """Return True iff the default-False ``typed_decisions_cpu_sidecar`` flag is on."""
    return bool(getattr(features(), FEATURE_FLAG_NAME, False))


def normalize_question_family(family: QuestionFamily | str) -> QuestionFamily:
    """Normalize a :class:`QuestionFamily` or alias string; fail closed on unknowns."""
    if isinstance(family, QuestionFamily):
        return family
    if not isinstance(family, str) or not family.strip():
        raise ValueError(f"invalid question_family: {family!r}")
    key = family.strip().lower()
    resolved = _FAMILY_ALIASES.get(key)
    if resolved is not None:
        return resolved
    # Accept hyphenated variants of any canonical value
    normalized = key.replace("-", "_")
    resolved = _FAMILY_ALIASES.get(normalized)
    if resolved is not None:
        return resolved
    valid = sorted(f.value for f in QuestionFamily)
    raise ValueError(f"unknown question_family {family!r}; valid families: {valid}")


def get_sidecar_profile(family: QuestionFamily | str) -> SidecarProfile:
    """Return the static Option C :class:`SidecarProfile` for ``family`` (ignoring flag state)."""
    norm = normalize_question_family(family)
    role = QUESTION_FAMILY_TO_ROLE[norm]
    return OPTION_C_PROFILES[role]


def get_profile_by_role(role: str | None) -> SidecarProfile | None:
    """Look up an Option C :class:`SidecarProfile` by sidecar role name, or ``None``."""
    if not isinstance(role, str) or not role.strip():
        return None
    return OPTION_C_PROFILES.get(role.strip())


def resolve_surface_family(
    surface: str | None,
    *,
    default: QuestionFamily = QuestionFamily.DOMAIN,
) -> QuestionFamily:
    """Map a call-site ``surface`` string to a :class:`QuestionFamily` deterministically."""
    if not isinstance(surface, str) or not surface.strip():
        return default
    raw = surface.strip().lower()
    if raw in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[raw]
    underscored = raw.replace("-", "_")
    if underscored in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[underscored]
    for token, fam in (
        ("priority", QuestionFamily.PRIORITY),
        ("triage", QuestionFamily.TRIAGE),
        ("ood", QuestionFamily.OOD),
        ("fast_gate", QuestionFamily.FAST_GATE),
        ("coherence", QuestionFamily.COHERENCE),
        ("credibility", QuestionFamily.CREDIBILITY_JUDGE),
        ("tool_selector", QuestionFamily.TOOL_SELECTION),
        ("tool_selection", QuestionFamily.TOOL_SELECTION),
        ("tool_arg", QuestionFamily.TOOL_ARGS),
        ("prepared_action", QuestionFamily.PREPARED_ACTION),
        ("codemode", QuestionFamily.CODEMODE_TOOLS),
        ("routing", QuestionFamily.ROUTING),
        ("route", QuestionFamily.ROUTING),
    ):
        if token in underscored:
            return fam
    return default


def resolve_sidecar_route(
    family: QuestionFamily | str,
    *,
    fallback_role: str,
    enabled: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> SidecarRouteResolution:
    """Resolve the Option C sidecar target for ``family``, gated by ``typed_decisions_cpu_sidecar``.

    When the flag is ``False`` (default), returns ``enabled=False`` and keeps
    ``fallback_role`` untouched so existing behavior is 100% preserved.
    """
    norm = normalize_question_family(family)
    is_enabled = cpu_sidecar_enabled() if enabled is None else bool(enabled)
    if not is_enabled:
        return SidecarRouteResolution(
            enabled=False,
            family=norm,
            role=fallback_role,
            profile=None,
            use_header=False,
            euler_loop_spec=None,
            env={},
            model_name=None,
            model_file=None,
            attention_causal=None,
            external_temperature=1.0,
            url=None,
        )
    profile = get_sidecar_profile(norm)
    return SidecarRouteResolution(
        enabled=True,
        family=norm,
        role=profile.role,
        profile=profile,
        use_header=profile.use_header,
        euler_loop_spec=profile.euler_loop_spec,
        env=profile.env_dict(),
        model_name=profile.model_name,
        model_file=profile.model_file,
        attention_causal=profile.attention_causal,
        external_temperature=profile.external_temperature,
        url=profile.resolved_url(environ),
    )


def classify_question_family(
    question: Question,
    *,
    default: QuestionFamily = QuestionFamily.DOMAIN,
) -> QuestionFamily:
    """Classify a single :class:`Question` into a question family using its id/options."""
    qid = str(question.id or "").strip().lower()
    if qid in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[qid]
    for token in _PRIORITY_QUESTION_ID_TOKENS:
        if token in qid:
            if "ood" in token or "unknown" in token or "abstain" in token:
                return QuestionFamily.OOD
            if "gate" in token:
                return QuestionFamily.FAST_GATE
            if "triage" in token or "escalat" in token:
                return QuestionFamily.TRIAGE
            return QuestionFamily.PRIORITY
    if question.kind is QuestionKind.CHOICE:
        opts = {str(o).strip().lower() for o in question.options}
        if "unknown" in opts and ({"low", "normal", "high", "critical"} & opts):
            return QuestionFamily.PRIORITY
        if {"low", "normal", "high", "critical"} <= opts:
            return QuestionFamily.PRIORITY
    return default


def split_questions_by_sidecar(
    questions: Sequence[Question],
    *,
    default_family: QuestionFamily = QuestionFamily.DOMAIN,
) -> dict[str, tuple[Question, ...]]:
    """Partition a mixed ``Question`` batch by Option C sidecar role (preserving order)."""
    buckets: dict[str, list[Question]] = {}
    for question in questions:
        fam = classify_question_family(question, default=default_family)
        role = QUESTION_FAMILY_TO_ROLE[fam]
        buckets.setdefault(role, []).append(question)
    return {role: tuple(qs) for role, qs in buckets.items()}


def load_registry_sidecar_profiles(
    registry_path: Path | str | None = None,
    *,
    kernel_profile: str = KERNEL_PROFILE_ID,
) -> dict[str, dict[str, Any]]:
    """Load the Option C sidecar role specs from ``orchestration/model_registry.yaml``."""
    import yaml

    path = (
        Path(registry_path)
        if registry_path is not None
        else Path(__file__).resolve().parents[2] / "orchestration" / "model_registry.yaml"
    )
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    profiles = (doc.get("champion_kernel_profiles") or {}).get("profiles") or {}
    prof = profiles.get(kernel_profile)
    if not isinstance(prof, dict):
        raise ValueError(
            f"kernel profile {kernel_profile!r} missing from {path} "
            f"(available: {sorted(profiles)})"
        )
    roles = prof.get("roles") or {}
    out: dict[str, dict[str, Any]] = {}
    for role_name in (ROLE_DOMAIN, ROLE_PRIORITY):
        entry = roles.get(role_name)
        if isinstance(entry, dict):
            out[role_name] = dict(entry)
    return out


def validate_option_c_pin(
    pin: Mapping[str, Any],
    family_or_role: QuestionFamily | str,
) -> SidecarProfile:
    """Fail-closed check that a captured ``decision_backend_pin`` matches Option C invariants."""
    profile = get_profile_by_role(str(family_or_role))
    if profile is None:
        profile = get_sidecar_profile(family_or_role)

    if pin.get("override_kv_banned") is not True:
        raise ValueError("Option C pin must enforce override_kv_banned=True")

    arch = pin.get("model_architecture")
    if arch != "qwen35":
        raise ValueError(
            f"Option C profile {profile.role!r} requires qwen35 architecture, got {arch!r}"
        )

    causal = pin.get("attention_causal")
    if causal is not profile.attention_causal:
        raise ValueError(
            f"Option C profile {profile.role!r} ({profile.model_name}) requires "
            f"attention_causal={profile.attention_causal!r}, got {causal!r}"
        )

    observed_loop = pin.get("euler_loop_spec")
    if not observed_loop:
        raise ValueError(
            f"Option C profile {profile.role!r} requires {EULER_LOOP_ENV}="
            f"{profile.euler_loop_spec!r}, got unset"
        )
    parsed = parse_euler_loop_spec(str(observed_loop))
    if parsed["canonical"] != profile.euler_loop_spec:
        raise ValueError(
            f"Option C profile {profile.role!r} {EULER_LOOP_ENV} mismatch: "
            f"expected {profile.euler_loop_spec!r}, got {parsed['canonical']!r}"
        )

    if not profile.attention_causal:
        nc_flags = pin.get("noncausal_argv_flags") or {}
        if nc_flags.get("ctx_checkpoints", 0) > 0:
            raise ValueError(
                f"Option C non-causal profile {profile.role!r} requires --ctx-checkpoints 0"
            )

    if profile.folded_norm_temperature is not None:
        if pin.get("folded_norm_guard") != "identity_only":
            raise ValueError(
                f"Option C profile {profile.role!r} ({profile.model_name}) requires "
                f"folded_norm_guard='identity_only' (folded T={profile.folded_norm_temperature})"
            )

    return profile


def option_c_summary(*, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return a JSON-serializable summary of the complete Option C configuration."""
    return {
        "feature_flag": FEATURE_FLAG_NAME,
        "enabled": cpu_sidecar_enabled(),
        "kernel_profile": KERNEL_PROFILE_ID,
        "kernel_commits": list(PHASE1_EULER_COMMITS),
        "combined_ram_gib": COMBINED_RAM_GIB,
        "vram_mib": VRAM_MIB,
        "profiles": {
            role: prof.to_metadata_dict(environ=environ)
            for role, prof in OPTION_C_PROFILES.items()
        },
        "family_mapping": {
            fam.value: {
                "role": QUESTION_FAMILY_TO_ROLE[fam],
                "model_name": OPTION_C_PROFILES[QUESTION_FAMILY_TO_ROLE[fam]].model_name,
                "model_file": OPTION_C_PROFILES[QUESTION_FAMILY_TO_ROLE[fam]].model_file,
                "euler_loop_spec": OPTION_C_PROFILES[QUESTION_FAMILY_TO_ROLE[fam]].euler_loop_spec,
                "use_header": OPTION_C_PROFILES[QUESTION_FAMILY_TO_ROLE[fam]].use_header,
                "attention_causal": OPTION_C_PROFILES[
                    QUESTION_FAMILY_TO_ROLE[fam]
                ].attention_causal,
            }
            for fam in QuestionFamily
        },
    }


__all__ = [
    "COMBINED_RAM_GIB",
    "DEFAULT_DOMAIN_SIDECAR_URL",
    "DEFAULT_PRIORITY_SIDECAR_URL",
    "DOMAIN_FAMILIES",
    "ELEPHANT1_EULER_LOOP_SPEC",
    "ELEPHANT1_PROFILE",
    "ENV_DOMAIN_SIDECAR_URL",
    "ENV_PRIORITY_SIDECAR_URL",
    "EULER_LOOP_ENV",
    "EulerLoopSpec",
    "FEATURE_FLAG_NAME",
    "HOST_RAM_TB",
    "KERNEL_PROFILE_ID",
    "KNOWLINE4B_EULER_LOOP_SPEC",
    "KNOWLINE4B_PROFILE",
    "OPTION_C_PROFILES",
    "PHASE1_EULER_COMMITS",
    "PRIORITY_FAMILIES",
    "QUESTION_FAMILY_TO_ROLE",
    "QuestionFamily",
    "ROLE_DOMAIN",
    "ROLE_PRIORITY",
    "SidecarProfile",
    "SidecarRouteResolution",
    "VRAM_MIB",
    "classify_question_family",
    "cpu_sidecar_enabled",
    "get_profile_by_role",
    "get_sidecar_profile",
    "load_registry_sidecar_profiles",
    "normalize_question_family",
    "option_c_summary",
    "resolve_sidecar_route",
    "resolve_surface_family",
    "split_questions_by_sidecar",
    "validate_option_c_pin",
]
