"""RTG-DUR-1: when is a per-role / per-model wall-clock duration baseline still TRUE?

`orchestration/derived/duration_baselines_by_role.json` prices the reward's speed
axis (RTG-09). It is a MEASURED distribution of how long a role's tasks took on the
model that served the role at the time. It was static: generated once, and nothing
noticed when a role's model changed (`architect_general` Flash-Next since 2026-09-27
was priced against the pre-swap distribution) or when the kernel / reward era moved.

This module is the refusal rule, pure and read-only: given the artifact, the CURRENT
role->model binding (derived `stack_priors.yaml`, descriptor v3 `model_descriptors.yaml`,
and/or `model_registry.yaml`) and the era registry, it says per role and per model
identity whether the entry may price a reward and, if not, why. It never regenerates
anything: regeneration changes the reward, which is an era decision for the operator
(`instrument_eras.yaml` is human-amendment-only).

Refusal reasons (a role is USABLE only with none):
  no_model_stamp        entry carries no `bound_model_id`: a v1 artifact cannot prove
                        which model its numbers describe, so it is unverifiable
  model_changed         the role's current model differs from the stamped one
  role_not_bound        the role is absent from the live stack (retired / never bound)
  model_not_bound       the model_id in `models` is absent from live role bindings
  window_before_era     the entry's first observation predates the latest era boundary
                        (routing_reward / autopilot_speed / cpu_bench): the distribution
                        straddles a reward or kernel change and prices neither side
  window_before_lineup  the entry's first observation predates the bound model's lineup date
  expired               the artifact is older than `max_age_days`
  low_n                 fewer than `min_n` observations

Model-identity keying (`models` alongside `roles`):
  Derived v2+ artifacts carry both `roles[role]` (each stamped with `bound_model_id`)
  and `models[model_id]` (keyed by descriptor v3 `model_id`). When a role is repointed
  to another physical model, its cached role entry is invalidated (`model_changed`) rather
  than silently reused across model generations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

# Era scopes whose boundary invalidates a duration distribution: E18 changed what the
# reward does with duration, a kernel cutover changes how long a token takes, and an
# autopilot_speed boundary is the relaunch fence. Eval-quality eras do not move wall
# clock, so they are deliberately absent.
ERA_FENCE_SCOPES = ("routing_reward", "autopilot_speed", "cpu_bench")

DEFAULT_MAX_AGE_DAYS = 60
DEFAULT_MIN_N = 30

REASONS = (
    "no_model_stamp",
    "model_changed",
    "role_not_bound",
    "model_not_bound",
    "window_before_era",
    "window_before_lineup",
    "expired",
    "low_n",
)


@dataclass
class RoleVerdict:
    role: str
    reasons: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return not self.reasons


@dataclass
class ModelVerdict:
    model_id: str
    reasons: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return not self.reasons


@dataclass
class FreshnessReport:
    verdicts: dict[str, RoleVerdict]
    era_floor_utc: str | None
    era_floor_id: str | None
    unbaselined_live_roles: list[str]
    model_verdicts: dict[str, ModelVerdict] = field(default_factory=dict)
    binding_mismatches: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def usable_roles(self) -> set[str]:
        return {r for r, v in self.verdicts.items() if v.usable}

    @property
    def stale_roles(self) -> dict[str, list[str]]:
        return {r: v.reasons for r, v in self.verdicts.items() if not v.usable}

    @property
    def usable_models(self) -> set[str]:
        return {m for m, v in self.model_verdicts.items() if v.usable}

    @property
    def stale_models(self) -> dict[str, list[str]]:
        return {m: v.reasons for m, v in self.model_verdicts.items() if not v.usable}

    @property
    def ok(self) -> bool:
        """True only if every baselined role/model is usable AND no live role lacks a baseline."""
        return (
            not self.stale_roles
            and not self.unbaselined_live_roles
            and not self.stale_models
            and not self.binding_mismatches
        )

    def structured_warnings(self) -> list[dict[str, Any]]:
        """Machine-readable structured staleness/mismatch warnings for logger & compiler."""
        warnings: list[dict[str, Any]] = []
        for role, verdict in sorted(self.verdicts.items()):
            if verdict.usable:
                continue
            detail = verdict.detail
            warnings.append(
                {
                    "event": "duration_baseline_stale",
                    "scope": "role",
                    "role": role,
                    "reasons": list(verdict.reasons),
                    "stamped_model_id": detail.get("stamped_model"),
                    "current_model_id": detail.get("current_model"),
                    "first_ts": detail.get("first_ts"),
                    "last_ts": detail.get("last_ts"),
                    "era_floor_id": self.era_floor_id,
                    "era_floor_utc": self.era_floor_utc,
                    "lineup_date": detail.get("lineup_date"),
                    "message": (
                        f"duration baseline for {role}: STALE ({', '.join(verdict.reasons)})"
                    ),
                }
            )
        for model_id, verdict in sorted(self.model_verdicts.items()):
            if verdict.usable:
                continue
            detail = verdict.detail
            warnings.append(
                {
                    "event": "duration_baseline_model_stale",
                    "scope": "model",
                    "model_id": model_id,
                    "reasons": list(verdict.reasons),
                    "first_ts": detail.get("first_ts"),
                    "last_ts": detail.get("last_ts"),
                    "era_floor_id": self.era_floor_id,
                    "era_floor_utc": self.era_floor_utc,
                    "lineup_date": detail.get("lineup_date"),
                    "message": (
                        f"duration baseline for model {model_id}: STALE ({', '.join(verdict.reasons)})"
                    ),
                }
            )
        for role, info in sorted(self.binding_mismatches.items()):
            warnings.append(
                {
                    "event": "duration_baseline_binding_mismatch",
                    "scope": "binding",
                    "role": role,
                    **info,
                    "message": (
                        f"role {role} binding mismatch across registry artifacts: {info}"
                    ),
                }
            )
        for role in self.unbaselined_live_roles:
            warnings.append(
                {
                    "event": "duration_baseline_missing",
                    "scope": "role",
                    "role": role,
                    "era_floor_id": self.era_floor_id,
                    "era_floor_utc": self.era_floor_utc,
                    "message": (
                        f"duration baseline for live role {role}: MISSING (duration term skipped)"
                    ),
                }
            )
        return warnings

    def lines(self) -> list[str]:
        out = []
        for role, reasons in sorted(self.stale_roles.items()):
            out.append(f"duration baseline for {role}: STALE ({', '.join(reasons)})")
        for model_id, reasons in sorted(self.stale_models.items()):
            out.append(f"duration baseline for model {model_id}: STALE ({', '.join(reasons)})")
        for role, info in sorted(self.binding_mismatches.items()):
            out.append(f"duration baseline binding mismatch for {role}: {info}")
        for role in self.unbaselined_live_roles:
            out.append(f"duration baseline for live role {role}: MISSING (duration term skipped)")
        return out


def parse_ts(value: Any) -> datetime | None:
    """Parse an ISO timestamp (Z or offset, naive = UTC) or a bare date; None if not one."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value.strip():
        # YAML may have loaded an unquoted date as datetime.date
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


_FILE_CACHE: dict[tuple[str, str, int, int], Any] = {}


def _stat_key(kind: str, path: Path) -> tuple[str, str, int, int] | None:
    try:
        resolved = path.resolve()
        st = resolved.stat()
        return (kind, str(resolved), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def current_role_bindings(stack_priors_path: Path) -> dict[str, str]:
    """{role: model_id} for every LIVE-STACK role in the derived stack priors."""
    path = Path(stack_priors_path)
    key = _stat_key("stack_priors", path)
    if key is not None and key in _FILE_CACHE:
        return dict(_FILE_CACHE[key])
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    roles = doc.get("roles") or {}
    out: dict[str, str] = {}
    for name, rec in roles.items():
        if not isinstance(rec, Mapping):
            continue
        if rec.get("deployment_status") != "live_stack":
            continue
        model_id = rec.get("model_id")
        if isinstance(model_id, str) and model_id:
            out[str(rec.get("role") or name)] = model_id
    if key is not None:
        _FILE_CACHE[key] = dict(out)
    return out


def descriptor_role_bindings(descriptors_path: Path) -> dict[str, str]:
    """{role: model_id} from descriptor v3 `models[*].role_bindings.roles`."""
    path = Path(descriptors_path)
    key = _stat_key("descriptors", path)
    if key is not None and key in _FILE_CACHE:
        return dict(_FILE_CACHE[key])
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, str] = {}
    for model in doc.get("models") or []:
        if not isinstance(model, Mapping):
            continue
        model_id = model.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            continue
        bindings = model.get("role_bindings")
        if not isinstance(bindings, Mapping):
            continue
        for role in bindings.get("roles") or []:
            if isinstance(role, str) and role:
                out[role] = model_id
    if key is not None:
        _FILE_CACHE[key] = dict(out)
    return out


def registry_role_bindings(registry_path: Path) -> dict[str, str]:
    """{role: model_id} from `model_registry.yaml` via canonical model_id."""
    from src.registry.model_descriptors import _canonical_model_id

    path = Path(registry_path)
    key = _stat_key("registry", path)
    if key is not None and key in _FILE_CACHE:
        return dict(_FILE_CACHE[key])
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    roles = doc.get("roles") or {}
    out: dict[str, str] = {}
    for role, rec in roles.items():
        if not isinstance(role, str) or not isinstance(rec, Mapping):
            continue
        if role.startswith("draft_"):
            continue
        model = rec.get("model")
        if not isinstance(model, Mapping):
            continue
        name = model.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        quant = model.get("quant")
        quant_str = str(quant) if isinstance(quant, str) and quant.strip() else None
        out[role] = _canonical_model_id(name, quant_str)
    if key is not None:
        _FILE_CACHE[key] = dict(out)
    return out


def resolve_role_bindings(
    stack_priors_path: Path | None = None,
    *,
    descriptors_path: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Resolve `{role: model_id}` from stack_priors, descriptors v3, and/or model_registry.

    Prefers `stack_priors_path` when present, falling back to `descriptors_path`
    then `registry_path`. When multiple sources exist, records any disagreement on
    overlapping live roles in `binding_mismatches`.
    """
    sources: dict[str, dict[str, str]] = {}
    if stack_priors_path is not None and Path(stack_priors_path).exists():
        sources["stack_priors"] = current_role_bindings(stack_priors_path)
    if descriptors_path is not None and Path(descriptors_path).exists():
        sources["model_descriptors"] = descriptor_role_bindings(descriptors_path)
    if registry_path is not None and Path(registry_path).exists():
        sources["model_registry"] = registry_role_bindings(registry_path)

    primary_name = next(
        (k for k in ("stack_priors", "model_descriptors", "model_registry") if sources.get(k)),
        None,
    )
    primary = dict(sources[primary_name]) if primary_name else {}
    mismatches: dict[str, dict[str, str]] = {}
    for role, model_id in primary.items():
        disagreements: dict[str, str] = {}
        for src_name, mapping in sources.items():
            other = mapping.get(role)
            if other is not None and other != model_id:
                disagreements[src_name] = other
        if disagreements:
            mismatches[role] = {primary_name: model_id, **disagreements}  # type: ignore[dict-item]
    return primary, mismatches


def extract_lineup_dates(
    doc: Mapping[str, Any] | None = None,
    *,
    explicit: Mapping[str, Any] | None = None,
) -> dict[str, datetime]:
    """Parse per-role or per-model lineup change timestamps from explicit map and artifact."""
    out: dict[str, datetime] = {}
    for source in (
        (doc.get("lineup_dates") if isinstance(doc, Mapping) else None),
        (doc.get("model_lineup_dates") if isinstance(doc, Mapping) else None),
        explicit,
    ):
        if not isinstance(source, Mapping):
            continue
        for key, raw_ts in source.items():
            ts = parse_ts(raw_ts)
            if ts is not None and isinstance(key, str) and key:
                out[key] = ts
    return out


def era_floor(
    eras_path: Path,
    *,
    now: datetime | None = None,
    scopes: Iterable[str] = ERA_FENCE_SCOPES,
) -> tuple[datetime | None, str | None]:
    """Latest era boundary (`from` <= now) among `scopes`; (None, None) if there is none.

    Rows without `from` (candidate-binary bindings) carry no cutover claim and are
    skipped, same as the registry's own consumers.
    """
    now = now or datetime.now(timezone.utc)
    path = Path(eras_path)
    key = _stat_key("eras", path)
    if key is not None and key in _FILE_CACHE:
        entries = _FILE_CACHE[key]
    else:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries = []
        for era in doc.get("eras") or []:
            if not isinstance(era, Mapping):
                continue
            scope = era.get("scope")
            start = parse_ts(era.get("from"))
            if isinstance(scope, str) and start is not None:
                entries.append((scope, start, str(era.get("id"))))
        if key is not None:
            _FILE_CACHE[key] = entries
    scopes = set(scopes)
    best: tuple[datetime, str] | None = None
    for scope, start, era_id in entries:
        if scope not in scopes or start > now:
            continue
        if best is None or start >= best[0]:
            best = (start, era_id)
    return (best[0], best[1]) if best else (None, None)


def evaluate(
    doc: Mapping[str, Any],
    bindings: Mapping[str, str],
    *,
    floor: datetime | None,
    floor_id: str | None = None,
    now: datetime | None = None,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    min_n: int = DEFAULT_MIN_N,
    lineup_dates: Mapping[str, Any] | None = None,
    binding_mismatches: Mapping[str, dict[str, str]] | None = None,
) -> FreshnessReport:
    """Verdict per baselined role and model. Pure: no I/O, no clock unless `now` is omitted."""
    now = now or datetime.now(timezone.utc)
    verdicts: dict[str, RoleVerdict] = {}
    model_verdicts: dict[str, ModelVerdict] = {}
    parsed_lineup = extract_lineup_dates(doc, explicit=lineup_dates)
    generated = parse_ts(doc.get("generated_at_utc"))
    expired = (
        generated is None or (now - generated).total_seconds() > max_age_days * 86400.0
    )
    roles = doc.get("roles") if isinstance(doc.get("roles"), Mapping) else {}
    for role, stats in roles.items():
        verdict = RoleVerdict(role=str(role))
        stats = stats if isinstance(stats, Mapping) else {}
        stamp = stats.get("bound_model_id") or stats.get("model_id")
        if not isinstance(stamp, str) or not stamp:
            verdict.reasons.append("no_model_stamp")
        if role not in bindings:
            verdict.reasons.append("role_not_bound")
        elif isinstance(stamp, str) and stamp and stamp != bindings[role]:
            verdict.reasons.append("model_changed")
            verdict.detail["stamped_model"] = stamp
            verdict.detail["current_model"] = bindings[role]
        first = parse_ts(stats.get("first_ts"))
        if floor is not None and (first is None or first < floor):
            verdict.reasons.append("window_before_era")
            verdict.detail["era_floor"] = floor_id or floor.isoformat()
            verdict.detail["first_ts"] = stats.get("first_ts")
        lineup_dt = parsed_lineup.get(str(role))
        if lineup_dt is None and role in bindings:
            lineup_dt = parsed_lineup.get(bindings[role])
        if lineup_dt is None and isinstance(stamp, str) and stamp:
            lineup_dt = parsed_lineup.get(stamp)
        if lineup_dt is not None and (first is None or first < lineup_dt):
            verdict.reasons.append("window_before_lineup")
            verdict.detail["lineup_date"] = lineup_dt.isoformat()
            verdict.detail["first_ts"] = stats.get("first_ts")
        if expired:
            verdict.reasons.append("expired")
        n = stats.get("n")
        if not isinstance(n, int) or n < min_n:
            verdict.reasons.append("low_n")
        verdicts[str(role)] = verdict

    # Optional model-identity-keyed entries (`doc["models"][model_id]`)
    models = doc.get("models") if isinstance(doc.get("models"), Mapping) else {}
    live_models = set(bindings.values())
    for model_id, mstats in models.items():
        mverdict = ModelVerdict(model_id=str(model_id))
        mstats = mstats if isinstance(mstats, Mapping) else {}
        if str(model_id) not in live_models:
            mverdict.reasons.append("model_not_bound")
        mfirst = parse_ts(mstats.get("first_ts"))
        if floor is not None and (mfirst is None or mfirst < floor):
            mverdict.reasons.append("window_before_era")
            mverdict.detail["era_floor"] = floor_id or floor.isoformat()
            mverdict.detail["first_ts"] = mstats.get("first_ts")
        mlineup = parsed_lineup.get(str(model_id))
        if mlineup is not None and (mfirst is None or mfirst < mlineup):
            mverdict.reasons.append("window_before_lineup")
            mverdict.detail["lineup_date"] = mlineup.isoformat()
            mverdict.detail["first_ts"] = mstats.get("first_ts")
        if expired:
            mverdict.reasons.append("expired")
        mn = mstats.get("n")
        if not isinstance(mn, int) or mn < min_n:
            mverdict.reasons.append("low_n")
        model_verdicts[str(model_id)] = mverdict

    # A role may be covered via `roles` OR via `models[bindings[role]]` in model-keyed docs.
    covered_roles = set(verdicts) | {
        r for r, m_id in bindings.items() if m_id in model_verdicts
    }
    unbaselined = sorted(r for r in bindings if r not in covered_roles)
    return FreshnessReport(
        verdicts=verdicts,
        era_floor_utc=floor.isoformat() if floor else None,
        era_floor_id=floor_id,
        unbaselined_live_roles=unbaselined,
        model_verdicts=model_verdicts,
        binding_mismatches=dict(binding_mismatches or {}),
    )


def resolve_baselines_for_loader(
    doc: Mapping[str, Any],
    bindings: Mapping[str, str],
    *,
    report: FreshnessReport | None = None,
    enforce: bool = False,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Extract `{role: {p50_s, p90_s}}` and `{model_id: {p50_s, p90_s}}` from an artifact.

    When `enforce=True`, stale roles and stale models are excluded so callers skip the
    duration penalty instead of pricing a changed model against an outdated baseline.
    """
    roles = doc.get("roles") if isinstance(doc.get("roles"), Mapping) else {}
    models = doc.get("models") if isinstance(doc.get("models"), Mapping) else {}
    stale_roles = report.stale_roles if report is not None else {}
    stale_models = report.stale_models if report is not None else {}

    by_role: dict[str, dict[str, float]] = {}
    by_model: dict[str, dict[str, float]] = {}

    for model_id, mstats in models.items():
        if not isinstance(mstats, Mapping):
            continue
        if enforce and str(model_id) in stale_models:
            continue
        p50 = mstats.get("p50_s")
        p90 = mstats.get("p90_s")
        if isinstance(p50, (int, float)) and isinstance(p90, (int, float)):
            by_model[str(model_id)] = {"p50_s": float(p50), "p90_s": float(p90)}

    for role, stats in roles.items():
        if not isinstance(stats, Mapping):
            continue
        if enforce and str(role) in stale_roles:
            continue
        p50 = stats.get("p50_s")
        p90 = stats.get("p90_s")
        if isinstance(p50, (int, float)) and isinstance(p90, (int, float)):
            by_role[str(role)] = {"p50_s": float(p50), "p90_s": float(p90)}
            stamp = stats.get("bound_model_id") or stats.get("model_id")
            if isinstance(stamp, str) and stamp and stamp not in by_model:
                if not enforce or (str(role) not in stale_roles and stamp not in stale_models):
                    by_model[stamp] = {"p50_s": float(p50), "p90_s": float(p90)}

    # For live roles absent from `roles` (e.g. shared physical model like `worker_explore`),
    # resolve through `models[bindings[role]]` when fresh.
    for role, model_id in bindings.items():
        if role in by_role or role in roles:
            continue
        if enforce and (role in stale_roles or model_id in stale_models):
            continue
        if model_id in by_model:
            by_role[role] = dict(by_model[model_id])

    return by_role, by_model


def check_files(
    baselines_path: Path,
    stack_priors_path: Path,
    eras_path: Path,
    *,
    now: datetime | None = None,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    min_n: int = DEFAULT_MIN_N,
    descriptors_path: Path | None = None,
    registry_path: Path | None = None,
    lineup_dates: Mapping[str, Any] | None = None,
) -> FreshnessReport:
    """File-level wrapper. A missing/unreadable artifact is every role stale, not an exception."""
    import json

    now = now or datetime.now(timezone.utc)
    bindings, mismatches = resolve_role_bindings(
        stack_priors_path,
        descriptors_path=descriptors_path,
        registry_path=registry_path,
    )
    floor, floor_id = era_floor(eras_path, now=now)
    try:
        doc = json.loads(Path(baselines_path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            doc = {}
    except (OSError, ValueError):
        doc = {}
    return evaluate(
        doc,
        bindings,
        floor=floor,
        floor_id=floor_id,
        now=now,
        max_age_days=max_age_days,
        min_n=min_n,
        lineup_dates=lineup_dates,
        binding_mismatches=mismatches,
    )
