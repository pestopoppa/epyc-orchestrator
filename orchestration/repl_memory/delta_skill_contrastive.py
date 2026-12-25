"""Failure-contrastive delta-skills, BM25 drift retrieval and stale-skill decay.

Everything is gated by ``skillbank_failure_contrastive`` (default OFF); with the
flag off every entry point is a no-op (None / {} / []).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np

from .skill_bank import Skill

if TYPE_CHECKING:
    from .skill_bank import SkillBank

_ENV = "ORCHESTRATOR_SKILLBANK_FAILURE_CONTRASTIVE"
_TRUE = {"1", "true", "yes", "on"}


def failure_contrastive_enabled(override: Optional[bool] = None) -> bool:
    if override is not None:
        return bool(override)
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(_ENV)
        if raw is not None and str(raw).strip() != "":
            return str(raw).strip().lower() in _TRUE
    except Exception:  # pragma: no cover - defensive
        pass
    try:
        from src.features import features

        return bool(features().skillbank_failure_contrastive)
    except Exception:  # pragma: no cover - defensive
        return False


@dataclass(frozen=True)
class DeltaSkillPayload:
    failure_symptom: str
    violated_assumption: str
    corrected_rule: str
    transition_edge: str

    def to_dict(self) -> dict[str, str]:
        return {
            "failure_symptom": self.failure_symptom,
            "violated_assumption": self.violated_assumption,
            "corrected_rule": self.corrected_rule,
            "transition_edge": self.transition_edge,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeltaSkillPayload":
        return cls(
            failure_symptom=str(data.get("failure_symptom", "")),
            violated_assumption=str(data.get("violated_assumption", "")),
            corrected_rule=str(data.get("corrected_rule", "")),
            transition_edge=str(data.get("transition_edge", "")),
        )

    def to_principle(self) -> str:
        return (
            f"Assumption '{self.violated_assumption}' failed ({self.transition_edge}). "
            f"Instead: {self.corrected_rule}"
        )

    def to_when_to_apply(self) -> str:
        return f"When you observe: {self.failure_symptom}"


@dataclass(frozen=True)
class StaleSkillDecayConfig:
    decay_factor: float = 0.55
    min_weight: float = 0.05
    confidence_penalty: float = 0.15
    min_confidence: float = 0.05
    quarantine_failure_streak: int = 2
    quarantine_weight_floor: float = 0.25
    success_weight_recovery: float = 0.10
    success_confidence_boost: float = 0.05


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize_bm25(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _skill_text(skill: Skill) -> str:
    parts = [skill.title, skill.principle, skill.when_to_apply]
    if skill.delta_metadata:
        parts.extend(str(v) for _, v in sorted(skill.delta_metadata.items()))
    return " ".join(parts)


def bm25_score_skills(
    query_text: str,
    skills: Sequence[Skill],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[Skill, float]]:
    """Deterministic BM25 * retrieval_weight; quarantined skills excluded."""
    q_tokens = tokenize_bm25(query_text)
    active = [s for s in skills if not s.quarantined]
    if not q_tokens or not active:
        return []
    docs = [Counter(tokenize_bm25(_skill_text(s))) for s in active]
    lens = [sum(d.values()) for d in docs]
    avg = (sum(lens) / len(lens)) or 1.0
    n = len(active)
    df = {t: sum(1 for d in docs if t in d) for t in set(q_tokens)}
    scored: list[tuple[Skill, float]] = []
    for skill, doc, dl in zip(active, docs, lens):
        score = 0.0
        for t in set(q_tokens):
            tf = doc.get(t, 0)
            if not tf:
                continue
            idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg))
        score *= skill.retrieval_weight
        if score > 0:
            scored.append((skill, score))
    scored.sort(key=lambda p: (-p[1], p[0].id))
    return scored


def distill_contrastive_delta_skill(
    skill_bank: "SkillBank",
    *,
    failure_symptom: str,
    violated_assumption: str,
    corrected_rule: str,
    transition_edge: str,
    task_types: Sequence[str] = ("*",),
    source_trajectory_ids: Sequence[str] = (),
    teacher_model: str = "contrastive_delta",
    embedding: Optional[np.ndarray] = None,
    enabled: Optional[bool] = None,
) -> Optional[Skill]:
    if not failure_contrastive_enabled(enabled):
        return None
    payload = DeltaSkillPayload(
        failure_symptom, violated_assumption, corrected_rule, transition_edge
    )
    digest = hashlib.sha1(
        "|".join(payload.to_dict().values()).encode("utf-8")
    ).hexdigest()[:8]
    skill = Skill(
        id=f"fail_delta_{digest}",
        title=f"Delta: {transition_edge}"[:80],
        skill_type="failure_lesson",
        principle=payload.to_principle(),
        when_to_apply=payload.to_when_to_apply(),
        task_types=list(task_types),
        source_trajectory_ids=list(source_trajectory_ids),
        source_outcome="mixed",
        teacher_model=teacher_model,
        delta_metadata=payload.to_dict(),
        retrieval_weight=1.0,
        failure_streak=0,
        quarantined=False,
    )
    skill_bank.store(skill, embedding=embedding)
    return skill


def _g(d: Mapping[str, Any], *keys: str, default: str = "") -> str:
    for k in keys:
        v = d.get(k)
        if v not in (None, ""):
            return str(v)
    return default


def extract_delta_from_trajectory_pair(
    skill_bank: "SkillBank",
    failed_attempt: Mapping[str, Any],
    recovered_attempt: Mapping[str, Any],
    *,
    enabled: Optional[bool] = None,
    embedding: Optional[np.ndarray] = None,
) -> Optional[Skill]:
    if not failure_contrastive_enabled(enabled):
        return None
    cited = list(failed_attempt.get("cited_skill_ids") or [])
    if cited:
        apply_skill_outcome_feedback(skill_bank, cited, success=False, enabled=True)
    f_role = _g(failed_attempt, "role", "stage", "action", default="unknown")
    r_role = _g(recovered_attempt, "role", "stage", "action", default="unknown")
    edge = _g(recovered_attempt, "transition_edge") or f"{f_role}->{r_role}"
    symptom = _g(failed_attempt, "failure_symptom", "error", "verdict", "reason")
    assumption = _g(
        failed_attempt, "violated_assumption", "assumption",
        default=f"{f_role} output was acceptable",
    )
    rule = _g(
        recovered_attempt, "corrected_rule", "fix", "correction", "strategy", "summary",
        default=f"escalate to {r_role}",
    )
    if not symptom:
        return None
    ids = [
        str(i)
        for i in (failed_attempt.get("trajectory_id"), recovered_attempt.get("trajectory_id"))
        if i
    ]
    task_type = _g(failed_attempt, "task_type", default="*")
    return distill_contrastive_delta_skill(
        skill_bank,
        failure_symptom=symptom,
        violated_assumption=assumption,
        corrected_rule=rule,
        transition_edge=edge,
        task_types=(task_type,),
        source_trajectory_ids=ids,
        embedding=embedding,
        enabled=True,
    )


def apply_skill_outcome_feedback(
    skill_bank: "SkillBank",
    skill_ids: Sequence[str],
    *,
    success: bool,
    config: Optional[StaleSkillDecayConfig] = None,
    enabled: Optional[bool] = None,
) -> dict[str, dict[str, Any]]:
    if not failure_contrastive_enabled(enabled):
        return {}
    cfg = config or StaleSkillDecayConfig()
    out: dict[str, dict[str, Any]] = {}
    for sid in skill_ids:
        skill = skill_bank.get_by_id(sid)
        if skill is None:
            continue
        if success:
            weight = min(1.0, skill.retrieval_weight + cfg.success_weight_recovery)
            conf = min(1.0, skill.confidence + cfg.success_confidence_boost)
            streak = 0
            quarantined = skill.quarantined
        else:
            weight = max(cfg.min_weight, skill.retrieval_weight * cfg.decay_factor)
            conf = max(cfg.min_confidence, skill.confidence - cfg.confidence_penalty)
            streak = skill.failure_streak + 1
            quarantined = (
                skill.quarantined
                or streak >= cfg.quarantine_failure_streak
                or weight <= cfg.quarantine_weight_floor
            )
        skill_bank.update(
            sid,
            retrieval_weight=weight,
            confidence=conf,
            failure_streak=streak,
            quarantined=quarantined,
        )
        out[sid] = {
            "retrieval_weight": weight,
            "confidence": conf,
            "failure_streak": streak,
            "quarantined": quarantined,
        }
    return out
