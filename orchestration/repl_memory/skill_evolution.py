"""
Skill evolution monitor — recursive improvement of distilled skills.

Implements SkillRL §3.3 (Recursive Skill Evolution):
1. Track per-skill effectiveness via retrieval + outcome correlation
2. Promote high-performing skills (confidence → 1.0)
3. Deprecate low-performing skills (confidence < threshold → deprecated)
4. Trigger re-distillation when skill accuracy drops

Key insight from SkillRL: skills that reduce escalation rate or improve
success rate on their target task_types should be reinforced. Skills that
don't correlate with success should decay and eventually be replaced.

Based on: SkillRL (Xia et al., arXiv:2602.08234, Feb 2026)
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional

from src.retrieval.tmem_supersession import ScopedSlotLineageStore, tmem_supersession_enabled

from .skill_bank import Skill, SkillBank

logger = logging.getLogger(__name__)


@dataclass
class EvolutionConfig:
    """Configuration for skill evolution monitoring.

    Attributes:
        promotion_threshold: Min effectiveness to promote (SkillRL: 0.8)
        deprecation_threshold: Max effectiveness before deprecation (SkillRL: 0.3)
        min_retrievals: Minimum retrievals before evaluating a skill
        decay_rate: Confidence decay per failed retrieval cycle
        promotion_boost: Confidence boost per successful retrieval cycle
        max_confidence: Ceiling for confidence scores
        stale_days: Days without retrieval before marking skill stale
    """

    promotion_threshold: float = 0.8
    deprecation_threshold: float = 0.3
    min_retrievals: int = 5
    decay_rate: float = 0.05
    promotion_boost: float = 0.03
    max_confidence: float = 0.95
    stale_days: int = 30


@dataclass
class EvolutionReport:
    """Summary of a single evolution cycle."""

    skills_evaluated: int = 0
    skills_promoted: int = 0
    skills_decayed: int = 0
    skills_deprecated: int = 0
    skills_stale: int = 0
    redistillation_candidates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skills_evaluated": self.skills_evaluated,
            "skills_promoted": self.skills_promoted,
            "skills_decayed": self.skills_decayed,
            "skills_deprecated": self.skills_deprecated,
            "skills_stale": self.skills_stale,
            "redistillation_candidates": self.redistillation_candidates,
        }


COMPRESSIVE_ENV = "ORCHESTRATOR_SWM_LITE_COMPRESSIVE_EVOLUTION"
CONFIRM_THRESHOLD = 2


def compressive_enabled() -> bool:
    return os.environ.get(COMPRESSIVE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class RuleEntry:
    """One consolidated rule with supersession lineage."""

    key: str
    text: str
    effective_from: int
    superseded_by: Optional[str] = None
    entry_id: str = ""


class CompressiveRuleStore:
    """Byte-budgeted per-key consolidation (replaces append-only prose).

    ``update(key, text, step)`` supersedes the live entry for ``key`` (links
    ``superseded_by``; new entry ``effective_from=step``) instead of appending.
    Superseded entries are dropped oldest-first when the byte budget is exceeded
    (live entries are compacted last). Episodes tagged against a superseded rule
    are flagged via ``flag_fn`` after ``CONFIRM_THRESHOLD`` confirming observations.
    """

    def __init__(
        self,
        byte_budget: int = 4096,
        flag_fn: Optional[Callable[[str, str], None]] = None,
        confirm_threshold: int = CONFIRM_THRESHOLD,
    ):
        self.byte_budget = byte_budget
        self.flag_fn = flag_fn
        self.confirm_threshold = confirm_threshold
        self.entries: List[RuleEntry] = []
        self._seq = 0
        self._pending: Dict[str, int] = {}  # old entry_id -> confirming observations
        self._episodes: Dict[str, List[str]] = {}  # entry_id -> episode ids
        self.flagged: List[tuple] = []  # (episode_id, superseded_entry_id)

    def live(self, key: str) -> Optional[RuleEntry]:
        for e in reversed(self.entries):
            if e.key == key and e.superseded_by is None:
                return e
        return None

    def tag_episode(self, entry_id: str, episode_id: str) -> None:
        self._episodes.setdefault(entry_id, []).append(episode_id)

    def update(self, key: str, text: str, step: int) -> RuleEntry:
        """Record an observed rule; a changed text supersedes the live entry."""
        cur = self.live(key)
        if cur is not None and cur.text == text:
            return cur
        self._seq += 1
        new = RuleEntry(key, text, step, None, f"r{self._seq}")
        if cur is not None:
            cur.superseded_by = new.entry_id
            self._pending[cur.entry_id] = 1  # the change itself is observation #1
        self.entries.append(new)
        self._compact()
        return new

    def confirm(self, superseded_id: str) -> bool:
        """Add a confirming observation; flags tagged episodes at the threshold."""
        if superseded_id not in self._pending:
            return False
        self._pending[superseded_id] += 1
        if self._pending[superseded_id] != self.confirm_threshold:
            return False
        for ep in self._episodes.get(superseded_id, []):
            self.flagged.append((ep, superseded_id))
            if self.flag_fn:
                self.flag_fn(ep, superseded_id)
        return True

    def size_bytes(self) -> int:
        return sum(len(e.text.encode("utf-8")) for e in self.entries)

    def _compact(self) -> None:
        while self.size_bytes() > self.byte_budget:
            victim = next((e for e in self.entries if e.superseded_by is not None), None)
            if victim is None:
                # only live entries left: truncate the oldest
                oldest = self.entries[0]
                over = self.size_bytes() - self.byte_budget
                raw = oldest.text.encode("utf-8")
                keep = max(0, len(raw) - over)
                oldest.text = raw[:keep].decode("utf-8", "ignore")
                if keep == 0 and len(self.entries) > 1:
                    self.entries.pop(0)
                if keep == 0 and len(self.entries) == 1:
                    break
                continue
            self.entries.remove(victim)


def scoped_lineage_store(
    rule_store: Optional[CompressiveRuleStore] = None,
) -> ScopedSlotLineageStore:
    """Scoped slot-lineage wrapper (confirm/coexist/supersede) over a CompressiveRuleStore."""
    return ScopedSlotLineageStore(rule_store if rule_store is not None else CompressiveRuleStore(1 << 20))


class EvolutionMonitor:
    """
    Monitors and evolves skill effectiveness over time.

    Runs periodically (e.g., after each distillation batch or daily)
    to update skill confidence scores based on observed outcomes.

    Workflow:
    1. For each active skill, compute effectiveness from outcome_tracker
    2. Promote skills above promotion_threshold (boost confidence)
    3. Decay skills below deprecation_threshold (reduce confidence)
    4. Deprecate skills with confidence < 0.1
    5. Flag stale skills (no retrievals in stale_days) for review
    6. Collect task_types needing re-distillation

    Usage:
        monitor = EvolutionMonitor(skill_bank)
        report = monitor.run_evolution_cycle(outcome_tracker)
    """

    def __init__(
        self,
        skill_bank: SkillBank,
        config: Optional[EvolutionConfig] = None,
    ):
        self.skill_bank = skill_bank
        self.config = config or EvolutionConfig()
        self.rule_store: Optional[CompressiveRuleStore] = None
        self.lineage_store: Optional[ScopedSlotLineageStore] = None

    def _lineage(self) -> Optional[ScopedSlotLineageStore]:
        if not tmem_supersession_enabled():
            return None
        if self.lineage_store is None:
            self.lineage_store = scoped_lineage_store()
        return self.lineage_store

    def _observe_skill(self, skill: Skill, predicate: str, value: Any) -> None:
        lineage = self._lineage()
        if lineage is not None:
            for scope in dict.fromkeys(skill.task_types or ["*"]):
                lineage.observe(skill.id, predicate, value, "skill", scope, step=skill.revision)

    def consolidate(
        self,
        observations: Iterable[tuple],
        byte_budget: int = 4096,
        flag_fn: Optional[Callable[[str, str], None]] = None,
        force: bool = False,
    ) -> Optional[CompressiveRuleStore]:
        """Compressive consolidation of (key, text, step) observations.

        Default OFF (flag ORCHESTRATOR_SWM_LITE_COMPRESSIVE_EVOLUTION or force=True);
        returns None when disabled so callers keep the legacy path.
        """
        if not (force or compressive_enabled()):
            return None
        if self.rule_store is None:
            self.rule_store = CompressiveRuleStore(byte_budget, flag_fn)
        lineage = self._lineage()
        for key, text, step in observations:
            self.rule_store.update(key, text, step)
            if lineage is not None:
                lineage.observe(key, "text", text, "rule", step=step)
        return self.rule_store

    def run_evolution_cycle(
        self,
        outcome_tracker: Optional["OutcomeTracker"] = None,
        *,
        evaluated_replacements: dict[str, EvaluatedReplacement] | None = None,
    ) -> EvolutionReport:
        """
        Run one evolution cycle across all active skills.

        Args:
            outcome_tracker: Optional tracker providing per-skill effectiveness
                scores. If None, uses retrieval_count heuristics only.
            evaluated_replacements: Opt-in candidate revisions keyed by parent skill ID.
                A submitted replacement takes precedence over confidence evolution.

        Returns:
            EvolutionReport with cycle statistics
        """
        report = EvolutionReport()

        skills = self.skill_bank.get_skills(deprecated=False, limit=500)
        now = datetime.now()

        for skill in skills:
            report.skills_evaluated += 1
            if evaluated_replacements is not None and skill.id in evaluated_replacements:
                if self._promote_replacement(skill, evaluated_replacements[skill.id]):
                    report.skills_promoted += 1
                continue

            self._observe_skill(skill, "confidence", skill.confidence)
            self._observe_skill(skill, "deprecated", skill.deprecated)

            # Get effectiveness score
            if outcome_tracker:
                effectiveness = outcome_tracker.get_skill_effectiveness(skill.id)
            else:
                effectiveness = self._heuristic_effectiveness(skill)

            # Skip skills without enough data
            if skill.retrieval_count < self.config.min_retrievals:
                # Check staleness even for under-retrieved skills
                if self._is_stale(skill, now):
                    report.skills_stale += 1
                continue

            # Promote high-performing skills
            if effectiveness >= self.config.promotion_threshold:
                new_confidence = min(
                    self.config.max_confidence,
                    skill.confidence + self.config.promotion_boost,
                )
                if new_confidence != skill.confidence:
                    if self.skill_bank.update(skill.id, confidence=new_confidence):
                        self._observe_skill(skill, "confidence", new_confidence)
                    report.skills_promoted += 1

            # Decay underperforming skills
            elif effectiveness < self.config.deprecation_threshold:
                new_confidence = max(0.0, skill.confidence - self.config.decay_rate)
                if self.skill_bank.update(skill.id, confidence=new_confidence):
                    self._observe_skill(skill, "confidence", new_confidence)
                report.skills_decayed += 1

                # Deprecate skills with very low confidence
                if new_confidence < 0.1:
                    if self.skill_bank.deprecate(skill.id):
                        self._observe_skill(skill, "deprecated", True)
                    report.skills_deprecated += 1
                    # Flag task_types for re-distillation
                    for tt in skill.task_types:
                        if tt not in report.redistillation_candidates:
                            report.redistillation_candidates.append(tt)

            # Check staleness
            if self._is_stale(skill, now):
                report.skills_stale += 1

        logger.info(
            "Evolution cycle: evaluated=%d, promoted=%d, decayed=%d, deprecated=%d, stale=%d",
            report.skills_evaluated,
            report.skills_promoted,
            report.skills_decayed,
            report.skills_deprecated,
            report.skills_stale,
        )
        return report

    def _promote_replacement(self, parent: Skill, evaluation: EvaluatedReplacement) -> bool:
        candidate = evaluation.candidate
        if candidate.id != parent.id or candidate.revision != parent.revision + 1:
            return False
        retained, decision = promote_skill_if_validated(
            parent, candidate, evaluation.parent_eval, evaluation.candidate_eval
        )
        if not decision.promote:
            return False

        # Serialize the revision check and write with other SkillBank writers.
        with self.skill_bank._lock:
            current = self.skill_bank.get_by_id(parent.id)
            if current is None or current.deprecated or current.revision != parent.revision:
                return False
            promoted = replace(
                retained, embedding_idx=current.embedding_idx, created_at=current.created_at,
                updated_at=datetime.now(),
            )
            self.skill_bank.store(promoted)
        self._observe_skill(promoted, "confidence", promoted.confidence)
        self._observe_skill(promoted, "deprecated", promoted.deprecated)
        return True

    def _heuristic_effectiveness(self, skill: Skill) -> float:
        """
        Estimate skill effectiveness from stored metadata when no outcome tracker.

        Uses a combination of:
        - effectiveness_score (if set by external scoring)
        - retrieval_count (popular skills are likely useful)
        - confidence (self-reinforcing — may need correction)

        Returns:
            Estimated effectiveness 0.0-1.0
        """
        if skill.effectiveness_score > 0:
            return skill.effectiveness_score

        # Heuristic: high retrieval + high existing confidence = likely effective
        retrieval_factor = min(1.0, skill.retrieval_count / 20.0)
        return 0.5 * skill.confidence + 0.5 * retrieval_factor

    def _is_stale(self, skill: Skill, now: datetime) -> bool:
        """Check if a skill hasn't been retrieved recently."""
        if skill.updated_at is None:
            return False
        try:
            if isinstance(skill.updated_at, str):
                updated = datetime.fromisoformat(skill.updated_at)
            else:
                updated = skill.updated_at
            delta = (now - updated).days
            return delta > self.config.stale_days
        except (ValueError, TypeError):
            return False

    def get_evolution_summary(self) -> Dict[str, Any]:
        """Get current skill population health metrics."""
        skills = self.skill_bank.get_skills(deprecated=False, limit=500)

        if not skills:
            return {
                "total_active": 0,
                "avg_confidence": 0.0,
                "avg_retrievals": 0.0,
                "by_type": {},
            }

        confidences = [s.confidence for s in skills]
        retrievals = [s.retrieval_count for s in skills]

        by_type: Dict[str, Dict[str, Any]] = {}
        for skill in skills:
            self._observe_skill(skill, "confidence", skill.confidence)
            self._observe_skill(skill, "deprecated", skill.deprecated)
            st = skill.skill_type
            if st not in by_type:
                by_type[st] = {"count": 0, "avg_confidence": 0.0, "total_retrievals": 0}
            by_type[st]["count"] += 1
            by_type[st]["avg_confidence"] += skill.confidence
            by_type[st]["total_retrievals"] += skill.retrieval_count

        for st in by_type:
            if by_type[st]["count"] > 0:
                by_type[st]["avg_confidence"] /= by_type[st]["count"]
                by_type[st]["avg_confidence"] = round(by_type[st]["avg_confidence"], 3)

        return {
            "total_active": len(skills),
            "avg_confidence": round(sum(confidences) / len(confidences), 3),
            "avg_retrievals": round(sum(retrievals) / len(retrievals), 1),
            "by_type": by_type,
        }


class OutcomeTracker:
    """
    Tracks task outcomes correlated with skill retrievals.

    When skills are retrieved for a task and the task succeeds/fails,
    the outcome is recorded. Effectiveness is computed as the success
    rate of tasks where the skill was retrieved.

    Usage:
        tracker = OutcomeTracker()
        tracker.record_outcome(skill_id="sk_1", task_id="t1", success=True)
        effectiveness = tracker.get_skill_effectiveness("sk_1")
    """

    def __init__(self):
        self._outcomes: Dict[str, List[bool]] = {}

    def record_outcome(self, skill_id: str, task_id: str, success: bool) -> None:
        """Record a task outcome for a skill that was retrieved."""
        if skill_id not in self._outcomes:
            self._outcomes[skill_id] = []
        self._outcomes[skill_id].append(success)

    def get_skill_effectiveness(self, skill_id: str) -> float:
        """Get success rate for tasks where this skill was retrieved."""
        outcomes = self._outcomes.get(skill_id, [])
        if not outcomes:
            return 0.5  # Neutral when no data
        return sum(outcomes) / len(outcomes)

    def get_all_effectiveness(self) -> Dict[str, float]:
        """Get effectiveness scores for all tracked skills."""
        return {
            sid: self.get_skill_effectiveness(sid)
            for sid in self._outcomes
        }


# ---------------------------------------------------------------------------
# Replace-only-if-validated promotion gate
# ---------------------------------------------------------------------------
@dataclass
class CandidateEval:
    sandbox_clean: bool
    fixes_triggering_failure: bool = False
    success_rate: float = 0.0
    turns: float = 0.0
    tokens: float = 0.0


@dataclass(frozen=True)
class EvaluatedReplacement:
    """Sandbox and replay results for a candidate and its preceding revision."""

    candidate: Skill
    parent_eval: CandidateEval
    candidate_eval: CandidateEval


@dataclass
class PromotionDecision:
    promote: bool
    reason: str  # structured rejection/acceptance code
    retained: str  # "candidate" | "parent"


def validate_promotion(
    parent: CandidateEval, candidate: CandidateEval, tolerance: float = 0.0
) -> PromotionDecision:
    """Require clean execution, non-inferior success, and a fix or efficiency gain."""
    if not candidate.sandbox_clean:
        return PromotionDecision(False, "sandbox_unclean", "parent")
    metrics = (parent.success_rate, parent.turns, parent.tokens,
               candidate.success_rate, candidate.turns, candidate.tokens, tolerance)
    if not all(math.isfinite(metric) for metric in metrics):
        return PromotionDecision(False, "non_finite_metrics", "parent")
    if parent.success_rate != 0.0 and candidate.success_rate < parent.success_rate - tolerance:
        return PromotionDecision(False, "success_inferior", "parent")
    if candidate.fixes_triggering_failure:
        return PromotionDecision(True, "fixes_triggering_failure", "candidate")
    if candidate.turns < parent.turns or candidate.tokens < parent.tokens:
        return PromotionDecision(True, "efficiency_gain_non_inferior", "candidate")
    return PromotionDecision(False, "no_improvement", "parent")


def promote_skill_if_validated(
    parent: Skill, candidate: Skill, parent_eval: CandidateEval, cand_eval: CandidateEval
) -> tuple[Skill, PromotionDecision]:
    d = validate_promotion(parent_eval, cand_eval)
    return (candidate if d.promote else parent), d
