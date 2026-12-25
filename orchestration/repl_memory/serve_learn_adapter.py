"""ServeLearnBench two-hook Method adapter + offline learning-dynamics analyzer.

Isolated, offline, no inference. Hooks: ``context(task, phase, window)`` returns text
for the system prompt; ``update(results)`` is called once per serving block
(default 12 episodes). Isolation: learning must not read ``task['z']``, ground truth
or rules; those keys are stripped before anything reaches the store, and the store
is frozen within a block (updates only land at block boundaries).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence

if TYPE_CHECKING:
    from .skill_retriever import SkillRetrievalResult

BLOCK_SIZE = 12
FORBIDDEN_KEYS = (
    "z",
    "ground_truth",
    "rules",
    "rule",
    "oracle",
    "policy",
    "required_action",
    "stale_rule_action",
    "slice_kind",
)


def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k not in FORBIDDEN_KEYS}


class _EpisodeSkillStore:
    """Text-only SkillBank shared by the adapter and offline replay."""

    def __init__(self, max_lessons: int):
        from .skill_bank import SkillBank
        from .skill_retriever import SkillRetrievalConfig, SkillRetriever

        self.max_lessons = max_lessons
        # The text-only store never initializes FAISS.
        with TemporaryDirectory(prefix="servelearn-skills-") as directory:
            self.bank = SkillBank(db_path=Path(":memory:"), faiss_path=Path(directory))
        self.retriever = SkillRetriever(
            self.bank, SkillRetrievalConfig(task_specific_k=max_lessons, min_confidence=0.0)
        )

    @staticmethod
    def instruction(task: Dict[str, Any]) -> str:
        # Ignore the synthetic episode reference when matching learned rules.
        return re.sub(r"^Case \d+-(?:serve|test)-\d+\. ", "", str(task.get("instruction") or ""))

    def retrieve(self, task: Dict[str, Any], *, enabled: bool) -> list[SkillRetrievalResult]:
        from .delta_skill_contrastive import bm25_score_skills
        from .skill_retriever import SkillRetrievalResult

        task = _strip(task)
        instruction = self.instruction(task)
        task_type = task.get("task_type")
        if self.max_lessons <= 0:
            return []
        if enabled:
            return self.retriever.retrieve_for_task(
                None,
                task_type,
                query_text=instruction,
                failure_symptom=task.get("failure_symptom"),
                contrastive_enabled=True,
            )
        pool = self.bank.get_skills(
            task_type=task_type, deprecated=False, limit=-1, exclude_quarantined=True
        )
        return [
            SkillRetrievalResult(skill, score, "task_specific")
            for skill, score in bm25_score_skills(instruction, pool)[: self.max_lessons]
        ]

    def observe(
        self, result: Dict[str, Any], *, enable_decay: bool, enable_delta_distillation: bool
    ) -> None:
        from .delta_skill_contrastive import (
            apply_skill_outcome_feedback,
            extract_delta_from_trajectory_pair,
        )
        from .skill_bank import Skill

        result = _strip(result)
        success = float(result.get("reward", 0.0)) > 0
        cited = list(dict.fromkeys(result.get("cited_skill_ids") or ()))
        if cited and enable_decay:
            apply_skill_outcome_feedback(self.bank, cited, success=success, enabled=True)

        instruction = self.instruction(result)
        task_type = result.get("task_type") or "*"
        if success and instruction:
            action = str(
                result.get("action")
                or result.get("corrected_rule")
                or f"succeeded on: {instruction}"
            )
            digest = hashlib.sha256(repr((task_type, instruction, action)).encode()).hexdigest()
            skill_id = f"serve_positive_{digest}"
            if self.bank.get_by_id(skill_id) is None:
                self.bank.store(
                    Skill(
                        skill_id,
                        "Successful approach",
                        "routing",
                        action,
                        instruction,
                        task_types=[task_type],
                    )
                )
            elif enable_decay and skill_id not in cited:
                apply_skill_outcome_feedback(self.bank, [skill_id], success=True, enabled=True)
        elif not success and enable_delta_distillation:
            rule = result.get("corrected_rule") or result.get("recovered_action")
            if rule and result.get("failure_symptom"):
                # Feedback has already been applied.
                failed = {k: v for k, v in result.items() if k != "cited_skill_ids"}
                delta = extract_delta_from_trajectory_pair(
                    self.bank,
                    failed,
                    {
                        "corrected_rule": rule,
                        "action": result.get("recovered_action") or rule,
                        "transition_edge": result.get("transition_edge"),
                    },
                    enabled=True,
                )
                if delta and instruction:
                    self.bank.update(delta.id, when_to_apply=instruction)

    def stats(self) -> dict[str, int]:
        skills = self.bank.get_skills(deprecated=False, limit=-1)
        return {
            "active_skills": sum(not skill.quarantined for skill in skills),
            "quarantined_skills": sum(skill.quarantined for skill in skills),
            "delta_skills": sum(skill.delta_metadata is not None for skill in skills),
        }


class SkillBankMethod:
    """Two-hook Method over a pluggable lesson store (default: in-memory list)."""

    def __init__(
        self,
        block_size: int = BLOCK_SIZE,
        max_lessons: int = 8,
        failure_contrastive: Optional[bool] = None,
    ):
        from .delta_skill_contrastive import failure_contrastive_enabled

        self._skill_store = (
            _EpisodeSkillStore(max_lessons)
            if failure_contrastive_enabled(failure_contrastive)
            else None
        )
        self._citations: dict[tuple[str, Any], list[str]] = {}
        self.block_size = block_size
        self.max_lessons = max_lessons
        self._lessons: List[str] = []
        self._buffer: List[Dict[str, Any]] = []

    def context(self, task: Dict[str, Any], phase: str = "serve", window: int = 0) -> str:
        task = _strip(task)  # never consult hidden fields
        if self._skill_store is not None:
            hits = self._skill_store.retrieve(task, enabled=True)
            if phase == "serve":
                self._citations[self._citation_key(task)] = [hit.skill.id for hit in hits]
            if hits:
                return "Learned lessons:\n" + "\n".join(
                    f"- {hit.skill.principle} ({hit.skill.when_to_apply})"
                    + (
                        f" Failure symptom: {hit.skill.delta_metadata['failure_symptom']}"
                        if hit.skill.delta_metadata
                        else ""
                    )
                    for hit in hits
                )
            return ""
        if not self._lessons:
            return ""
        return "Learned lessons:\n" + "\n".join(
            f"- {t}" for t in self._lessons[-self.max_lessons :]
        )

    def update(self, results: Sequence[Dict[str, Any]]) -> int:
        """Consume one serving block of EpisodeResult-like dicts; returns lessons added."""
        if len(results) > self.block_size:
            raise ValueError(f"block larger than {self.block_size}")
        if self._skill_store is not None:
            for result in results:
                result = _strip(result)
                if "cited_skill_ids" not in result:
                    result["cited_skill_ids"] = self._citations.get(self._citation_key(result), [])
                self._skill_store.observe(result, enable_decay=True, enable_delta_distillation=True)
            self._citations.clear()
            return len(results)
        added = 0
        for r in results:
            r = _strip(r)
            instr = str(r.get("instruction", ""))[:200]
            reward = float(r.get("reward", 0.0))
            if reward > 0 and instr:
                self._lessons.append(f"succeeded on: {instr}")
            elif instr:
                self._lessons.append(f"failed on: {instr}")
            added += 1
        return added

    @staticmethod
    def _citation_key(episode: Dict[str, Any]) -> tuple[str, Any]:
        if episode.get("episode_id") is not None:
            return "episode_id", episode["episode_id"]
        return "instruction", episode.get("instruction", "")

    def contrastive_stats(self) -> dict[str, int]:
        if self._skill_store is not None:
            return self._skill_store.stats()
        return {"active_skills": 0, "quarantined_skills": 0, "delta_skills": 0}


def aulc(correct: Sequence[float], n: int = 10) -> Optional[float]:
    """AULC_n: mean correctness over the first n encounters with a policy."""
    h = list(correct[:n])
    return sum(h) / len(h) if h else None


def auc_exploration(answers: Sequence[Any], k: int = 8) -> float:
    """AUC_E: mean over tickets 1..k of (distinct answers so far - 1)."""
    seen, vals = set(), []
    for a in list(answers)[:k]:
        seen.add(a)
        vals.append(len(seen) - 1)
    return sum(vals) / len(vals) if vals else 0.0


def auc_ka(correct: Sequence[float], horizon: int = 5) -> Optional[float]:
    """AUC_KA: mean correctness over the `horizon` tickets after the first success."""
    for i, c in enumerate(correct):
        if c > 0:
            after = list(correct[i + 1 : i + 1 + horizon])
            return sum(after) / len(after) if after else None
    return None


def learn_vs_drop(learn_correct: Sequence[float], drop_correct: Sequence[float]) -> Dict[str, Any]:
    """Binned learn vs drop rates (bins 1st / 2-3 / 4-6 / 7-10) and ratio.

    ``learn_correct``: correctness on tickets after a rule appears (should be 1).
    ``drop_correct``: correctness on tickets after it is withdrawn (1 = dropped properly).
    ratio < 1 means the harness drops slower than it learns (append-only signature).
    """
    bins = {"1st": (0, 1), "2-3": (1, 3), "4-6": (3, 6), "7-10": (6, 10)}
    out: Dict[str, Any] = {"learn": {}, "drop": {}, "ratio": {}}
    for name, (lo, hi) in bins.items():
        lv, dv = list(learn_correct[lo:hi]), list(drop_correct[lo:hi])
        l_rate = sum(lv) / len(lv) if lv else None
        d_rate = sum(dv) / len(dv) if dv else None
        out["learn"][name], out["drop"][name] = l_rate, d_rate
        out["ratio"][name] = d_rate / l_rate if l_rate and d_rate is not None else None
    return out


def analyze_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Offline analyzer over rows ``{policy, encounter, correct, answer}``."""
    by_policy: Dict[Any, List[Dict[str, Any]]] = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)
    per: Dict[Any, Dict[str, Any]] = {}
    for pol, rs in by_policy.items():
        rs.sort(key=lambda r: r["encounter"])
        c = [float(r["correct"]) for r in rs]
        per[pol] = {
            "AULC_10": aulc(c, 10),
            "AUC_E": auc_exploration([r.get("answer") for r in rs], 8),
            "AUC_KA": auc_ka(c, 5),
        }

    def _mean(key: str) -> Optional[float]:
        v = [p[key] for p in per.values() if p[key] is not None]
        return sum(v) / len(v) if v else None

    return {"per_policy": per, **{k: _mean(k) for k in ("AULC_10", "AUC_E", "AUC_KA")}}


def auc_e_from_curve(curve: Sequence[float]) -> float:
    """figures.json ``explore`` curve (mean distinct answers at K=1..8) -> AUC_E.

    Verified against figures.json fit points: AUC_E = mean(curve - 1).
    """
    return sum(v - 1.0 for v in curve) / len(curve) if curve else 0.0


def auc_ka_from_curve(x: Sequence[int], curve: Sequence[float]) -> Optional[float]:
    """figures.json ``ka`` curve (x=-3..5, first success at x=0) -> AUC_KA.

    Verified: AUC_KA = mean of curve over x=1..5 (percent scale).
    """
    v = [y for xi, y in zip(x, curve) if 1 <= xi <= 5]
    return sum(v) / len(v) if v else None
