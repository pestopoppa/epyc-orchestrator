"""
SkillRetriever: Runtime skill retrieval and prompt injection.

Implements SkillRL §3.2 (Adaptive Retrieval Strategy) with two-level retrieval:
1. General skills — always included, sorted by confidence
2. Task-specific skills — FAISS similarity search, filtered by confidence

Retrieval defaults from SkillRL: min_similarity=0.4, top-K=6.
Our additions: confidence filtering, token budget enforcement, retrieval tracking.

Based on: SkillRL (Xia et al., arXiv:2602.08234, Feb 2026)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .delta_skill_contrastive import bm25_score_skills, failure_contrastive_enabled
from .skill_bank import Skill, SkillBank

logger = logging.getLogger(__name__)


@dataclass
class SkillRetrievalConfig:
    """Configuration for skill retrieval.

    Defaults follow SkillRL §3.2 unless noted.

    Attributes:
        general_skills_max: Always-included general skills [SkillRL default: 6]
        task_specific_k: Top-K task-specific skills per query [SkillRL default: 6]
        min_similarity: Cosine floor for task-specific retrieval [SkillRL default: 0.4]
        min_confidence: Skip low-confidence skills [our addition]
        max_prompt_tokens: Token budget for injected skills [our addition]
    """

    general_skills_max: int = 6
    task_specific_k: int = 6
    min_similarity: float = 0.4
    min_confidence: float = 0.3
    max_prompt_tokens: int = 1500


@dataclass
class SkillRetrievalResult:
    """A single retrieved skill with metadata."""

    skill: Skill
    similarity: float  # 0.0 for general (not similarity-based)
    source: str  # "general" | "task_specific" | "delta_contrastive"


class SkillRetriever:
    """
    Retrieves and formats skills for prompt injection.

    Does NOT replace TwoPhaseRetriever. They serve different purposes:
    - TwoPhaseRetriever: raw memories + Q-values → HybridRouter routing decisions
    - SkillRetriever: compressed skill principles → prompt augmentation

    Usage:
        retriever = SkillRetriever(skill_bank)
        results = retriever.retrieve_for_task(embedding, "code_generation")
        prompt_section = retriever.format_for_prompt(results)
    """

    # Approximate tokens per character for budget enforcement
    _CHARS_PER_TOKEN = 4.0

    def __init__(
        self,
        skill_bank: SkillBank,
        config: Optional[SkillRetrievalConfig] = None,
    ):
        self.skill_bank = skill_bank
        self.config = config or SkillRetrievalConfig()

    def retrieve_for_task(
        self,
        task_embedding: np.ndarray,
        task_type: Optional[str] = None,
        *,
        query_text: Optional[str] = None,
        failure_symptom: Optional[str] = None,
        contrastive_enabled: Optional[bool] = None,
    ) -> List[SkillRetrievalResult]:
        """
        Two-level retrieval per SkillRL §3.2.

        Level 1: Load general skills (always included, sorted by confidence)
        Level 2: FAISS search for task-specific skills (filtered by similarity)

        Args:
            task_embedding: 1024-dim embedding of the task context
            task_type: Optional task type for filtering

        Returns:
            Combined list of SkillRetrievalResult (general first, then specific)
        """
        contrastive = failure_contrastive_enabled(contrastive_enabled)
        results: List[SkillRetrievalResult] = []

        # Level 1: General skills (always included)
        general_skills = self.skill_bank.get_skills(
            skill_type="general",
            deprecated=False,
            min_confidence=self.config.min_confidence,
            limit=self.config.general_skills_max,
            **({"exclude_quarantined": True} if contrastive else {}),
        )
        for skill in general_skills:
            results.append(SkillRetrievalResult(
                skill=skill,
                similarity=1.0,  # General skills are always relevant
                source="general",
            ))

        # Level 2: Task-specific skills via FAISS
        if task_embedding is not None:
            specific_results = self.skill_bank.search_by_embedding(
                query_embedding=task_embedding,
                k=self.config.task_specific_k * 2,  # Over-fetch for filtering
                min_similarity=self.config.min_similarity,
                exclude_deprecated=True,
            )

            # Filter by confidence and task_type match
            seen_ids = {r.skill.id for r in results}
            specific_count = 0
            if contrastive:
                specific_results = sorted(
                    (
                        (sk, sim)
                        for sk, sim in specific_results
                        if not sk.quarantined
                    ),
                    key=lambda p: -(p[1] * p[0].retrieval_weight),
                )
            for skill, similarity in specific_results:
                if skill.id in seen_ids:
                    continue
                if skill.confidence < self.config.min_confidence:
                    continue
                if skill.skill_type == "general":
                    continue  # Already included above
                # Check task_type match
                if task_type and "*" not in skill.task_types and task_type not in skill.task_types:
                    continue

                results.append(SkillRetrievalResult(
                    skill=skill,
                    similarity=similarity,
                    source="task_specific",
                ))
                seen_ids.add(skill.id)
                specific_count += 1
                if specific_count >= self.config.task_specific_k:
                    break

        if contrastive and (query_text or failure_symptom):
            self._add_bm25_hits(results, task_type, query_text, failure_symptom)

        # Track retrievals
        skill_ids = [r.skill.id for r in results]
        if skill_ids:
            self.skill_bank.increment_retrieval(skill_ids)
            # ICSL: every retrieved candidate is "offered". "picked"/"reward" are
            # left to explicit callers (all-in prompting would make picked==offered).
            if hasattr(self.skill_bank, "record_offered"):
                self.skill_bank.record_offered(skill_ids)

        logger.debug(
            "Retrieved %d skills (%d general, %d specific) for task_type=%s",
            len(results),
            sum(1 for r in results if r.source == "general"),
            sum(1 for r in results if r.source == "task_specific"),
            task_type,
        )
        return results

    def _add_bm25_hits(
        self,
        results: List[SkillRetrievalResult],
        task_type: Optional[str],
        query_text: Optional[str],
        failure_symptom: Optional[str],
    ) -> None:
        query = " ".join(q for q in (query_text, failure_symptom) if q)
        pool = self.skill_bank.get_skills(
            deprecated=False,
            min_confidence=self.config.min_confidence,
            limit=1000,
            exclude_quarantined=True,
        )
        seen = {r.skill.id for r in results}
        specific = sum(1 for r in results if r.source != "general")
        cap = self.config.task_specific_k
        for skill, score in bm25_score_skills(query, pool):
            if specific >= cap:
                break
            if skill.id in seen or skill.skill_type == "general":
                continue
            if task_type and "*" not in skill.task_types and task_type not in skill.task_types:
                continue
            results.append(SkillRetrievalResult(
                skill=skill,
                similarity=score,
                source="delta_contrastive" if skill.delta_metadata else "task_specific",
            ))
            seen.add(skill.id)
            specific += 1

    def format_for_prompt(self, results: List[SkillRetrievalResult]) -> str:
        """
        Format retrieved skills as a markdown prompt section.

        Respects max_prompt_tokens budget by truncating skills.

        Args:
            results: Retrieved skills from retrieve_for_task()

        Returns:
            Markdown string for prompt injection, or "" if no results
        """
        if not results:
            return ""

        max_chars = int(self.config.max_prompt_tokens * self._CHARS_PER_TOKEN)
        if self._cache_friendly():
            return self._format_cache_friendly(results, max_chars)
        sections: dict[str, list[str]] = {
            "general": [],
            "routing": [],
            "escalation": [],
            "failure_lesson": [],
        }

        for r in results:
            entry = self._format_skill_entry(r)
            # Categorize by skill_type for prompt sections
            if r.source == "general":
                sections["general"].append(entry)
            elif r.skill.skill_type == "failure_lesson":
                sections["failure_lesson"].append(entry)
            elif r.skill.skill_type == "escalation":
                sections["escalation"].append(entry)
            else:
                sections["routing"].append(entry)

        # Build output with budget enforcement
        lines = ["## Learned Routing Skills\n"]
        total_chars = len(lines[0])

        section_headers = {
            "general": "### General Principles",
            "routing": "### Task-Specific Skills",
            "escalation": "### Escalation Avoidance",
            "failure_lesson": "### Failure Lessons",
        }

        for section_key, header in section_headers.items():
            entries = sections[section_key]
            if not entries:
                continue

            header_line = f"\n{header}\n"
            if total_chars + len(header_line) > max_chars:
                break

            lines.append(header_line)
            total_chars += len(header_line)

            for entry in entries:
                if total_chars + len(entry) > max_chars:
                    break
                lines.append(entry)
                total_chars += len(entry)

        output = "\n".join(lines).strip()
        return output if len(output) > len("## Learned Routing Skills") else ""

    @staticmethod
    def _cache_friendly() -> bool:
        from src.prompt_builders.reusable_blocks import cache_friendly_enabled

        return cache_friendly_enabled()

    def _format_cache_friendly(
        self, results: List[SkillRetrievalResult], max_chars: int
    ) -> str:
        """Flag-on layout: canonical items packed into content-addressed blocks.

        The budget is applied in retrieval (rank) order BEFORE canonicalising, so
        the kept item set is the same one the legacy path would keep; ordering of
        the kept set then ignores score.  General skills are packed separately so
        their blocks stay byte-identical across requests.
        """
        from src.prompt_builders.reusable_blocks import (
            pack_blocks,
            render_blocks,
            retain_for_log,
        )

        header = "## Learned Routing Skills"
        used = len(header)
        general: list[str] = []
        specific: list[str] = []
        for r in results:
            s = r.skill
            entry = (
                f"- [{s.skill_type}] {s.title}: {s.principle} "
                f"Apply when: {s.when_to_apply}"
            )
            if used + len(entry) > max_chars:
                break
            used += len(entry)
            (general if r.source == "general" else specific).append(entry)
        blocks = pack_blocks(general) + pack_blocks(specific)
        self.last_blocks = blocks  # for B7 hash logging; never in the prompt
        retain_for_log("skill", blocks)  # RTE-LOG-1: located by bytes at layout time
        return render_blocks(blocks, header=header)

    def _format_skill_entry(self, result: SkillRetrievalResult) -> str:
        """Format a single skill as a markdown bullet."""
        s = result.skill
        if s.delta_metadata and s.skill_type == "failure_lesson":
            return (
                f"- **{s.title}**: {s.principle}\n"
                f"  *Symptom*: {s.delta_metadata.get('failure_symptom', '')}\n"
                f"  *Apply when*: {s.when_to_apply}\n"
            )
        return (
            f"- **{s.title}**: {s.principle}\n"
            f"  *Apply when*: {s.when_to_apply}\n"
        )
