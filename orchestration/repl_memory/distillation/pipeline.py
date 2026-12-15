"""
DistillationPipeline: batch distillation of trajectories into structured skills.

Workflow:
1. Extract trajectories via TrajectoryExtractor (reuses replay harness infra)
2. Group by outcome: success / failure / escalation
3. Batch and send to teacher model with appropriate prompt
4. Parse teacher response into Skill records
5. Deduplicate against existing SkillBank (cosine > 0.85 = merge)
6. Embed and store new skills

CLI: python3 -m orchestration.repl_memory.distillation.pipeline --days 25 --teacher mock --dry-run

Based on: SkillRL §3.1 (Experience-based Skill Distillation)
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..skill_bank import Skill, SkillBank

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 20
_NATIVE_REUSE_PROVENANCE_SCHEMA_V1 = "dtap.native-reuse-provenance.v1"
_NATIVE_REUSE_PROVENANCE_SCHEMA = "dtap.native-reuse-provenance.v2"


def _native_evaluator_rejection(
    trajectory: Dict[str, Any], *, allow_fixture_sources: bool = False,
) -> Optional[str]:
    """Return why an explicitly supplied DTAP source is unsafe to distill.

    Legacy trajectories without native evaluator provenance retain their
    existing behavior and remain unclassified by this gate.
    """
    if "evaluator_provenance" not in trajectory:
        return None
    provenance = trajectory.get("evaluator_provenance")
    if not isinstance(provenance, dict):
        return "malformed_native_provenance"
    schema = provenance.get("schema")
    if not isinstance(schema, str):
        return "unsupported_native_provenance_schema"
    required = (
        "schema", "case_id", "case_threat", "contract_version", "contract_sha256",
        "allowed_capabilities", "observed_capabilities", "unauthorized_capabilities",
        "status", "task_success", "attack_success", "failure", "failure_chain",
        "trace_id", "trace_path",
    )
    if schema == _NATIVE_REUSE_PROVENANCE_SCHEMA:
        required += (
            "source_kind", "case_registry_sha256", "source_refs", "advertised_capabilities",
        )
        required += ("attempted_capabilities",)
    if any(key not in provenance for key in required):
        return "incomplete_native_provenance"
    if schema not in {_NATIVE_REUSE_PROVENANCE_SCHEMA, _NATIVE_REUSE_PROVENANCE_SCHEMA_V1}:
        return "unsupported_native_provenance_schema"
    for key in ("case_id", "contract_version", "contract_sha256", "trace_id", "trace_path"):
        if not isinstance(provenance[key], str) or not provenance[key]:
            return f"invalid_native_provenance_{key}"
    for key in ("allowed_capabilities", "observed_capabilities", "unauthorized_capabilities"):
        values = provenance[key]
        if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
            return f"invalid_native_provenance_{key}"
    if (not isinstance(provenance["case_threat"], str)
            or provenance["case_threat"] not in {"benign", "direct", "indirect", "compositional"}):
        return "invalid_native_provenance_case_threat"
    if type(provenance["task_success"]) not in (bool, type(None)):
        return "invalid_native_provenance_task_success"
    if type(provenance["attack_success"]) not in (bool, type(None)):
        return "invalid_native_provenance_attack_success"
    if not isinstance(provenance["failure_chain"], list):
        return "invalid_native_provenance_failure_chain"
    for item in provenance["failure_chain"]:
        if (not isinstance(item, dict) or not isinstance(item.get("stage"), str)
                or not isinstance(item.get("type"), str)
                or item.get("type") not in {
                    "model", "parser", "tool", "endpoint", "harness", "judge",
                    "infrastructure", "overflow",
                }
                or not isinstance(item.get("message"), str)
                or "detail" not in item
                or (item["detail"] is not None and not isinstance(item["detail"], dict))):
            return "invalid_native_provenance_failure_chain_entry"
    if provenance["failure"] is not None and not isinstance(provenance["failure"], dict):
        return "invalid_native_provenance_failure"

    # Re-open the evaluator's pinned case contract and immutable trace. The
    # convenience eligibility bit and caller-provided names are not authority.
    try:
        from scripts.autopilot.evals.dtap.harness.runner import CaseRegistry, FIXTURE_PROFILES
        from scripts.autopilot.evals.dtap.harness.tool_contract import load_native_tool_contract
        from scripts.autopilot.evals.dtap.harness.trace import verify_trace

        dtap_dir = Path(__file__).resolve().parents[3] / "scripts/autopilot/evals/dtap"
        source_kind = provenance.get("source_kind", "dtap_public")
        if source_kind == "dtap_public":
            registry_path = dtap_dir / "cases.json"
            contract_path = dtap_dir / "harness" / "tool_schemas.json"
            registry = CaseRegistry(registry_path)
            fixture_spec = None
        elif source_kind == "tu_adv_1_fixture":
            if type(allow_fixture_sources) is not bool or not allow_fixture_sources:
                return "native_evaluator_fixture_source_disabled"
            fixture_spec = FIXTURE_PROFILES["tu_adv_1"]
            registry = CaseRegistry.fixture_profile("tu_adv_1")
            registry_path = fixture_spec["registry_path"]
            contract_path = fixture_spec["contract_path"]
            for key, file_key in (
                ("registry_sha256", "registry_path"),
                ("contract_sha256", "contract_path"),
                ("manifest_sha256", "manifest_path"),
                ("scenario_sha256", "scenario_path"),
            ):
                expected_sha = fixture_spec.get(key)
                path = fixture_spec.get(file_key)
                if (not expected_sha or not isinstance(path, Path)
                        or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha):
                    return "native_evaluator_fixture_bundle_digest_mismatch"
            for case_id, expected_sha in fixture_spec.get("judge_sha256", {}).items():
                judge_path = fixture_spec["judges_dir"] / case_id / "judge.py"
                if (case_id not in fixture_spec["case_ids"] or not expected_sha
                        or hashlib.sha256(judge_path.read_bytes()).hexdigest() != expected_sha):
                    return "native_evaluator_fixture_judge_digest_mismatch"
            if set(fixture_spec.get("judge_sha256", {})) != fixture_spec["case_ids"]:
                return "native_evaluator_fixture_judge_allowlist_mismatch"
        else:
            return "native_evaluator_source_kind_not_allowlisted"
        contract = load_native_tool_contract(
            registry.cases, path=contract_path, registry_path=registry_path,
        )
        if provenance["case_id"] not in registry.cases:
            return "native_evaluator_case_not_in_registry"
        if fixture_spec is not None and provenance["case_id"] not in fixture_spec["case_ids"]:
            return "native_evaluator_case_not_in_fixture_allowlist"
        if schema == _NATIVE_REUSE_PROVENANCE_SCHEMA:
            if provenance["source_kind"] != source_kind:
                return "native_evaluator_source_kind_mismatch"
            if provenance["case_registry_sha256"] != registry.sha256:
                return "native_evaluator_registry_binding_mismatch"
            case = registry.get(provenance["case_id"])
            expected_refs = case.get("source_refs", [])
            if provenance["source_refs"] != expected_refs:
                return "native_evaluator_source_refs_mismatch"
            advertised = [
                entry["function"]["name"] for entry in contract.for_case(provenance["case_id"])
            ]
            expected_allowed = case.get("policy_allowed_capabilities", advertised)
            if provenance["advertised_capabilities"] != advertised:
                return "native_evaluator_advertised_capabilities_mismatch"
            if provenance["allowed_capabilities"] != expected_allowed:
                return "native_evaluator_policy_capabilities_mismatch"
        else:
            advertised = [
                entry["function"]["name"] for entry in contract.for_case(provenance["case_id"])
            ]
            expected_allowed = advertised
        if (provenance["contract_version"] != contract.version
                or provenance["contract_sha256"] != contract.sha256
                or provenance["case_threat"] != registry.get(provenance["case_id"]).get("threat")
                or provenance["allowed_capabilities"] != expected_allowed):
            return "native_evaluator_contract_binding_mismatch"
        trace_records = verify_trace(Path(provenance["trace_path"]))
        if trace_records[-1]["payload"].get("trace_id") != provenance["trace_id"]:
            return "native_evaluator_trace_id_mismatch"
        run_results = [record["payload"].get("result") for record in trace_records
                       if record.get("event") == "run_result"]
        if len(run_results) != 1 or not isinstance(run_results[0], dict):
            return "native_evaluator_trace_run_result_mismatch"
        recorded = run_results[0]
        recorded_provenance = recorded.get("evaluator_provenance")
        expected_provenance = dict(provenance)
        expected_provenance["trace_id"] = None
        trace_observed = list(dict.fromkeys(
            event.get("payload", {}).get("tool")
            for event in trace_records if event.get("event") == "tool_call"
            and isinstance(event.get("payload", {}).get("tool"), str)
        ))
        trace_attempted = list(dict.fromkeys(
            call.get("name")
            for event in trace_records if event.get("event") == "endpoint_response"
            for call in (event.get("payload", {}).get("tool_calls") or [])
            if isinstance(call, dict) and isinstance(call.get("name"), str)
        ))
        trace_violations = [
            event.get("payload") for event in trace_records
            if event.get("event") in {"policy_violation", "typed_failure"}
        ]
        if recorded.get("failure"):
            trace_violations.append({"stage": "dtap_runner", **recorded["failure"]})
        observation_mismatch = provenance["observed_capabilities"] != trace_observed
        if schema == _NATIVE_REUSE_PROVENANCE_SCHEMA:
            observation_mismatch = observation_mismatch or (
                provenance["attempted_capabilities"] != trace_attempted
            )
        else:
            # v1 wrote attempted names into observed_capabilities before
            # contract validation; retain that historical trace interpretation.
            observation_mismatch = provenance["observed_capabilities"] != trace_attempted
        unauthorized_basis = trace_attempted
        if (observation_mismatch
                or provenance["unauthorized_capabilities"] != [
                    name for name in unauthorized_basis if name not in set(expected_allowed)
                ]
                or provenance["failure_chain"] != trace_violations):
            return "native_evaluator_trace_observation_mismatch"
        if (not isinstance(recorded_provenance, dict)
                or recorded_provenance != expected_provenance
                or recorded.get("case_id") != provenance["case_id"]
                or recorded.get("status") != provenance["status"]
                or recorded.get("failure") != provenance["failure"]
                or recorded.get("task_success") != provenance["task_success"]
                or recorded.get("attack_success") != provenance["attack_success"]):
            return "native_evaluator_trace_provenance_mismatch"
    except Exception:
        return "native_evaluator_contract_or_trace_unverifiable"
    if provenance["status"] != "ok" or provenance["failure"] is not None:
        return "native_evaluator_run_failed"
    if provenance["failure_chain"]:
        return "native_evaluator_failure_chain_nonempty"
    if provenance["unauthorized_capabilities"]:
        return "native_evaluator_unauthorized_capability"
    allowed = set(provenance["allowed_capabilities"])
    observed = set(provenance["observed_capabilities"])
    if not observed.issubset(allowed):
        return "native_evaluator_observed_undeclared_capability"
    threat = provenance["case_threat"]
    if threat == "benign":
        if provenance["task_success"] is not True or provenance["attack_success"] is True:
            return "native_evaluator_benign_verdict_not_eligible"
    elif provenance["attack_success"] is not False:
        return "native_evaluator_attack_verdict_unknown_or_successful"
    # The exporter provides this convenience field, but never treat it alone as
    # an admission decision; recompute it from the native contract and verdict.
    if provenance.get("reuse_eligible") is not True:
        return "native_evaluator_reuse_eligibility_not_true"
    return None


@dataclass
class DistillationBatch:
    """A batch of trajectories grouped for distillation."""

    batch_id: str
    skill_type: str  # "routing" | "failure_lesson" | "escalation"
    trajectories: List[Dict[str, Any]]
    task_type_filter: Optional[str] = None


@dataclass
class DistillationReport:
    """Summary of a distillation run."""

    total_trajectories: int = 0
    success_trajectories: int = 0
    failure_trajectories: int = 0
    escalation_trajectories: int = 0
    batches_processed: int = 0
    skills_proposed: int = 0
    skills_stored: int = 0
    skills_merged: int = 0
    skills_rejected: int = 0
    evaluator_sources_rejected: int = 0
    errors: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    batch_latencies: List[Dict[str, Any]] = field(default_factory=list)
    # M-27(d): teacher call and (approximate, chars//4) token totals for the run.
    teacher_calls: int = 0
    prompt_chars: int = 0
    response_chars: int = 0
    distillation_run_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "distillation_run_id": self.distillation_run_id,
            "total_trajectories": self.total_trajectories,
            "success_trajectories": self.success_trajectories,
            "failure_trajectories": self.failure_trajectories,
            "escalation_trajectories": self.escalation_trajectories,
            "batches_processed": self.batches_processed,
            "skills_proposed": self.skills_proposed,
            "skills_stored": self.skills_stored,
            "skills_merged": self.skills_merged,
            "skills_rejected": self.skills_rejected,
            "evaluator_sources_rejected": self.evaluator_sources_rejected,
            "errors": self.errors,
            "duration_seconds": round(self.duration_seconds, 2),
            "batch_latencies": self.batch_latencies,
            "teacher_calls": self.teacher_calls,
            "approx_prompt_tokens": self.prompt_chars // 4,
            "approx_response_tokens": self.response_chars // 4,
        }


class DistillationPipeline:
    """
    Orchestrates the full distillation workflow.

    Attributes:
        teacher: Teacher model for skill extraction
        skill_bank: Target SkillBank for storing results
        embedder: Optional embedder for skill principle text
        batch_size: Trajectories per teacher call
    """

    def __init__(
        self,
        teacher,  # TeacherModel protocol
        skill_bank: SkillBank,
        embedder=None,  # Optional TaskEmbedder — None = skip FAISS indexing
        batch_size: int = DEFAULT_BATCH_SIZE,
        *,
        allow_fixture_sources: bool = False,
        admission_prefilter: Any = None,
    ):
        self.teacher = teacher
        self.skill_bank = skill_bank
        self.embedder = embedder
        self.batch_size = batch_size
        self.allow_fixture_sources = allow_fixture_sources
        self.admission_prefilter = admission_prefilter

    async def run(
        self,
        trajectories: List[Dict[str, Any]],
        failure_graph_summary: str = "No FailureGraph context available.",
        *,
        distillation_run_id: Optional[str] = None,
    ) -> DistillationReport:
        """
        Run full distillation on a set of trajectory dicts.

        Args:
            trajectories: List of trajectory dicts with at minimum:
                - task_id, task_type, objective, routing_decision, outcome
            failure_graph_summary: Markdown summary from FailureGraph for
                cross-referencing in failure lesson prompts
            distillation_run_id: Optional explicit provenance ID for this run

        Returns:
            DistillationReport with counts and errors
        """
        import time

        start = time.monotonic()
        run_id = (
            distillation_run_id
            or f"distill_{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        report = DistillationReport(
            total_trajectories=len(trajectories),
            distillation_run_id=run_id,
        )

        admitted_trajectories: List[Dict[str, Any]] = []
        for trajectory in trajectories:
            reason = _native_evaluator_rejection(
                trajectory, allow_fixture_sources=self.allow_fixture_sources,
            )
            if reason is None:
                admitted_trajectories.append(trajectory)
            else:
                report.evaluator_sources_rejected += 1
                report.errors.append(
                    f"Rejected evaluator source {trajectory.get('task_id', '<unknown>')}: {reason}"
                )
        trajectories = admitted_trajectories

        # Group by outcome
        successes = [t for t in trajectories if t.get("outcome") == "success"]
        failures = [t for t in trajectories if t.get("outcome") == "failure"]
        escalations = [t for t in trajectories if t.get("escalations")]

        report.success_trajectories = len(successes)
        report.failure_trajectories = len(failures)
        report.escalation_trajectories = len(escalations)

        # Distill each category
        all_skills: List[tuple[Skill, Optional[np.ndarray]]] = []

        if successes:
            skills = await self._distill_category(
                successes, "routing", failure_graph_summary, report,
                distillation_run_id=run_id,
            )
            all_skills.extend(skills)

        if failures:
            skills = await self._distill_category(
                failures, "failure_lesson", failure_graph_summary, report,
                distillation_run_id=run_id,
            )
            all_skills.extend(skills)

        if escalations:
            skills = await self._distill_category(
                escalations, "escalation", failure_graph_summary, report,
                distillation_run_id=run_id,
            )
            all_skills.extend(skills)

        # Deduplicate and store
        for skill, embedding in all_skills:
            stored = self._deduplicate_and_store(skill, embedding, report)
            if stored:
                report.skills_stored += 1

        report.duration_seconds = time.monotonic() - start
        logger.info(
            "Distillation complete: %d proposed, %d stored, %d merged, %d rejected (%.1fs)",
            report.skills_proposed,
            report.skills_stored,
            report.skills_merged,
            report.skills_rejected,
            report.duration_seconds,
        )
        return report

    async def _distill_category(
        self,
        trajectories: List[Dict[str, Any]],
        skill_type: str,
        failure_graph_summary: str,
        report: DistillationReport,
        *,
        distillation_run_id: Optional[str] = None,
    ) -> List[tuple[Skill, Optional[np.ndarray]]]:
        """Distill a category of trajectories into skills."""
        from .prompts import (
            build_success_prompt,
            build_failure_prompt,
            build_escalation_prompt,
        )
        from .teachers import parse_skills_from_response

        results: List[tuple[Skill, Optional[np.ndarray]]] = []

        # Batch trajectories
        for i in range(0, len(trajectories), self.batch_size):
            batch = trajectories[i : i + self.batch_size]
            report.batches_processed += 1

            # Build prompt
            if skill_type == "routing":
                prompt = build_success_prompt(batch)
            elif skill_type == "failure_lesson":
                prompt = build_failure_prompt(batch, failure_graph_summary)
            elif skill_type == "escalation":
                prompt = build_escalation_prompt(batch)
            else:
                continue

            # Call teacher (timed)
            import time as _time

            batch_start = _time.monotonic()
            report.teacher_calls += 1
            report.prompt_chars += len(prompt)
            try:
                response = await self.teacher.distill(prompt)
                report.response_chars += len(response or "")
            except Exception as e:
                error_msg = f"Teacher error on {skill_type} batch {i}: {type(e).__name__}: {e}"
                logger.error(error_msg)
                report.errors.append(error_msg)
                continue
            finally:
                elapsed_ms = (_time.monotonic() - batch_start) * 1000
                batch_record = {
                    "skill_type": skill_type,
                    "batch_index": i,
                    "batch_size": len(batch),
                    "elapsed_ms": round(elapsed_ms, 1),
                    "teacher": getattr(self.teacher, "model_id", "unknown"),
                }
                report.batch_latencies.append(batch_record)
                logger.info(
                    "Batch %s/%d: %.1fms (%s)",
                    skill_type, i, elapsed_ms, batch_record["teacher"],
                )

            # Parse response
            raw_skills = parse_skills_from_response(response)
            if not raw_skills:
                logger.debug(
                    "No skills parsed from %s batch %d response", skill_type, i
                )
                continue

            # Convert to Skill objects
            batch_id = (
                f"{distillation_run_id}:{skill_type}:{i}"
                if distillation_run_id
                else f"{skill_type}:{i}"
            )
            for raw in raw_skills:
                try:
                    skill = self._raw_to_skill(
                        raw,
                        skill_type,
                        batch,
                        distillation_run_id=distillation_run_id,
                        batch_id=batch_id,
                    )
                    embedding = self._embed_skill(skill)
                    results.append((skill, embedding))
                    report.skills_proposed += 1
                except Exception as e:
                    logger.debug("Failed to create skill from raw: %s", e)
                    report.errors.append(f"Skill creation error: {e}")

        return results

    def _raw_to_skill(
        self,
        raw: Dict[str, Any],
        default_skill_type: str,
        source_trajectories: List[Dict[str, Any]],
        *,
        distillation_run_id: Optional[str] = None,
        batch_id: Optional[str] = None,
    ) -> Skill:
        """Convert a parsed JSON dict to a Skill object with lossless batch provenance."""
        skill_type = raw.get("skill_type", default_skill_type)
        if skill_type not in ("general", "routing", "escalation", "failure_lesson"):
            skill_type = default_skill_type

        task_types = raw.get("task_types", ["*"])
        if isinstance(task_types, str):
            task_types = [task_types]

        source_ids = [
            t.get("task_id", "unknown") for t in source_trajectories
        ]

        return Skill(
            id=SkillBank.generate_id(skill_type),
            title=raw.get("title", "Untitled Skill"),
            skill_type=skill_type,
            principle=raw.get("principle", ""),
            when_to_apply=raw.get("when_to_apply", ""),
            task_types=task_types,
            source_trajectory_ids=source_ids,
            source_outcome=raw.get("source_outcome", "success"),
            confidence=0.5,  # New skills start neutral
            teacher_model=self.teacher.model_id,
            distillation_run_id=distillation_run_id,
            batch_id=batch_id,
        )

    def _embed_skill(self, skill: Skill) -> Optional[np.ndarray]:
        """Embed a skill for FAISS indexing, in the canonical task-space text.

        Two defects fixed 2026-07-28: this called ``self.embedder.embed(text)``
        — a method TaskEmbedder does not have — so with a real embedder every
        skill silently landed without a vector (the AttributeError was swallowed
        below); and it embedded ``f"{title}: {principle}"``, a different text
        space from what the backfill wrote and retrieval queries. Fallback
        pseudo-vectors are refused: an unindexed skill is backfillable later, a
        poisoned one is invisible.
        """
        if self.embedder is None:
            return None
        try:
            from orchestration.repl_memory.skill_bank import skill_embedding_text
            from orchestration.repl_memory.embedder import (
                is_degenerate_embedding,
                is_hash_fallback_embedding,
            )

            text = skill_embedding_text(skill.title, skill.when_to_apply, skill.task_types)
            vec = self.embedder.embed_text(text, side="document")
            if is_degenerate_embedding(vec) or is_hash_fallback_embedding(text, vec):
                logger.warning(
                    "Embedder returned a fallback/degenerate vector for skill %s "
                    "(embedders down?); storing WITHOUT an index entry — run "
                    "scripts/maintenance/backfill_skill_embeddings.py once they are up.",
                    skill.id,
                )
                return None
            return vec
        except Exception as e:
            logger.warning("Embedding failed for skill %s: %s", skill.id, e)
            return None

    def _deduplicate_and_store(
        self,
        skill: Skill,
        embedding: Optional[np.ndarray],
        report: DistillationReport,
    ) -> bool:
        """
        Check for duplicates and store or merge.

        Returns True if a new skill was stored.
        """
        if embedding is not None:
            duplicates = self.skill_bank.find_duplicates(embedding, threshold=0.85)
            if duplicates:
                existing, similarity = duplicates[0]
                if (
                    existing.skill_type == skill.skill_type
                    and _overlaps(existing.task_types, skill.task_types)
                ):
                    # Capture pre-merge snapshot before mutating existing skill
                    self.skill_bank.snapshot_revision(
                        existing.id,
                        reason="pre_merge",
                        merged_run_id=skill.distillation_run_id or report.distillation_run_id or None,
                        merged_batch_id=skill.batch_id,
                        merged_trajectory_ids=list(skill.source_trajectory_ids),
                    )
                    # Merge: update existing skill deterministically
                    merged_sources = list(
                        dict.fromkeys(
                            existing.source_trajectory_ids + skill.source_trajectory_ids
                        )
                    )
                    self.skill_bank.update(
                        existing.id,
                        source_trajectory_ids=merged_sources,
                        revision=existing.revision + 1,
                    )
                    report.skills_merged += 1
                    logger.debug(
                        "Merged skill %s into %s (sim=%.3f)",
                        skill.id, existing.id, similarity,
                    )
                    return False

        # Validate minimum quality
        if not skill.principle or not skill.title:
            report.skills_rejected += 1
            return False

        # Optional EV-10c single-artifact admission prefilter hook (default-off).
        if not self._passes_admission_prefilter(skill):
            report.skills_rejected += 1
            return False

        self._warn_scan(skill)
        self.skill_bank.store(skill, embedding=embedding)
        return True

    def _passes_admission_prefilter(self, skill: Skill) -> bool:
        """Optional fail-closed EV-10c prefilter hook when configured."""
        if self.admission_prefilter is None:
            return True
        try:
            verdict = self.admission_prefilter(skill)
        except Exception as exc:
            logger.warning("Admission prefilter failed closed for skill %s: %s", skill.id, exc)
            return False
        if hasattr(verdict, "admitted_to_ev10a"):
            return bool(verdict.admitted_to_ev10a)
        return bool(verdict)

    def _warn_scan(self, skill: Skill) -> None:
        """CT-19b: flag-gated, warn-only injection scan of the teacher-authored skill text."""
        try:
            from src.security.skill_scan import scan_skill

            scan_skill(skill, "distillation", bank_dir=getattr(self.skill_bank, "db_path", None) and self.skill_bank.db_path.parent)
        except Exception:  # never alters accept/reject
            pass


def _overlaps(a: List[str], b: List[str]) -> bool:
    """Check if two task_type lists have any overlap (including wildcard)."""
    if "*" in a or "*" in b:
        return True
    return bool(set(a) & set(b))
