#!/usr/bin/env python3
"""EV-10b: Cross-family surrogate-verifier scoring producer wiring.

Implements the CoEvoSkills leak-free surrogate scoring producer path behind
the default-off ``autopilot_surrogate_verifier`` feature flag
(``AUTOPILOT_SURROGATE_VERIFIER``):

1. Cross-family guard (EV-6): enforces ``check_cross_family(generator, verifier)``
   via ``skill_efficacy.require_cross_family`` *before* invoking the verifier
   session (fail-closed on same-family or unknown model families).
2. Leak-free task view: strips all ground-truth oracle fields (``expected``,
   ``expected_contains``, ``oracle*``, ``ground_truth``, ``test_cases``, etc.)
   before handing a task to the injected verifier session.
3. Ground-truth oracle arbitration: when a ground-truth oracle outcome is
   available (``oracle_pass is not None``), it remains the authoritative arbiter
   for final correctness; when the surrogate passes (``proxy_reward >= 1.0``)
   while the oracle fails, ``surrogate_feedback`` marks ``opaque_only=True``.
4. Opaque correctness bit for the artifact-author path: returns only an opaque
   ``{"qid", "correct", "opaque_only"}`` bit when ``opaque_only`` triggers (or
   when ``opaque_bit_only=True`` is requested), preventing held-out overfitting.
5. Journal payload builder: emits ``eval_details.details["surrogate_feedback"]``
   in the exact schema consumed by ``scripts/autopilot/eval_task_coverage_report.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

try:
    from skill_efficacy import (
        SurrogateFeedback,
        require_cross_family,
        surrogate_feedback,
        surrogate_proxy_reward,
    )
except ImportError:  # pragma: no cover - package-qualified fallback
    from scripts.autopilot.skill_efficacy import (
        SurrogateFeedback,
        require_cross_family,
        surrogate_feedback,
        surrogate_proxy_reward,
    )

from src.autopilot_core.verification_families import cross_family_status

FLAG_ENV = "AUTOPILOT_SURROGATE_VERIFIER"
SCHEMA_VERSION = "ev10b_surrogate_feedback_v1"

_ORACLE_EXACT_KEYS = frozenset(
    {
        "expected",
        "expected_contains",
        "oracle",
        "oracle_pass",
        "ground_truth",
        "test_cases",
        "reference_answer",
        "gold",
        "answers",
        "scoring_config",
        "correct",
        "disposition",
    }
)
_ORACLE_PREFIXES = ("expected_", "oracle_", "ground_truth_")


def surrogate_verifier_enabled() -> bool:
    """Return True when ``autopilot_surrogate_verifier`` is enabled (default False).

    Checks the runtime overlay (``src.flag_env``) first when explicitly present,
    then ``os.environ``, then ``src.features.features().autopilot_surrogate_verifier``.
    Fails closed (False) on unavailable config.
    """
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(FLAG_ENV)
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        raw = os.environ.get(FLAG_ENV)
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    try:
        from src.features import features

        return bool(features().autopilot_surrogate_verifier)
    except Exception:
        return False


def _default_cross_family_check(generator_model: str, verifier_model: str) -> bool:
    return cross_family_status(generator_model, verifier_model)[0]


def sanitize_task_for_verifier(task: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ground-truth oracle fields before exposing a task to the verifier session."""
    sanitized: dict[str, Any] = {}
    for key, value in task.items():
        key_str = str(key)
        lowered = key_str.lower()
        if lowered in _ORACLE_EXACT_KEYS or any(lowered.startswith(p) for p in _ORACLE_PREFIXES):
            continue
        sanitized[key_str] = value
    if os.environ.get("AUTOPILOT_VERIFIER_BLINDNESS_GUARD", "1") != "0":
        try:
            from src.autopilot_core.verifier_blindness_guard import strip_outcome_keys

            sanitized = strip_outcome_keys(sanitized)
        except Exception:  # fail-safe: never break verification on guard error
            pass
    return sanitized


@dataclass(frozen=True)
class SurrogateAssertionOutcome:
    """Outcome of a single self-authored verifier assertion."""

    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class SurrogateTaskResult:
    """Per-task surrogate-verifier scoring outcome with oracle arbitration."""

    qid: str
    generator_model: str
    verifier_model: str
    assertions: tuple[SurrogateAssertionOutcome, ...]
    proxy_reward: float
    feedback: SurrogateFeedback
    oracle_pass: bool | None
    authoritative_pass: bool
    leak_constrained: bool = False

    def to_author_dict(self, *, opaque_bit_only: bool = True) -> dict[str, Any]:
        """Project feedback for the artifact-author path.

        When ``opaque_bit_only`` is True or ``feedback.opaque_only`` is True
        (surrogate passed while authoritative oracle failed), returns ONLY the
        opaque correctness bit so the author cannot overfit to held-out tests.
        """
        if opaque_bit_only or self.feedback.opaque_only:
            return {
                "qid": self.qid,
                "correct": bool(self.authoritative_pass),
                "opaque_only": True,
            }
        payload: dict[str, Any] = {
            "qid": self.qid,
            "correct": bool(self.authoritative_pass),
            "opaque_only": False,
            "dense_feedback": bool(self.feedback.dense_feedback),
        }
        if self.feedback.dense_feedback:
            payload["proxy_reward"] = round(float(self.proxy_reward), 6)
            payload["failed_assertions"] = [
                {"name": a.name, "detail": a.detail}
                for a in self.assertions
                if not a.passed
            ]
        return payload


@dataclass(frozen=True)
class SurrogateBatchResult:
    """Aggregated batch result emitted into ``eval_details.details['surrogate_feedback']``."""

    task_results: tuple[SurrogateTaskResult, ...] = field(default_factory=tuple)
    verifier_model: str = ""
    cross_family_verified: bool = True
    opaque_bit_only: bool = True

    @property
    def proxy_reward(self) -> float:
        if not self.task_results:
            return 0.0
        mean = sum(t.proxy_reward for t in self.task_results) / len(self.task_results)
        return round(float(mean), 6)

    @property
    def dense_feedback(self) -> bool:
        return any(t.feedback.dense_feedback for t in self.task_results)

    @property
    def opaque_only(self) -> bool:
        return any(t.feedback.opaque_only for t in self.task_results)

    @property
    def accepted(self) -> bool:
        return bool(self.task_results) and all(t.feedback.accepted for t in self.task_results)

    def to_journal_payload(self) -> dict[str, Any]:
        """Build the exact ``surrogate_feedback`` dict consumed by ``eval_task_coverage_report.py``."""
        generator_models = sorted({t.generator_model for t in self.task_results if t.generator_model})
        oracle_conflicts = sum(1 for t in self.task_results if t.feedback.opaque_only)
        return {
            "proxy_reward": self.proxy_reward,
            "dense_feedback": self.dense_feedback,
            "opaque_only": self.opaque_only,
            "accepted": self.accepted,
            "schema_version": SCHEMA_VERSION,
            "tasks_evaluated": len(self.task_results),
            "n_assertions": sum(len(t.assertions) for t in self.task_results),
            "oracle_conflicts": oracle_conflicts,
            "oracle_authoritative": True,
            "cross_family_verified": bool(self.cross_family_verified),
            "generator_models": generator_models,
            "verifier_model": self.verifier_model,
            "author_feedback": [
                t.to_author_dict(opaque_bit_only=self.opaque_bit_only)
                for t in self.task_results
            ],
        }


def normalize_assertion_outcomes(raw: Any) -> tuple[tuple[SurrogateAssertionOutcome, ...], str | None]:
    """Normalize injected verifier session output into typed assertion outcomes."""
    session_verifier_model: str | None = None
    items: Any = raw
    if isinstance(raw, Mapping):
        if raw.get("verifier_model") is not None:
            session_verifier_model = str(raw["verifier_model"])
        items = raw.get("assertions", ())

    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise TypeError(
            "verifier_session must return a sequence of assertions or mapping with 'assertions'"
        )

    outcomes: list[SurrogateAssertionOutcome] = []
    for idx, entry in enumerate(items):
        if isinstance(entry, SurrogateAssertionOutcome):
            outcomes.append(entry)
        elif isinstance(entry, bool):
            outcomes.append(SurrogateAssertionOutcome(name=f"assertion_{idx}", passed=entry))
        elif isinstance(entry, Mapping):
            if "passed" not in entry:
                raise ValueError(f"assertion entry at index {idx} missing 'passed' boolean")
            outcomes.append(
                SurrogateAssertionOutcome(
                    name=str(entry.get("name") or f"assertion_{idx}"),
                    passed=bool(entry["passed"]),
                    detail=str(entry.get("detail") or ""),
                )
            )
        else:
            raise TypeError(f"unsupported assertion entry type at index {idx}: {type(entry).__name__}")
    return tuple(outcomes), session_verifier_model


def verify_task_surrogate(
    task: Mapping[str, Any],
    *,
    generator_model: str,
    verifier_model: str,
    verifier_session: Callable[[Mapping[str, Any]], Any],
    oracle_pass: bool | None = None,
    cross_family_fn: Callable[[str, str], bool] | None = None,
    leak_constrained: bool = False,
) -> SurrogateTaskResult:
    """Run cross-family surrogate verification for one task with oracle arbitration."""
    cfn = cross_family_fn or _default_cross_family_check
    require_cross_family(generator_model, verifier_model, cfn)

    sanitized = sanitize_task_for_verifier(task)
    raw_output = verifier_session(sanitized)
    assertions, session_verifier = normalize_assertion_outcomes(raw_output)
    effective_verifier = session_verifier or verifier_model
    if session_verifier and session_verifier != verifier_model:
        require_cross_family(generator_model, effective_verifier, cfn)

    reward = surrogate_proxy_reward([a.passed for a in assertions])
    fb = surrogate_feedback(reward, oracle_pass=oracle_pass)
    authoritative_pass = bool(oracle_pass) if oracle_pass is not None else bool(fb.accepted)

    qid = str(
        task.get("qid")
        or task.get("question_id")
        or task.get("id")
        or "unknown"
    )
    return SurrogateTaskResult(
        qid=qid,
        generator_model=str(generator_model),
        verifier_model=str(effective_verifier),
        assertions=assertions,
        proxy_reward=round(float(reward), 6),
        feedback=fb,
        oracle_pass=oracle_pass,
        authoritative_pass=authoritative_pass,
        leak_constrained=bool(leak_constrained),
    )


def run_surrogate_verification(
    tasks: Sequence[Mapping[str, Any]],
    *,
    verifier_session: Callable[[Mapping[str, Any]], Any],
    verifier_model: str,
    default_generator_model: str = "",
    cross_family_fn: Callable[[str, str], bool] | None = None,
    opaque_bit_only: bool = True,
) -> SurrogateBatchResult:
    """Run EV-10b surrogate verification across a batch of tasks.

    Each task mapping may carry ``generator_model`` (falling back to
    ``default_generator_model``), ``oracle_pass`` (``bool | None``), and
    ``leak_constrained`` (``bool``). Oracle fields are stripped before calling
    ``verifier_session``. Cross-family independence is enforced fail-closed via
    ``cross_family_fn`` before any verifier session runs.
    """
    cfn = cross_family_fn or _default_cross_family_check
    resolved_verifier = str(verifier_model or "")

    # Preflight cross-family check across every task BEFORE invoking any verifier session.
    task_generators: list[str] = []
    for task in tasks:
        gen = str(task.get("generator_model") or default_generator_model or "")
        require_cross_family(gen, resolved_verifier, cfn)
        task_generators.append(gen)

    results: list[SurrogateTaskResult] = []
    for task, gen in zip(tasks, task_generators):
        raw_oracle = task.get("oracle_pass")
        oracle_pass: bool | None = None if raw_oracle is None else bool(raw_oracle)
        results.append(
            verify_task_surrogate(
                task,
                generator_model=gen,
                verifier_model=resolved_verifier,
                verifier_session=verifier_session,
                oracle_pass=oracle_pass,
                cross_family_fn=cfn,
                leak_constrained=bool(task.get("leak_constrained", False)),
            )
        )

    return SurrogateBatchResult(
        task_results=tuple(results),
        verifier_model=resolved_verifier,
        cross_family_verified=True,
        opaque_bit_only=bool(opaque_bit_only),
    )


def build_eval_tower_surrogate_tasks(
    questions: Sequence[Mapping[str, Any]],
    question_results: Sequence[Any],
    *,
    default_generator_model: str = "",
) -> list[dict[str, Any]]:
    """Build sanitized task inputs + authoritative oracle bits from EvalTower results."""
    q_by_key: dict[str, Mapping[str, Any]] = {}
    for q in questions:
        for key in (q.get("qid"), q.get("id"), q.get("question_id")):
            if key:
                q_by_key[str(key)] = q

    tasks: list[dict[str, Any]] = []
    for r in question_results:
        disposition = str(getattr(r, "disposition", "scored") or "scored")
        if disposition in ("infra_failed", "scoring_failed"):
            continue
        qid = str(getattr(r, "qid", "") or getattr(r, "question_id", "") or "")
        q_meta = q_by_key.get(qid) or q_by_key.get(str(getattr(r, "question_id", "") or "")) or {}
        leak_constrained = bool(q_meta.get("leak_constrained", False))
        scoring_method = str(getattr(r, "scoring_method", "") or q_meta.get("scoring_method", "") or "")
        expected = getattr(r, "expected", "") or q_meta.get("expected", "")
        has_oracle = (
            not leak_constrained
            and scoring_method not in ("", "none", "surrogate")
            and bool(expected or scoring_method == "programmatic")
        )
        oracle_pass: bool | None = bool(getattr(r, "correct", False)) if has_oracle else None
        tasks.append(
            {
                "qid": qid or str(getattr(r, "question_id", "unknown")),
                "question_id": str(getattr(r, "question_id", qid or "unknown")),
                "suite": str(getattr(r, "suite", "unknown")),
                "prompt": str(getattr(r, "prompt", "") or q_meta.get("prompt", "")),
                "answer": str(getattr(r, "answer", "") or ""),
                "generator_model": str(getattr(r, "route_used", "") or default_generator_model),
                "oracle_pass": oracle_pass,
                "leak_constrained": leak_constrained,
            }
        )
    return tasks
