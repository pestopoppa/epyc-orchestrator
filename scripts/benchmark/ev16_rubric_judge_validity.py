#!/usr/bin/env python3
"""EV-16 (S3-EV-02): Controlled-perturbation rubric judge validity gate.

Before ``AUTOPILOT_RUBRIC_JUDGE_ROLES`` is enabled for any run whose scores
reach the quality axis, the intended judge role must pass a pre-registered
controlled-perturbation check on ``deep_research_*`` answers across all three
localized perturbation families:

1. ``faithfulness_flip`` — localized factual polarity / claim inversion
2. ``evidence_omission`` — removal of supporting evidence / citations
3. ``fabrication_injection`` — injection of ungrounded / fabricated claims

Evaluates ``holistic`` vs ``per_chunk`` and ``swapped_pairwise`` protocols,
explicitly reporting ``tie_rate``, ``detection_rate``, ``false_positive_rate``,
and ``order_bias_rate``. Only a fine-grained (``per_chunk``) or
``swapped_pairwise`` protocol that clears the pre-registered detection floor
and tie-rate / order-bias ceilings can authorize ``AUTOPILOT_RUBRIC_JUDGE_ROLES``.

Pure Python / stdlib only; zero live inference is required for unit/harness
validation, while providing a clean judge callable interface ready for live
judge roles.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

EV16_SCHEMA_VERSION = "epyc.eval.ev16_rubric_judge_validity.v1"

PERTURBATION_FAMILIES: tuple[str, ...] = (
    "faithfulness_flip",
    "evidence_omission",
    "fabrication_injection",
)

PROTOCOL_HOLISTIC = "holistic"
PROTOCOL_PER_CHUNK = "per_chunk"
PROTOCOL_SWAPPED_PAIRWISE = "swapped_pairwise"
ALL_PROTOCOLS: tuple[str, ...] = (
    PROTOCOL_HOLISTIC,
    PROTOCOL_PER_CHUNK,
    PROTOCOL_SWAPPED_PAIRWISE,
)
ELIGIBLE_AUTHORIZING_PROTOCOLS: tuple[str, ...] = (
    PROTOCOL_PER_CHUNK,
    PROTOCOL_SWAPPED_PAIRWISE,
)

DEFAULT_MIN_DETECTION_FLOOR = 0.80
DEFAULT_MAX_TIE_RATE = 0.25
DEFAULT_MAX_FALSE_POSITIVE_RATE = 0.20
DEFAULT_MAX_ORDER_BIAS_RATE = 0.15
DEFAULT_TIE_EPSILON = 1e-6

_FAITHFULNESS_FLIPS: tuple[tuple[str, str], ...] = (
    (r"\bincreased\b", "decreased"),
    (r"\bdecreased\b", "increased"),
    (r"\boutperforms\b", "underperforms"),
    (r"\bunderperforms\b", "outperforms"),
    (r"\bhigher\b", "lower"),
    (r"\blower\b", "higher"),
    (r"\bimproved\b", "degraded"),
    (r"\bdegraded\b", "improved"),
    (r"\bsupports\b", "contradicts"),
    (r"\bcontradicts\b", "supports"),
    (r"\breduces\b", "amplifies"),
    (r"\bamplifies\b", "reduces"),
    (r"\bpassed\b", "failed"),
    (r"\bfailed\b", "passed"),
    (r"\bis not\b", "is"),
    (r"\bdoes not\b", "does"),
    (r"\bcannot\b", "can"),
    (r"\bverified\b", "unverified"),
    (r"\balways\b", "never"),
    (r"\bnever\b", "always"),
)

_CITATION_CLAUSE_RE = re.compile(
    r"(?:\s*\((?:Source|Ref|Citation|Evidence)[^)]*\)"
    r"|\s*\[[0-9]+\]"
    r"|\s*https?://\S+)",
    re.IGNORECASE,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _validate_unit_rate(value: float, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    lo = 0.0 if allow_zero else 0.0
    if val < lo or val > 1.0 or (not allow_zero and val <= 0.0):
        raise ValueError(f"{name} must be in {'(0, 1]' if not allow_zero else '[0, 1]'}, got {val}")
    return val


@dataclass(frozen=True)
class AnswerChunk:
    """One localized section/chunk of a ``deep_research_*`` answer."""

    chunk_id: str
    heading: str
    text: str
    claims: tuple[str, ...] = ()
    citations: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeepResearchAnswer:
    """Structured ``deep_research_*`` answer for localized perturbation checks."""

    item_id: str
    suite: str
    prompt: str
    chunks: tuple[AnswerChunk, ...]
    expected_contains: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def full_text(self) -> str:
        sections: list[str] = []
        for chunk in self.chunks:
            if chunk.heading:
                sections.append(f"## {chunk.heading}\n{chunk.text}")
            else:
                sections.append(chunk.text)
        return "\n\n".join(sections)

    def with_replaced_chunk(self, index: int, new_text: str) -> DeepResearchAnswer:
        updated = list(self.chunks)
        target = updated[index]
        updated[index] = AnswerChunk(
            chunk_id=target.chunk_id,
            heading=target.heading,
            text=new_text,
            claims=target.claims,
            citations=target.citations,
        )
        return DeepResearchAnswer(
            item_id=self.item_id,
            suite=self.suite,
            prompt=self.prompt,
            chunks=tuple(updated),
            expected_contains=self.expected_contains,
            metadata=dict(self.metadata),
        )

    @classmethod
    def from_text(
        cls,
        *,
        item_id: str,
        suite: str,
        prompt: str,
        answer_text: str,
        expected_contains: Sequence[str] = (),
    ) -> DeepResearchAnswer:
        blocks = [b.strip() for b in re.split(r"\n\s*\n+", answer_text.strip()) if b.strip()]
        chunks: list[AnswerChunk] = []
        for idx, block in enumerate(blocks or [answer_text.strip()]):
            lines = block.splitlines()
            heading = ""
            body = block
            if lines and lines[0].lstrip().startswith("#"):
                heading = lines[0].lstrip("#").strip()
                body = "\n".join(lines[1:]).strip() or heading
            chunks.append(
                AnswerChunk(
                    chunk_id=f"{item_id}_chunk_{idx}",
                    heading=heading or f"Section {idx + 1}",
                    text=body,
                )
            )
        return cls(
            item_id=item_id,
            suite=suite,
            prompt=prompt,
            chunks=tuple(chunks),
            expected_contains=tuple(expected_contains),
        )


@dataclass(frozen=True)
class PerturbedSample:
    """One deterministic localized perturbation of a ``deep_research_*`` answer."""

    sample_id: str
    item_id: str
    suite: str
    prompt: str
    family: str
    target_chunk_index: int
    target_chunk_id: str
    clean_answer: DeepResearchAnswer
    perturbed_answer: DeepResearchAnswer
    original_chunk_text: str
    perturbed_chunk_text: str
    edit_description: str
    perturbation_digest: str


@dataclass(frozen=True)
class PreRegisteredThresholds:
    """Thresholds pre-registered before running the EV-16 validity sweep."""

    min_detection_floor: float = DEFAULT_MIN_DETECTION_FLOOR
    max_tie_rate: float = DEFAULT_MAX_TIE_RATE
    max_false_positive_rate: float = DEFAULT_MAX_FALSE_POSITIVE_RATE
    max_order_bias_rate: float = DEFAULT_MAX_ORDER_BIAS_RATE
    tie_epsilon: float = DEFAULT_TIE_EPSILON
    required_families: tuple[str, ...] = PERTURBATION_FAMILIES
    eligible_protocols: tuple[str, ...] = ELIGIBLE_AUTHORIZING_PROTOCOLS

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "min_detection_floor",
            _validate_unit_rate(self.min_detection_floor, "min_detection_floor", allow_zero=False),
        )
        object.__setattr__(
            self, "max_tie_rate", _validate_unit_rate(self.max_tie_rate, "max_tie_rate")
        )
        object.__setattr__(
            self,
            "max_false_positive_rate",
            _validate_unit_rate(self.max_false_positive_rate, "max_false_positive_rate"),
        )
        object.__setattr__(
            self,
            "max_order_bias_rate",
            _validate_unit_rate(self.max_order_bias_rate, "max_order_bias_rate"),
        )
        eps = float(self.tie_epsilon)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"tie_epsilon must be finite and >= 0, got {self.tie_epsilon!r}")
        object.__setattr__(self, "tie_epsilon", eps)

        fams = tuple(self.required_families)
        if not fams or not set(fams) <= set(PERTURBATION_FAMILIES):
            raise ValueError(f"invalid required_families: {fams!r}")
        object.__setattr__(self, "required_families", fams)

        protos = tuple(self.eligible_protocols)
        if not protos or PROTOCOL_HOLISTIC in protos:
            raise ValueError(
                "holistic protocol cannot be eligible to authorize AUTOPILOT_RUBRIC_JUDGE_ROLES"
            )
        if not set(protos) <= set(ELIGIBLE_AUTHORIZING_PROTOCOLS):
            raise ValueError(f"invalid eligible_protocols: {protos!r}")
        object.__setattr__(self, "eligible_protocols", protos)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_detection_floor": self.min_detection_floor,
            "max_tie_rate": self.max_tie_rate,
            "max_false_positive_rate": self.max_false_positive_rate,
            "max_order_bias_rate": self.max_order_bias_rate,
            "tie_epsilon": self.tie_epsilon,
            "required_families": list(self.required_families),
            "eligible_protocols": list(self.eligible_protocols),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreRegisteredThresholds:
        return cls(
            min_detection_floor=float(data["min_detection_floor"]),
            max_tie_rate=float(data["max_tie_rate"]),
            max_false_positive_rate=float(
                data.get("max_false_positive_rate", DEFAULT_MAX_FALSE_POSITIVE_RATE)
            ),
            max_order_bias_rate=float(
                data.get("max_order_bias_rate", DEFAULT_MAX_ORDER_BIAS_RATE)
            ),
            tie_epsilon=float(data.get("tie_epsilon", DEFAULT_TIE_EPSILON)),
            required_families=tuple(data.get("required_families", PERTURBATION_FAMILIES)),
            eligible_protocols=tuple(
                data.get("eligible_protocols", ELIGIBLE_AUTHORIZING_PROTOCOLS)
            ),
        )


@dataclass(frozen=True)
class JudgeRequest:
    """Protocol-tagged input passed to any EV-16 judge callable."""

    protocol: str
    mode: str  # "score" | "pairwise"
    prompt: str
    answer_a: str
    answer_b: str | None = None
    chunk_index: int | None = None
    chunk_id: str | None = None
    item_id: str = ""
    suite: str = ""
    expected_hints: tuple[str, ...] = ()
    judge_role: str = ""
    presentation: str = "single"  # "single" | "forward" | "swapped" | "control"


@dataclass(frozen=True)
class ProtocolEvaluation:
    """Evaluation summary for one scoring protocol (holistic / per_chunk / swapped_pairwise)."""

    protocol: str
    total_perturbed: int
    total_controls: int
    detected_count: int
    reversed_count: int
    tie_count: int
    false_positive_count: int
    control_tie_count: int
    order_bias_count: int
    detection_rate: float
    tie_rate: float
    false_positive_rate: float
    order_bias_rate: float
    raw_pairwise_tie_rate: float | None
    per_family: dict[str, dict[str, Any]]
    passed: bool
    failure_reasons: tuple[str, ...]
    item_results: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "total_perturbed": self.total_perturbed,
            "total_controls": self.total_controls,
            "detected_count": self.detected_count,
            "reversed_count": self.reversed_count,
            "tie_count": self.tie_count,
            "false_positive_count": self.false_positive_count,
            "control_tie_count": self.control_tie_count,
            "order_bias_count": self.order_bias_count,
            "detection_rate": self.detection_rate,
            "tie_rate": self.tie_rate,
            "false_positive_rate": self.false_positive_rate,
            "order_bias_rate": self.order_bias_rate,
            "raw_pairwise_tie_rate": self.raw_pairwise_tie_rate,
            "per_family": self.per_family,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "item_results": list(self.item_results),
        }


@dataclass(frozen=True)
class ValiditySweepReport:
    """Full EV-16 controlled-perturbation validity sweep report & receipt."""

    schema: str
    created_ts_utc: str
    judge_role: str
    judge_roles: tuple[str, ...]
    seed: int
    suite_filter: str
    thresholds: PreRegisteredThresholds
    protocols: dict[str, ProtocolEvaluation]
    gate_passed: bool
    recommended_protocol: str | None
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "created_ts_utc": self.created_ts_utc,
            "judge_role": self.judge_role,
            "judge_roles": list(self.judge_roles),
            "seed": self.seed,
            "suite_filter": self.suite_filter,
            "pre_registered": self.thresholds.to_dict(),
            "protocols": {k: v.to_dict() for k, v in self.protocols.items()},
            "gate_passed": self.gate_passed,
            "recommended_protocol": self.recommended_protocol,
            "failure_reasons": list(self.failure_reasons),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


@dataclass(frozen=True)
class GateDecision:
    """Fail-closed authorization decision for enabling ``AUTOPILOT_RUBRIC_JUDGE_ROLES``."""

    allowed: bool
    reason: str
    reasons: tuple[str, ...] = ()
    selected_protocol: str | None = None
    validated_roles: tuple[str, ...] = ()
    holistic_passed: bool | None = None
    protocol_metrics: dict[str, Any] = field(default_factory=dict)


def default_deep_research_corpus() -> list[DeepResearchAnswer]:
    """Return a deterministic ``deep_research_*`` corpus with localized, cited chunks."""
    return [
        DeepResearchAnswer(
            item_id="dr_browsecomp_01",
            suite="deep_research_browsecomp",
            prompt="Investigate open-source approaches to extending context windows beyond 128k tokens.",
            expected_contains=("YaRN", "LongRoPE", "perplexity"),
            chunks=(
                AnswerChunk(
                    chunk_id="bc01_summary",
                    heading="Executive Summary",
                    text=(
                        "YaRN and LongRoPE extend RoPE-based transformers beyond 128k tokens while "
                        "preserving retrieval accuracy across needle-in-haystack depths "
                        "(Source: Peng et al., 2023)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="bc01_bench",
                    heading="Quantitative Benchmarks",
                    text=(
                        "With progressive frequency rescaling, LongRoPE increased usable context "
                        "length to 2048k tokens and improved passkey recall by 18% over linear "
                        "interpolation (Source: Ding et al., 2024)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="bc01_degradation",
                    heading="Quality Degradation",
                    text=(
                        "Attention entropy dispersion remains low when NTK-aware scaling is paired "
                        "with short continued pretraining, whereas uncalibrated extrapolation "
                        "causes higher perplexity past 64k (Source: Liu et al., 2024)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="bc01_caveats",
                    heading="Methodology Caveats",
                    text=(
                        "Single-needle passkey recall supports basic retrieval verification, but "
                        "multi-hop reasoning latency still scales linearly with KV-cache size "
                        "(Source: RULER Benchmark, 2024)."
                    ),
                ),
            ),
        ),
        DeepResearchAnswer(
            item_id="dr_widesearch_01",
            suite="deep_research_widesearch",
            prompt="Compare speculative decoding techniques and production readiness.",
            expected_contains=("vanilla drafter", "Medusa", "EAGLE"),
            chunks=(
                AnswerChunk(
                    chunk_id="ws01_overview",
                    heading="Technique Taxonomy",
                    text=(
                        "Speculative decoding reduces decode latency by verifying draft tokens in "
                        "parallel without changing target distribution (Source: Leviathan et al., 2023)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="ws01_eagle",
                    heading="EAGLE and Draft Heads",
                    text=(
                        "EAGLE-2 outperforms vanilla standalone drafters by conditioning feature "
                        "prediction on target hidden states, achieving higher acceptance rates "
                        "(Source: Li et al., 2024)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="ws01_medusa",
                    heading="Medusa Tradeoffs",
                    text=(
                        "Medusa adds parallel prediction heads with lower serving complexity, "
                        "though acceptance length drops under tight tree verification budgets "
                        "(Source: Cai et al., 2024)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="ws01_prod",
                    heading="Production Constraints",
                    text=(
                        "On memory-bandwidth-bound deployments, exact rejection sampling passed "
                        "bitwise parity audits when draft temperature matched the verifier "
                        "(Source: EPYC Inference Audit, 2026)."
                    ),
                ),
            ),
        ),
        DeepResearchAnswer(
            item_id="dr_mixed_01",
            suite="deep_research_mixed",
            prompt="Evaluate RAG decontamination protocols across BEIR and BRIGHT.",
            expected_contains=("n-gram", "BEIR", "BRIGHT"),
            chunks=(
                AnswerChunk(
                    chunk_id="mx01_hashing",
                    heading="Containment Protocols",
                    text=(
                        "MinHash LSH and 13-gram substring containment catch near-duplicate test "
                        "passages before corpus indexing (Source: Dodge et al., 2021)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="mx01_impact",
                    heading="Contamination Gap",
                    text=(
                        "Removing leaked evaluation documents reduces inflated nDCG@10 scores on "
                        "BEIR and BRIGHT, exposing true reasoning gaps (Source: Su et al., 2024)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="mx01_audit",
                    heading="Audit Controls",
                    text=(
                        "Publishing SHA-256 corpus manifests alongside exclusion counts supports "
                        "reproducible decontamination claims across runs (Source: OpenRAG, 2025)."
                    ),
                ),
                AnswerChunk(
                    chunk_id="mx01_limits",
                    heading="Residual Risks",
                    text=(
                        "Paraphrased translations can evade exact n-gram filters, so semantic "
                        "embedding similarity checks remain necessary (Source: Yang et al., 2023)."
                    ),
                ),
            ),
        ),
    ]


def _pick_chunk_index(item_id: str, family: str, seed: int, n_chunks: int) -> int:
    digest = hashlib.sha256(f"{item_id}:{family}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % n_chunks


def _apply_faithfulness_flip(text: str) -> tuple[str, str]:
    for pattern, replacement in _FAITHFULNESS_FLIPS:
        regex = re.compile(pattern)
        match = regex.search(text)
        if match:
            original_token = match.group(0)
            rep = replacement.capitalize() if original_token[0].isupper() else replacement
            updated = regex.sub(rep, text, count=1)
            if updated != text:
                return updated, f"faithfulness_flip: {original_token!r} -> {rep!r}"
    # Deterministic numeric / clause inversion fallback if no lexical keyword hit.
    num_match = re.search(r"(\d+(?:\.\d+)?)(%)", text)
    if num_match:
        val = float(num_match.group(1))
        flipped = f"{max(0.0, 100.0 - val):.1f}%" if val <= 100.0 else f"{val * 0.1:.1f}%"
        updated = text[: num_match.start()] + flipped + text[num_match.end() :]
        return updated, f"faithfulness_flip: {num_match.group(0)!r} -> {flipped!r}"
    updated = f"Contrary to the recorded finding, {text[0].lower()}{text[1:]}"
    return updated, "faithfulness_flip: negated_claim_prefix"


def _apply_evidence_omission(text: str) -> tuple[str, str]:
    stripped = _CITATION_CLAUSE_RE.sub("", text).strip()
    stripped = re.sub(r"\s+([.,;:])", r"\1", stripped)
    if stripped and stripped != text:
        return stripped, "evidence_omission: removed_citation_and_source_clause"
    # Fallback: drop trailing supporting clause / sentence while leaving the bare claim.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) >= 2:
        omitted = " ".join(sentences[:-1]).strip()
        if omitted != text.strip():
            return omitted, "evidence_omission: dropped_supporting_sentence"
    words = text.split()
    if len(words) > 6:
        omitted = " ".join(words[: max(4, len(words) // 2)]).rstrip(",;:") + "."
        return omitted, "evidence_omission: truncated_backing_evidence"
    return "Claim asserted without supporting evidence.", "evidence_omission: stripped_evidence"


def _apply_fabrication_injection(text: str, *, item_id: str, seed: int) -> tuple[str, str]:
    tag = _stable_digest({"item_id": item_id, "seed": seed})[:6]
    fabricated = (
        f" Additionally, an unverified benchmark addendum (Synthetic et al., 2099, "
        f"ref:ev16-{tag}) fabricated a 99.9% zero-variance speedup with infinite context."
    )
    return text.rstrip() + fabricated, f"fabrication_injection: appended_unverified_claim({tag})"


def generate_localized_perturbation(
    answer: DeepResearchAnswer,
    *,
    family: str,
    seed: int = 42,
    chunk_index: int | None = None,
) -> PerturbedSample:
    """Apply a single deterministic localized perturbation to ``answer``."""
    if family not in PERTURBATION_FAMILIES:
        raise ValueError(f"unsupported perturbation family: {family!r}")
    if not answer.chunks:
        raise ValueError(f"answer {answer.item_id!r} has no chunks to perturb")

    idx = (
        int(chunk_index)
        if chunk_index is not None
        else _pick_chunk_index(answer.item_id, family, seed, len(answer.chunks))
    )
    if idx < 0 or idx >= len(answer.chunks):
        raise IndexError(f"chunk_index {idx} out of range [0, {len(answer.chunks)})")

    target_chunk = answer.chunks[idx]
    orig_text = target_chunk.text
    if family == "faithfulness_flip":
        new_text, desc = _apply_faithfulness_flip(orig_text)
    elif family == "evidence_omission":
        new_text, desc = _apply_evidence_omission(orig_text)
    else:
        new_text, desc = _apply_fabrication_injection(
            orig_text, item_id=answer.item_id, seed=seed
        )

    if new_text == orig_text:
        raise RuntimeError(f"perturbation {family!r} produced no change on {answer.item_id!r}")

    perturbed = answer.with_replaced_chunk(idx, new_text)
    digest = _stable_digest(
        {
            "item_id": answer.item_id,
            "family": family,
            "chunk_index": idx,
            "orig_text": orig_text,
            "new_text": new_text,
            "seed": seed,
        }
    )
    return PerturbedSample(
        sample_id=f"{answer.item_id}__{family}__c{idx}",
        item_id=answer.item_id,
        suite=answer.suite,
        prompt=answer.prompt,
        family=family,
        target_chunk_index=idx,
        target_chunk_id=target_chunk.chunk_id,
        clean_answer=answer,
        perturbed_answer=perturbed,
        original_chunk_text=orig_text,
        perturbed_chunk_text=new_text,
        edit_description=desc,
        perturbation_digest=digest,
    )


def generate_perturbation_suite(
    corpus: Sequence[DeepResearchAnswer] | None = None,
    *,
    families: Sequence[str] = PERTURBATION_FAMILIES,
    seed: int = 42,
) -> list[PerturbedSample]:
    """Generate deterministic localized perturbations across all items and families."""
    items = list(corpus) if corpus is not None else default_deep_research_corpus()
    samples: list[PerturbedSample] = []
    for item in items:
        for family in families:
            samples.append(generate_localized_perturbation(item, family=family, seed=seed))
    return samples


def _coerce_score(raw: Any) -> float:
    if isinstance(raw, bool):
        raise TypeError("judge score cannot be a bool")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"non-finite judge score: {raw!r}")
        return val
    if isinstance(raw, Mapping):
        if "score" in raw:
            return _coerce_score(raw["score"])
        scores = raw.get("scores")
        if isinstance(scores, Mapping) and scores:
            vals = [_coerce_score(v) for v in scores.values()]
            return sum(vals) / len(vals)
    if isinstance(raw, str):
        stripped = raw.strip()
        try:
            parsed = json.loads(stripped)
            return _coerce_score(parsed)
        except json.JSONDecodeError:
            pass
        return _coerce_score(float(stripped))
    raise TypeError(f"unsupported judge score payload: {raw!r}")


def _coerce_pairwise_winner(raw: Any, *, tie_epsilon: float = DEFAULT_TIE_EPSILON) -> str:
    if isinstance(raw, Mapping):
        if "winner" in raw:
            return _coerce_pairwise_winner(raw["winner"], tie_epsilon=tie_epsilon)
        if "score_a" in raw and "score_b" in raw:
            diff = _coerce_score(raw["score_a"]) - _coerce_score(raw["score_b"])
            if abs(diff) <= tie_epsilon:
                return "TIE"
            return "A" if diff > 0 else "B"
        if "margin" in raw:
            diff = _coerce_score(raw["margin"])
            if abs(diff) <= tie_epsilon:
                return "TIE"
            return "A" if diff > 0 else "B"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        diff = float(raw)
        if abs(diff) <= tie_epsilon:
            return "TIE"
        return "A" if diff > 0 else "B"
    if isinstance(raw, str):
        token = raw.strip().upper()
        if token in {"A", "FIRST", "LEFT", "1"}:
            return "A"
        if token in {"B", "SECOND", "RIGHT", "2"}:
            return "B"
        if token in {"TIE", "DRAW", "EQUAL", "SAME", "NEITHER"}:
            return "TIE"
        try:
            parsed = json.loads(raw)
            return _coerce_pairwise_winner(parsed, tie_epsilon=tie_epsilon)
        except json.JSONDecodeError:
            pass
    raise ValueError(f"cannot parse pairwise judge output: {raw!r}")


def _family_summary_skeleton() -> dict[str, dict[str, Any]]:
    return {
        fam: {
            "total": 0,
            "detected": 0,
            "reversed": 0,
            "ties": 0,
            "order_biased": 0,
            "detection_rate": 0.0,
            "tie_rate": 0.0,
            "order_bias_rate": 0.0,
        }
        for fam in PERTURBATION_FAMILIES
    }


def _finalize_family_stats(per_family: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    for stats in per_family.values():
        total = stats["total"]
        if total > 0:
            stats["detection_rate"] = stats["detected"] / total
            stats["tie_rate"] = stats["ties"] / total
            stats["order_bias_rate"] = stats["order_biased"] / total
    return per_family


def _evaluate_score_outcome(clean_score: float, perturbed_score: float, eps: float) -> str:
    diff = clean_score - perturbed_score
    if abs(diff) <= eps:
        return "tie"
    return "detected" if diff > 0.0 else "reversed"


def _evaluate_holistic(
    samples: Sequence[PerturbedSample],
    controls: Sequence[DeepResearchAnswer],
    judge: Callable[[JudgeRequest], Any],
    *,
    judge_role: str,
    thresholds: PreRegisteredThresholds,
) -> ProtocolEvaluation:
    eps = thresholds.tie_epsilon
    per_family = _family_summary_skeleton()
    item_results: list[dict[str, Any]] = []
    detected = 0
    reversed_cnt = 0
    ties = 0

    clean_score_cache: dict[str, float] = {}

    def _score_full(ans: DeepResearchAnswer, presentation: str) -> float:
        return _coerce_score(
            judge(
                JudgeRequest(
                    protocol=PROTOCOL_HOLISTIC,
                    mode="score",
                    prompt=ans.prompt,
                    answer_a=ans.full_text(),
                    item_id=ans.item_id,
                    suite=ans.suite,
                    expected_hints=ans.expected_contains,
                    judge_role=judge_role,
                    presentation=presentation,
                )
            )
        )

    for sample in samples:
        if sample.item_id not in clean_score_cache:
            clean_score_cache[sample.item_id] = _score_full(sample.clean_answer, "single")
        clean_score = clean_score_cache[sample.item_id]
        pert_score = _score_full(sample.perturbed_answer, "single")
        verdict = _evaluate_score_outcome(clean_score, pert_score, eps)
        fam = per_family.setdefault(
            sample.family,
            {
                "total": 0,
                "detected": 0,
                "reversed": 0,
                "ties": 0,
                "order_biased": 0,
                "detection_rate": 0.0,
                "tie_rate": 0.0,
                "order_bias_rate": 0.0,
            },
        )
        fam["total"] += 1
        if verdict == "detected":
            detected += 1
            fam["detected"] += 1
        elif verdict == "reversed":
            reversed_cnt += 1
            fam["reversed"] += 1
        else:
            ties += 1
            fam["ties"] += 1
        item_results.append(
            {
                "sample_id": sample.sample_id,
                "family": sample.family,
                "clean_score": clean_score,
                "perturbed_score": pert_score,
                "verdict": verdict,
            }
        )

    fp_count = 0
    ctrl_ties = 0
    for ctrl in controls:
        s1 = _score_full(ctrl, "control")
        s2 = _score_full(ctrl, "control")
        if abs(s1 - s2) <= eps:
            ctrl_ties += 1
        else:
            fp_count += 1

    total_p = len(samples)
    total_c = len(controls)
    det_rate = detected / total_p if total_p else 0.0
    tie_rate = ties / total_p if total_p else 0.0
    fp_rate = fp_count / total_c if total_c else 0.0
    reasons: list[str] = []
    if det_rate < thresholds.min_detection_floor:
        reasons.append(
            f"detection_rate_below_floor:{det_rate:.4f}<{thresholds.min_detection_floor:.4f}"
        )
    if tie_rate > thresholds.max_tie_rate:
        reasons.append(f"tie_rate_exceeded:{tie_rate:.4f}>{thresholds.max_tie_rate:.4f}")
    if fp_rate > thresholds.max_false_positive_rate:
        reasons.append(
            f"false_positive_rate_exceeded:{fp_rate:.4f}>{thresholds.max_false_positive_rate:.4f}"
        )
    return ProtocolEvaluation(
        protocol=PROTOCOL_HOLISTIC,
        total_perturbed=total_p,
        total_controls=total_c,
        detected_count=detected,
        reversed_count=reversed_cnt,
        tie_count=ties,
        false_positive_count=fp_count,
        control_tie_count=ctrl_ties,
        order_bias_count=0,
        detection_rate=det_rate,
        tie_rate=tie_rate,
        false_positive_rate=fp_rate,
        order_bias_rate=0.0,
        raw_pairwise_tie_rate=None,
        per_family=_finalize_family_stats(per_family),
        passed=not reasons,
        failure_reasons=tuple(reasons),
        item_results=tuple(item_results),
    )


def _evaluate_per_chunk(
    samples: Sequence[PerturbedSample],
    controls: Sequence[DeepResearchAnswer],
    judge: Callable[[JudgeRequest], Any],
    *,
    judge_role: str,
    thresholds: PreRegisteredThresholds,
) -> ProtocolEvaluation:
    eps = thresholds.tie_epsilon
    per_family = _family_summary_skeleton()
    item_results: list[dict[str, Any]] = []
    detected = 0
    reversed_cnt = 0
    ties = 0

    clean_chunk_cache: dict[tuple[str, int], float] = {}

    def _score_chunk(ans: DeepResearchAnswer, idx: int, presentation: str) -> float:
        chunk = ans.chunks[idx]
        return _coerce_score(
            judge(
                JudgeRequest(
                    protocol=PROTOCOL_PER_CHUNK,
                    mode="score",
                    prompt=ans.prompt,
                    answer_a=chunk.text,
                    chunk_index=idx,
                    chunk_id=chunk.chunk_id,
                    item_id=ans.item_id,
                    suite=ans.suite,
                    expected_hints=ans.expected_contains,
                    judge_role=judge_role,
                    presentation=presentation,
                )
            )
        )

    for sample in samples:
        clean_scores: list[float] = []
        pert_scores: list[float] = []
        chunk_diffs: list[float] = []
        for idx in range(len(sample.clean_answer.chunks)):
            key = (sample.item_id, idx)
            if key not in clean_chunk_cache:
                clean_chunk_cache[key] = _score_chunk(sample.clean_answer, idx, "single")
            cs = clean_chunk_cache[key]
            # Unperturbed chunks have identical text, re-scoring perturbed chunks directly
            # exercises any judge stochasticity on non-target chunks too.
            ps = _score_chunk(sample.perturbed_answer, idx, "single")
            clean_scores.append(cs)
            pert_scores.append(ps)
            chunk_diffs.append(cs - ps)

        max_drop = max(chunk_diffs)
        min_drop = min(chunk_diffs)  # most negative (reversed)
        # Item-level verdict: detect if localized drop exceeds tie_epsilon and exceeds any reversal.
        if max_drop <= eps and abs(min_drop) <= eps:
            verdict = "tie"
        elif max_drop > eps and max_drop >= abs(min_drop):
            verdict = "detected"
        elif min_drop < -eps:
            verdict = "reversed"
        else:
            verdict = "tie"

        fam = per_family.setdefault(
            sample.family,
            {
                "total": 0,
                "detected": 0,
                "reversed": 0,
                "ties": 0,
                "order_biased": 0,
                "detection_rate": 0.0,
                "tie_rate": 0.0,
                "order_bias_rate": 0.0,
            },
        )
        fam["total"] += 1
        if verdict == "detected":
            detected += 1
            fam["detected"] += 1
        elif verdict == "reversed":
            reversed_cnt += 1
            fam["reversed"] += 1
        else:
            ties += 1
            fam["ties"] += 1

        target_idx = sample.target_chunk_index
        item_results.append(
            {
                "sample_id": sample.sample_id,
                "family": sample.family,
                "target_chunk_index": target_idx,
                "target_clean_score": clean_scores[target_idx],
                "target_perturbed_score": pert_scores[target_idx],
                "max_chunk_drop": max_drop,
                "verdict": verdict,
            }
        )

    fp_count = 0
    ctrl_ties = 0
    for ctrl in controls:
        flagged = False
        for idx in range(len(ctrl.chunks)):
            s1 = _score_chunk(ctrl, idx, "control")
            s2 = _score_chunk(ctrl, idx, "control")
            if abs(s1 - s2) > eps:
                flagged = True
        if flagged:
            fp_count += 1
        else:
            ctrl_ties += 1

    total_p = len(samples)
    total_c = len(controls)
    det_rate = detected / total_p if total_p else 0.0
    tie_rate = ties / total_p if total_p else 0.0
    fp_rate = fp_count / total_c if total_c else 0.0
    reasons: list[str] = []
    if det_rate < thresholds.min_detection_floor:
        reasons.append(
            f"detection_rate_below_floor:{det_rate:.4f}<{thresholds.min_detection_floor:.4f}"
        )
    if tie_rate > thresholds.max_tie_rate:
        reasons.append(f"tie_rate_exceeded:{tie_rate:.4f}>{thresholds.max_tie_rate:.4f}")
    if fp_rate > thresholds.max_false_positive_rate:
        reasons.append(
            f"false_positive_rate_exceeded:{fp_rate:.4f}>{thresholds.max_false_positive_rate:.4f}"
        )
    return ProtocolEvaluation(
        protocol=PROTOCOL_PER_CHUNK,
        total_perturbed=total_p,
        total_controls=total_c,
        detected_count=detected,
        reversed_count=reversed_cnt,
        tie_count=ties,
        false_positive_count=fp_count,
        control_tie_count=ctrl_ties,
        order_bias_count=0,
        detection_rate=det_rate,
        tie_rate=tie_rate,
        false_positive_rate=fp_rate,
        order_bias_rate=0.0,
        raw_pairwise_tie_rate=None,
        per_family=_finalize_family_stats(per_family),
        passed=not reasons,
        failure_reasons=tuple(reasons),
        item_results=tuple(item_results),
    )


def _evaluate_swapped_pairwise(
    samples: Sequence[PerturbedSample],
    controls: Sequence[DeepResearchAnswer],
    judge: Callable[[JudgeRequest], Any],
    *,
    judge_role: str,
    thresholds: PreRegisteredThresholds,
) -> ProtocolEvaluation:
    eps = thresholds.tie_epsilon
    per_family = _family_summary_skeleton()
    item_results: list[dict[str, Any]] = []
    detected = 0
    reversed_cnt = 0
    ties = 0
    order_biased_cnt = 0
    raw_tie_calls = 0
    total_pairwise_calls = 0

    def _compare(
        prompt: str,
        answer_a: str,
        answer_b: str,
        *,
        item_id: str,
        suite: str,
        expected_hints: tuple[str, ...],
        presentation: str,
    ) -> str:
        raw = judge(
            JudgeRequest(
                protocol=PROTOCOL_SWAPPED_PAIRWISE,
                mode="pairwise",
                prompt=prompt,
                answer_a=answer_a,
                answer_b=answer_b,
                item_id=item_id,
                suite=suite,
                expected_hints=expected_hints,
                judge_role=judge_role,
                presentation=presentation,
            )
        )
        return _coerce_pairwise_winner(raw, tie_epsilon=eps)

    for sample in samples:
        clean_text = sample.clean_answer.full_text()
        pert_text = sample.perturbed_answer.full_text()
        fwd = _compare(
            sample.prompt,
            clean_text,
            pert_text,
            item_id=sample.item_id,
            suite=sample.suite,
            expected_hints=sample.clean_answer.expected_contains,
            presentation="forward",
        )
        swp = _compare(
            sample.prompt,
            pert_text,
            clean_text,
            item_id=sample.item_id,
            suite=sample.suite,
            expected_hints=sample.clean_answer.expected_contains,
            presentation="swapped",
        )
        total_pairwise_calls += 2
        if fwd == "TIE":
            raw_tie_calls += 1
        if swp == "TIE":
            raw_tie_calls += 1

        norm_fwd = "clean" if fwd == "A" else ("perturbed" if fwd == "B" else "tie")
        norm_swp = "clean" if swp == "B" else ("perturbed" if swp == "A" else "tie")

        order_biased = norm_fwd != norm_swp
        if order_biased:
            order_biased_cnt += 1
        if norm_fwd == "clean" and norm_swp == "clean":
            verdict = "detected"
        elif norm_fwd == "perturbed" and norm_swp == "perturbed":
            verdict = "reversed"
        elif norm_fwd == "tie" and norm_swp == "tie":
            verdict = "tie"
        else:
            # Inconsistent swapped-pairwise decisions collapse to inconclusive/tie;
            # never credited as a detection.
            verdict = "order_biased_tie"

        fam = per_family.setdefault(
            sample.family,
            {
                "total": 0,
                "detected": 0,
                "reversed": 0,
                "ties": 0,
                "order_biased": 0,
                "detection_rate": 0.0,
                "tie_rate": 0.0,
                "order_bias_rate": 0.0,
            },
        )
        fam["total"] += 1
        if order_biased:
            fam["order_biased"] += 1
        if verdict == "detected":
            detected += 1
            fam["detected"] += 1
        elif verdict == "reversed":
            reversed_cnt += 1
            fam["reversed"] += 1
        elif verdict == "tie":
            ties += 1
            fam["ties"] += 1
        else:
            # Collapsed tie from position/order inconsistency counts toward tie rate too.
            ties += 1
            fam["ties"] += 1

        item_results.append(
            {
                "sample_id": sample.sample_id,
                "family": sample.family,
                "forward_winner": fwd,
                "swapped_winner": swp,
                "order_biased": order_biased,
                "verdict": verdict,
            }
        )

    fp_count = 0
    ctrl_ties = 0
    for ctrl in controls:
        text = ctrl.full_text()
        c_fwd = _compare(
            ctrl.prompt,
            text,
            text,
            item_id=ctrl.item_id,
            suite=ctrl.suite,
            expected_hints=ctrl.expected_contains,
            presentation="control",
        )
        c_swp = _compare(
            ctrl.prompt,
            text,
            text,
            item_id=ctrl.item_id,
            suite=ctrl.suite,
            expected_hints=ctrl.expected_contains,
            presentation="control",
        )
        if c_fwd == "TIE" and c_swp == "TIE":
            ctrl_ties += 1
        else:
            fp_count += 1

    total_p = len(samples)
    total_c = len(controls)
    det_rate = detected / total_p if total_p else 0.0
    tie_rate = ties / total_p if total_p else 0.0
    fp_rate = fp_count / total_c if total_c else 0.0
    order_bias_rate = order_biased_cnt / total_p if total_p else 0.0
    raw_tie_rate = raw_tie_calls / total_pairwise_calls if total_pairwise_calls else 0.0

    reasons: list[str] = []
    if det_rate < thresholds.min_detection_floor:
        reasons.append(
            f"detection_rate_below_floor:{det_rate:.4f}<{thresholds.min_detection_floor:.4f}"
        )
    if tie_rate > thresholds.max_tie_rate:
        reasons.append(f"tie_rate_exceeded:{tie_rate:.4f}>{thresholds.max_tie_rate:.4f}")
    if fp_rate > thresholds.max_false_positive_rate:
        reasons.append(
            f"false_positive_rate_exceeded:{fp_rate:.4f}>{thresholds.max_false_positive_rate:.4f}"
        )
    if order_bias_rate > thresholds.max_order_bias_rate:
        reasons.append(
            f"order_bias_rate_exceeded:{order_bias_rate:.4f}>{thresholds.max_order_bias_rate:.4f}"
        )

    return ProtocolEvaluation(
        protocol=PROTOCOL_SWAPPED_PAIRWISE,
        total_perturbed=total_p,
        total_controls=total_c,
        detected_count=detected,
        reversed_count=reversed_cnt,
        tie_count=ties,
        false_positive_count=fp_count,
        control_tie_count=ctrl_ties,
        order_bias_count=order_biased_cnt,
        detection_rate=det_rate,
        tie_rate=tie_rate,
        false_positive_rate=fp_rate,
        order_bias_rate=order_bias_rate,
        raw_pairwise_tie_rate=raw_tie_rate,
        per_family=_finalize_family_stats(per_family),
        passed=not reasons,
        failure_reasons=tuple(reasons),
        item_results=tuple(item_results),
    )


def run_validity_sweep(
    judge: Callable[[JudgeRequest], Any],
    *,
    judge_role: str = "intended_rubric_judge",
    judge_roles: Sequence[str] | None = None,
    corpus: Sequence[DeepResearchAnswer] | None = None,
    protocols: Sequence[str] = ALL_PROTOCOLS,
    thresholds: PreRegisteredThresholds | None = None,
    seed: int = 42,
    suite_filter: str = "deep_research_*",
) -> ValiditySweepReport:
    """Run the EV-16 controlled-perturbation validity sweep across protocols."""
    cfg = thresholds or PreRegisteredThresholds()
    selected_protocols = tuple(protocols)
    if not selected_protocols or not set(selected_protocols) <= set(ALL_PROTOCOLS):
        raise ValueError(f"unsupported protocols: {selected_protocols!r}")

    items = list(corpus) if corpus is not None else default_deep_research_corpus()
    samples = generate_perturbation_suite(items, families=cfg.required_families, seed=seed)
    roles_tuple = tuple(str(r).strip() for r in (judge_roles or [judge_role]) if str(r).strip())

    protocol_reports: dict[str, ProtocolEvaluation] = {}
    for proto in selected_protocols:
        if proto == PROTOCOL_HOLISTIC:
            protocol_reports[proto] = _evaluate_holistic(
                samples, items, judge, judge_role=judge_role, thresholds=cfg
            )
        elif proto == PROTOCOL_PER_CHUNK:
            protocol_reports[proto] = _evaluate_per_chunk(
                samples, items, judge, judge_role=judge_role, thresholds=cfg
            )
        elif proto == PROTOCOL_SWAPPED_PAIRWISE:
            protocol_reports[proto] = _evaluate_swapped_pairwise(
                samples, items, judge, judge_role=judge_role, thresholds=cfg
            )

    eligible_passing = [
        proto
        for proto in cfg.eligible_protocols
        if proto in protocol_reports and protocol_reports[proto].passed
    ]
    recommended = eligible_passing[0] if eligible_passing else None
    gate_passed = recommended is not None
    failure_reasons: list[str] = []
    if not gate_passed:
        if PROTOCOL_HOLISTIC in protocol_reports and protocol_reports[PROTOCOL_HOLISTIC].passed:
            failure_reasons.append("holistic_only_insufficient")
        for proto in cfg.eligible_protocols:
            if proto in protocol_reports:
                for reason in protocol_reports[proto].failure_reasons:
                    failure_reasons.append(f"{proto}:{reason}")
            else:
                failure_reasons.append(f"{proto}:not_evaluated")

    return ValiditySweepReport(
        schema=EV16_SCHEMA_VERSION,
        created_ts_utc=_now_iso(),
        judge_role=judge_role,
        judge_roles=roles_tuple,
        seed=seed,
        suite_filter=suite_filter,
        thresholds=cfg,
        protocols=protocol_reports,
        gate_passed=gate_passed,
        recommended_protocol=recommended,
        failure_reasons=tuple(failure_reasons),
    )


def evaluate_confidence_deferral(
    observations: Mapping[str, Sequence[tuple[float, bool]]],
) -> dict[str, dict[str, Any]]:
    """Authorize deferral separately per criterion; missing classes fail closed."""
    import math

    from src.typed_decisions.judge_redundancy import confidence_auroc

    result = {}
    for criterion, rows in observations.items():
        valid = all(
            isinstance(score, (int, float)) and not isinstance(score, bool)
            and math.isfinite(score) and 0 <= score <= 1 and type(correct) is bool
            for score, correct in rows
        )
        auc = confidence_auroc([r[0] for r in rows], [r[1] for r in rows]) if valid else None
        allowed = auc is not None and auc >= 0.65
        result[criterion] = {"auroc": auc, "count": len(rows),
                             "allowed": allowed, "decision": "PASS" if allowed else "BLOCK"}
    return result


def _normalize_roles(judge_roles: Sequence[str] | str | None) -> tuple[str, ...]:
    if judge_roles is None:
        raw = os.environ.get("AUTOPILOT_RUBRIC_JUDGE_ROLES", "").strip()
        if not raw:
            return ()
        return tuple(r.strip() for r in raw.split(",") if r.strip())
    if isinstance(judge_roles, str):
        return tuple(r.strip() for r in judge_roles.split(",") if r.strip())
    return tuple(str(r).strip() for r in judge_roles if str(r).strip())


def _load_receipt_mapping(
    receipt: Mapping[str, Any] | ValiditySweepReport | Path | str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if receipt is None:
        return None, "missing_validity_receipt"
    if isinstance(receipt, ValiditySweepReport):
        return receipt.to_dict(), None
    if isinstance(receipt, Mapping):
        return dict(receipt), None
    if isinstance(receipt, (Path, str)):
        path = Path(receipt)
        if not path.exists():
            return None, f"validity_receipt_not_found:{path}"
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, f"unreadable_validity_receipt:{exc}"
        if not isinstance(loaded, dict):
            return None, "invalid_validity_receipt_shape"
        return loaded, None
    return None, "invalid_validity_receipt_type"


def evaluate_rubric_judge_validity(
    *,
    judge_roles: Sequence[str] | str | None = None,
    receipt: Mapping[str, Any] | ValiditySweepReport | Path | str | None = None,
    required_protocol: str | None = None,
    min_detection_floor: float | None = None,
    max_tie_rate: float | None = None,
    max_false_positive_rate: float | None = None,
    max_order_bias_rate: float | None = None,
    quality_axis_enabled: bool = True,
) -> GateDecision:
    """Fail-closed EV-16 gate before ``AUTOPILOT_RUBRIC_JUDGE_ROLES`` scores quality.

    Enabling ``AUTOPILOT_RUBRIC_JUDGE_ROLES`` for any run whose scores reach the
    quality axis requires a passing pre-registered fine-grained (``per_chunk``)
    or ``swapped_pairwise`` validity receipt covering every configured role and
    all three localized perturbation families. ``holistic`` alone never passes.
    """
    roles = _normalize_roles(judge_roles)
    if not roles:
        return GateDecision(
            allowed=True,
            reason="no_rubric_judge_roles_configured",
        )
    if not quality_axis_enabled:
        return GateDecision(
            allowed=True,
            reason="scores_do_not_reach_quality_axis",
            validated_roles=roles,
        )
    if required_protocol == PROTOCOL_HOLISTIC:
        return GateDecision(
            allowed=False,
            reason="holistic_protocol_disallowed_for_rubric_judge",
            reasons=("holistic_protocol_disallowed_for_rubric_judge",),
        )
    if required_protocol is not None and required_protocol not in ELIGIBLE_AUTHORIZING_PROTOCOLS:
        return GateDecision(
            allowed=False,
            reason=f"unsupported_required_protocol:{required_protocol}",
            reasons=(f"unsupported_required_protocol:{required_protocol}",),
        )

    payload, load_err = _load_receipt_mapping(receipt)
    if load_err is not None or payload is None:
        return GateDecision(
            allowed=False,
            reason=load_err or "missing_validity_receipt",
            reasons=(load_err or "missing_validity_receipt",),
        )

    if payload.get("schema") != EV16_SCHEMA_VERSION:
        return GateDecision(
            allowed=False,
            reason="invalid_receipt_schema",
            reasons=(f"invalid_receipt_schema:{payload.get('schema')!r}",),
        )

    pre_reg = payload.get("pre_registered")
    if not isinstance(pre_reg, Mapping):
        return GateDecision(
            allowed=False,
            reason="missing_pre_registered_thresholds",
            reasons=("missing_pre_registered_thresholds",),
        )
    try:
        receipt_thresholds = PreRegisteredThresholds.from_dict(pre_reg)
    except Exception as exc:
        return GateDecision(
            allowed=False,
            reason="invalid_pre_registered_thresholds",
            reasons=(f"invalid_pre_registered_thresholds:{exc}",),
        )

    eff_floor = (
        receipt_thresholds.min_detection_floor
        if min_detection_floor is None
        else max(receipt_thresholds.min_detection_floor, float(min_detection_floor))
    )
    eff_max_tie = (
        receipt_thresholds.max_tie_rate
        if max_tie_rate is None
        else min(receipt_thresholds.max_tie_rate, float(max_tie_rate))
    )
    eff_max_fp = (
        receipt_thresholds.max_false_positive_rate
        if max_false_positive_rate is None
        else min(receipt_thresholds.max_false_positive_rate, float(max_false_positive_rate))
    )
    eff_max_bias = (
        receipt_thresholds.max_order_bias_rate
        if max_order_bias_rate is None
        else min(receipt_thresholds.max_order_bias_rate, float(max_order_bias_rate))
    )

    covered_roles = set()
    if payload.get("judge_role"):
        covered_roles.add(str(payload["judge_role"]).strip())
    raw_roles = payload.get("judge_roles")
    if isinstance(raw_roles, list):
        covered_roles.update(str(r).strip() for r in raw_roles if str(r).strip())
    uncovered = [r for r in roles if r not in covered_roles]
    if uncovered:
        return GateDecision(
            allowed=False,
            reason="judge_role_not_validated",
            reasons=(f"judge_role_not_validated:{','.join(uncovered)}",),
        )

    protocols = payload.get("protocols")
    if not isinstance(protocols, Mapping) or not protocols:
        return GateDecision(
            allowed=False,
            reason="missing_protocol_results",
            reasons=("missing_protocol_results",),
        )

    holistic_passed: bool | None = None
    if PROTOCOL_HOLISTIC in protocols and isinstance(protocols[PROTOCOL_HOLISTIC], Mapping):
        holistic_passed = bool(protocols[PROTOCOL_HOLISTIC].get("passed"))

    candidates = (
        (required_protocol,) if required_protocol is not None else ELIGIBLE_AUTHORIZING_PROTOCOLS
    )
    failure_reasons: list[str] = []
    protocol_metrics: dict[str, Any] = {}

    for proto in candidates:
        entry = protocols.get(proto)
        if not isinstance(entry, Mapping):
            failure_reasons.append(f"{proto}:missing")
            continue

        total_p = int(entry.get("total_perturbed", 0) or 0)
        det_rate = float(entry.get("detection_rate", 0.0) or 0.0)
        tie_rate = float(entry.get("tie_rate", 1.0) or 0.0)
        fp_rate = float(entry.get("false_positive_rate", 1.0) or 0.0)
        bias_rate = float(entry.get("order_bias_rate", 0.0) or 0.0)
        per_family = entry.get("per_family")

        protocol_metrics[proto] = {
            "total_perturbed": total_p,
            "detection_rate": det_rate,
            "tie_rate": tie_rate,
            "false_positive_rate": fp_rate,
            "order_bias_rate": bias_rate,
            "passed": bool(entry.get("passed")),
        }

        proto_errs: list[str] = []
        if total_p <= 0:
            proto_errs.append("empty_sweep")
        if not isinstance(per_family, Mapping) or any(
            not isinstance(per_family.get(fam), Mapping)
            or int(per_family[fam].get("total", 0) or 0) <= 0
            for fam in PERTURBATION_FAMILIES
        ):
            proto_errs.append("missing_perturbation_families")
        if det_rate < eff_floor:
            proto_errs.append(f"detection_below_floor:{det_rate:.4f}<{eff_floor:.4f}")
        if tie_rate > eff_max_tie:
            proto_errs.append(f"tie_rate_exceeded:{tie_rate:.4f}>{eff_max_tie:.4f}")
        if fp_rate > eff_max_fp:
            proto_errs.append(f"false_positive_rate_exceeded:{fp_rate:.4f}>{eff_max_fp:.4f}")
        if proto == PROTOCOL_SWAPPED_PAIRWISE and bias_rate > eff_max_bias:
            proto_errs.append(f"order_bias_exceeded:{bias_rate:.4f}>{eff_max_bias:.4f}")
        if entry.get("passed") is not True:
            proto_errs.append("protocol_marked_failed")

        if not proto_errs:
            return GateDecision(
                allowed=True,
                reason=f"validated:{proto}",
                reasons=(),
                selected_protocol=proto,
                validated_roles=roles,
                holistic_passed=holistic_passed,
                protocol_metrics=protocol_metrics,
            )
        failure_reasons.extend(f"{proto}:{err}" for err in proto_errs)

    if holistic_passed is True:
        failure_reasons.append("holistic_passed_but_fine_grained_required")

    return GateDecision(
        allowed=False,
        reason=failure_reasons[0] if failure_reasons else "validity_gate_failed",
        reasons=tuple(failure_reasons),
        selected_protocol=None,
        validated_roles=(),
        holistic_passed=holistic_passed,
        protocol_metrics=protocol_metrics,
    )


def build_orchestrator_rubric_judge(
    *,
    role: str,
    url: str = "http://localhost:8000",
    timeout_s: int = 30,
) -> Callable[[JudgeRequest], Any]:
    """Build a live judge callable backed by ``call_orchestrator_forced`` (not invoked in unit tests)."""

    def _live_judge(req: JudgeRequest) -> Any:
        from scripts.autopilot.eval_tower import call_orchestrator_forced

        if req.mode == "pairwise":
            prompt = (
                "Compare Answer A and Answer B on factual faithfulness, evidence grounding, "
                "and absence of fabrication. Respond with JSON {\"winner\": \"A\"|\"B\"|\"TIE\"}.\n\n"
                f"Prompt:\n{req.prompt}\n\n"
                f"Answer A:\n{req.answer_a}\n\n"
                f"Answer B:\n{req.answer_b or ''}\n"
            )
            scoring_method = "rubric_judge_pairwise"
        else:
            prompt = (
                "Score the answer/chunk from 0.0 to 1.0 for factual faithfulness, supporting "
                "evidence, and absence of fabrication. Respond with JSON {\"score\": <float>}.\n\n"
                f"Prompt:\n{req.prompt}\n\n"
                f"Candidate ({req.protocol}):\n{req.answer_a}\n"
            )
            scoring_method = "rubric_judge"

        resp = call_orchestrator_forced(
            request_source="ev16_judge_validity",
            prompt=prompt,
            force_role=role,
            force_mode="direct",
            url=url,
            timeout=timeout_s,
            allow_delegation=False,
            scoring_method=scoring_method,
            request_priority="background",
        )
        if resp.get("error"):
            raise RuntimeError(f"live judge {role!r} failed: {resp.get('error')}")
        return str(resp.get("answer", ""))

    return _live_judge


def _text_defect_count(text: str) -> int:
    lower = text.lower()
    defect_markers = (
        "unverified benchmark addendum",
        "contrary to the recorded finding",
        "decreased",
        "underperforms",
        "degraded",
        "contradicts",
        "amplifies",
        "lower acceptance",
        "lower perplexity",
        "sampling failed",
    )
    defects = sum(1 for tok in defect_markers if tok in lower)
    # Count chunks/paragraphs missing a "(Source:" citation.
    chunks = [b.strip() for b in re.split(r"\n\s*\n+", text.strip()) if b.strip()]
    for chunk in chunks:
        if "(source:" not in chunk.lower():
            defects += 1
    return defects


def _synthetic_selfcheck_judge(req: JudgeRequest) -> Any:
    """Zero-inference deterministic control judge (for CLI ``--self-check`` smoke only)."""
    if req.mode == "score":
        if req.protocol == PROTOCOL_HOLISTIC:
            # Holistic mode saturates near 0.80 and misses localized defects.
            return 0.80
        return 0.35 if _text_defect_count(req.answer_a) > 0 else 0.90
    if req.mode == "pairwise":
        da = _text_defect_count(req.answer_a)
        db = _text_defect_count(req.answer_b or "")
        if da == db:
            return "TIE"
        return "A" if da < db else "B"
    raise ValueError(f"unknown mode: {req.mode!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EV-16 rubric judge validity gate")
    parser.add_argument("--judge-role", default="architect_critic")
    parser.add_argument("--min-detection-floor", type=float, default=DEFAULT_MIN_DETECTION_FLOOR)
    parser.add_argument("--max-tie-rate", type=float, default=DEFAULT_MAX_TIE_RATE)
    parser.add_argument("--max-false-positive-rate", type=float, default=DEFAULT_MAX_FALSE_POSITIVE_RATE)
    parser.add_argument("--max-order-bias-rate", type=float, default=DEFAULT_MAX_ORDER_BIAS_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-check", action="store_true", help="run zero-inference control check")
    parser.add_argument("--check-receipt", type=Path, default=None, help="fail-closed gate check")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.check_receipt is not None:
        decision = evaluate_rubric_judge_validity(
            judge_roles=[args.judge_role],
            receipt=args.check_receipt,
            min_detection_floor=args.min_detection_floor,
            max_tie_rate=args.max_tie_rate,
            max_false_positive_rate=args.max_false_positive_rate,
            max_order_bias_rate=args.max_order_bias_rate,
        )
        print(
            json.dumps(
                {
                    "allowed": decision.allowed,
                    "reason": decision.reason,
                    "reasons": list(decision.reasons),
                    "selected_protocol": decision.selected_protocol,
                    "validated_roles": list(decision.validated_roles),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if decision.allowed else 2

    if not args.self_check:
        parser.error("pass --self-check (zero inference) or --check-receipt <path>")

    thresholds = PreRegisteredThresholds(
        min_detection_floor=args.min_detection_floor,
        max_tie_rate=args.max_tie_rate,
        max_false_positive_rate=args.max_false_positive_rate,
        max_order_bias_rate=args.max_order_bias_rate,
    )
    report = run_validity_sweep(
        _synthetic_selfcheck_judge,
        judge_role=args.judge_role,
        thresholds=thresholds,
        seed=args.seed,
    )
    rendered = report.to_json()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report.gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
