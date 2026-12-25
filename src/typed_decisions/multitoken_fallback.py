"""Offline TD-1d.4 choice routing with explicit answer costs and score margins."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

from src.typed_decisions.native import (
    REASON_NATIVE_UNSUPPORTED_CANDIDATES,
    TokenizeFn,
    _bind_single_token_keys,
    _candidate_variants,
    _CandidateTokenizationError,
)
from src.typed_decisions.types import Question, QuestionKind

Classification = Literal["single_token_native", "multi_token_json_fallback"]
Path = Literal["native_single_token", "native_code_alias", "json_fallback"]
FallbackReason = Literal["multi_token_candidates", "alphabet_exhausted"]


@dataclass(frozen=True)
class NativeBinding:
    key: str
    label: str
    token_ids: tuple[int, ...]


NativeScorer = Callable[[Question, tuple[NativeBinding, ...]], Mapping[str, float]]
JsonFallback = Callable[[Question], str]


@dataclass(frozen=True)
class ChoiceReceipt:
    question_id: str
    value: str
    classification: Classification
    cost_estimate_tokens: int
    confidence: float | None
    path_used: Path
    fallback_reason: FallbackReason | None


@dataclass(frozen=True)
class MixedChoiceReceipt:
    total: int
    native_count: int
    alias_count: int
    json_fallback_count: int
    decisions: tuple[ChoiceReceipt, ...]


@dataclass(frozen=True)
class _Route:
    classification: Classification
    path: Path
    reason: FallbackReason | None
    cost: int
    bindings: tuple[NativeBinding, ...] = ()


def _route(question: Question, tokenize: Callable[[str], tuple[int, ...]]) -> _Route:
    bindings = tuple(
        NativeBinding(
            label,
            label,
            tuple(ids[0] for text in _candidate_variants(label) if len(ids := tokenize(text)) == 1),
        )
        for label in question.options
    )
    if all(binding.token_ids for binding in bindings):
        seen: set[int] = set()
        for binding in bindings:
            if seen.intersection(binding.token_ids):
                raise ValueError("native candidate token IDs collide")
            seen.update(binding.token_ids)
        return _Route("single_token_native", "native_single_token", None, 1, bindings)

    classification = "multi_token_json_fallback"
    try:
        aliases = _bind_single_token_keys(question, tokenize, not_single="multi-token candidates")
    except _CandidateTokenizationError as exc:
        if exc.reason != REASON_NATIVE_UNSUPPORTED_CANDIDATES:
            raise
        # Estimate the maximum compact JSON answer size across the closed set.
        cost = max(
            len(tokenize(json.dumps({"value": label}, separators=(",", ":"), ensure_ascii=False)))
            for label in question.options
        )
        return _Route(classification, "json_fallback", "alphabet_exhausted", cost)

    bindings = tuple(
        NativeBinding(str(alias.key), alias.label, alias.token_ids) for alias in aliases
    )
    return _Route(classification, "native_code_alias", "multi_token_candidates", 1, bindings)


def _score_distribution(
    labels: Sequence[str], probabilities: Mapping[str, float]
) -> tuple[str, float]:
    if not isinstance(probabilities, Mapping) or probabilities.keys() != set(labels):
        raise ValueError("probabilities must cover exactly the declared keys")
    weights = tuple(probabilities[label] for label in labels)
    if any(type(weight) not in (int, float) or not 0 <= weight <= 1 for weight in weights):
        raise ValueError("probabilities must be finite numbers in [0, 1]")
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("probabilities must sum to 1")
    ranked = sorted(labels, key=probabilities.__getitem__, reverse=True)
    return ranked[0], probabilities[ranked[0]] - probabilities[ranked[1]]


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return result


def _read_json(question: Question, raw: str) -> tuple[str, float | None]:
    payload = json.loads(raw, object_pairs_hook=_unique_pairs)
    if not isinstance(payload, dict) or set(payload) not in ({"value"}, {"value", "probabilities"}):
        raise ValueError("expected a JSON choice object with value and optional probabilities")
    value = payload["value"]
    if not isinstance(value, str) or value not in question.options:
        raise ValueError("JSON value is outside the declared choice set")
    if "probabilities" not in payload:
        return value, None
    winner, margin = _score_distribution(question.options, payload["probabilities"])
    if payload["probabilities"][value] != payload["probabilities"][winner]:
        raise ValueError("JSON value disagrees with the probability distribution")
    return value, margin


def evaluate_mixed_choice_batch(
    questions: Sequence[Question],
    *,
    tokenize_fn: TokenizeFn,
    native_scorer: NativeScorer,
    json_fallback: JsonFallback,
) -> MixedChoiceReceipt:
    """Route and score each question once, preserving catalogue order.

    The native callback receives the original question and the ordered key,
    label, and token-ID bindings. It returns a distribution over the keys.
    JSON returns compact {"value": "<label>"} with optional label probabilities.
    Confidence is the top-two probability margin, or None for value-only JSON.
    Cost estimates count answer tokens, excluding cues, prompts, and optional
    probability telemetry. Invalid inputs or callback failures raise ValueError
    with the question ID and produce no partial denominator receipt.
    """

    @cache
    def tokenize(text: str) -> tuple[int, ...]:
        ids = tokenize_fn(text)
        if (
            not isinstance(ids, Sequence)
            or isinstance(ids, (str, bytes, bytearray))
            or not ids
            or any(type(token) is not int or token < 0 for token in ids)
        ):
            raise ValueError(f"tokenizer returned invalid IDs for {text!r}")
        return tuple(ids)

    routes: list[tuple[Question, _Route]] = []
    seen: set[str] = set()
    for question in questions:
        try:
            if question.kind is not QuestionKind.CHOICE:
                raise ValueError("expected a choice question")
            if not isinstance(question.id, str) or not question.id.strip() or question.id in seen:
                raise ValueError("expected a unique, nonblank question ID")
            if any(not isinstance(label, str) or not label.strip() for label in question.options):
                raise ValueError("expected nonblank choice labels")
            seen.add(question.id)
            routes.append((question, _route(question, tokenize)))
        except Exception as exc:
            raise ValueError(f"question {question.id!r} routing failed: {exc}") from exc

    decisions: list[ChoiceReceipt] = []
    for question, route in routes:
        try:
            if route.path == "json_fallback":
                value, confidence = _read_json(question, json_fallback(question))
            else:
                labels_by_key = {binding.key: binding.label for binding in route.bindings}
                key, confidence = _score_distribution(
                    tuple(labels_by_key), native_scorer(question, route.bindings)
                )
                value = labels_by_key[key]
        except Exception as exc:
            raise ValueError(
                f"question {question.id!r} {route.path} scoring failed: {exc}"
            ) from exc
        decisions.append(
            ChoiceReceipt(
                question.id,
                value,
                route.classification,
                route.cost,
                confidence,
                route.path,
                route.reason,
            )
        )
    paths = Counter(decision.path_used for decision in decisions)
    return MixedChoiceReceipt(
        len(routes),
        paths["native_single_token"],
        paths["native_code_alias"],
        paths["json_fallback"],
        tuple(decisions),
    )
