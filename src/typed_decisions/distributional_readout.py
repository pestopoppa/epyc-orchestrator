"""Pure distributional readouts from the paper's Table 3.

Formulas are a clean-room transcription of Wang, Zhang, and Choi,
"Improving LLM-as-a-Judge Inference with the Judgment Distribution," arXiv:
2503.03064v2, Table 3 and Appendix B.1 (CC BY 4.0):
https://arxiv.org/html/2503.03064v2

Inputs are NumPy probability arrays over the ordered score support 1..K,
along the last dimension. This module is a math instrument only; it performs
no model readout, prompt handling, aggregation, or judge integration.

The paper leaves exact ties in mode and rounded-mean nearest-score selection
unspecified. These functions refuse such rows instead of silently selecting
one of the tied scores. Quantiles use the conventional left inverse
inf{x: F(x) >= q}; within the bounded floating-point simplex tolerance, the
inverse CDF closes at the final supported score without normalizing or
mutating the supplied probabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

_SUPPORTED_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_MAX_SUM_ABS_TOLERANCE = 1e-6
_MIN_SUM_ABS_TOLERANCE = 1e-12

REASONING_TOKENS: frozenset[str] = frozenset(
    {
        "<think>",
        "</think>",
        "<|thought|>",
        "<|/thought|>",
        "<thought>",
        "</thought>",
        "<|begin_of_thought|>",
        "<|end_of_thought|>",
        "<|thinking|>",
        "<|/thinking|>",
        "<thinking>",
        "</thinking>",
        "<reasoning>",
        "</reasoning>",
        "<|channel|>thought",
        "<|startofthought|>",
        "<|endofthought|>",
    }
)
_REASONING_TOKEN_RE = re.compile(
    r"<\s*\|?\s*/?\s*(?:think(?:ing)?|thought|reasoning|"
    r"begin_of_thought|end_of_thought|startofthought|endofthought)\s*\|?\s*>"
    r"|<\|channel\|>\s*thought",
    re.IGNORECASE,
)
_OPEN_CLOSE_REASONING_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"<\s*think\s*>", re.IGNORECASE), re.compile(r"<\s*/\s*think\s*>", re.IGNORECASE)),
    (
        re.compile(r"<\s*\|?\s*thought\s*\|?\s*>", re.IGNORECASE),
        re.compile(r"<\s*\|?\s*/\s*thought\s*\|?\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*\|?\s*thinking\s*\|?\s*>", re.IGNORECASE),
        re.compile(r"<\s*\|?\s*/\s*thinking\s*\|?\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*reasoning\s*>", re.IGNORECASE),
        re.compile(r"<\s*/\s*reasoning\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\|begin_of_thought\|>", re.IGNORECASE),
        re.compile(r"<\|end_of_thought\|>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\|startofthought\|>", re.IGNORECASE),
        re.compile(r"<\|endofthought\|>", re.IGNORECASE),
    ),
)
_CHAT_TEMPLATE_GENERATION_RE = re.compile(
    r"(?:<\|im_start\|>\s*assistant\b|<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>|"
    r"<start_of_turn>\s*model\b|\[/INST\]|<\|assistant\|>)",
    re.IGNORECASE,
)
_DISALLOWED_TEMPLATE_MODES: frozenset[str] = frozenset(
    {"generation", "chat", "conversational", "chat_generation"}
)
_SCORE_TEMPLATE_MODES: frozenset[str] = frozenset(
    {"direct", "completion", "score", "systemone"}
)


class ScorePositionError(ValueError):
    """Base error for EV-15c score-position and template-alignment failures."""


class ReasoningTokenAtScorePositionError(ScorePositionError):
    """Raised when a thinking/reasoning or non-score token occupies score position 0."""


class GenerationTemplateMisalignmentError(ScorePositionError):
    """Raised when a generation-oriented chat template misaligns the score position."""


@dataclass(frozen=True)
class ScorePositionValidationResult:
    """Validated metadata confirming score tokens occupy the expected readout position."""

    valid: bool
    position: int
    observed_token: str | None
    observed_token_id: int | None
    retained_score_mass: float | None
    template_mode: str | None
    prompt_suffix_verified: bool


def is_reasoning_token(token: str) -> bool:
    """Return True when ``token`` looks like a model reasoning/thinking delimiter."""
    if not isinstance(token, str):
        raise TypeError("token must be a string")
    stripped = token.strip()
    if not stripped:
        return False
    if stripped.lower() in REASONING_TOKENS:
        return True
    return _REASONING_TOKEN_RE.search(stripped) is not None


def _has_open_reasoning_block(text: str) -> bool:
    """Detect unclosed reasoning tags (allows closed empty ``<think>\\n\\n</think>`` blocks)."""
    for open_re, close_re in _OPEN_CLOSE_REASONING_PAIRS:
        opens = list(open_re.finditer(text))
        if not opens:
            continue
        closes = list(close_re.finditer(text))
        if len(opens) > len(closes):
            return True
        if closes and opens[-1].start() > closes[-1].start():
            return True
    if re.search(r"<\|channel\|>\s*thought\b", text, re.IGNORECASE) and not re.search(
        r"<\|channel\|>\s*(?:final|answer|score)\b", text, re.IGNORECASE
    ):
        return True
    return False


def _entry_prob(entry: Mapping[str, Any], index: int) -> float | None:
    has_prob = "prob" in entry
    has_logprob = "logprob" in entry
    if has_prob and has_logprob:
        raise ScorePositionError(f"top_logprobs[{index}] cannot specify both prob and logprob")
    if has_prob:
        raw = entry["prob"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"top_logprobs[{index}].prob must be numeric")
        prob = float(raw)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ScorePositionError(f"top_logprobs[{index}].prob must be finite in [0, 1]")
        return prob
    if has_logprob:
        raw = entry["logprob"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"top_logprobs[{index}].logprob must be numeric")
        lp = float(raw)
        if not math.isfinite(lp) or lp > 0.0:
            raise ScorePositionError(f"top_logprobs[{index}].logprob must be finite and <= 0")
        return math.exp(lp)
    return None


def validate_score_position(
    *,
    position: int = 0,
    expected_position: int | None = None,
    observed_token: str | None = None,
    observed_token_id: int | None = None,
    reasoning_token_ids: Sequence[int] | None = None,
    top_logprobs: Sequence[Mapping[str, Any]] | None = None,
    expected_score_tokens: Sequence[str] | None = None,
    expected_score_token_ids: Sequence[int] | None = None,
    min_score_mass: float = 0.0,
    prompt: str | None = None,
    assistant_prefix: str | None = None,
    expected_prompt_suffix: str | None = None,
    template_mode: str | None = None,
    chat_template_applied: bool | None = None,
    enable_thinking: bool | None = None,
    allow_chat_template: bool = False,
) -> ScorePositionValidationResult:
    """Fail loudly on EV-15c thinking-token or chat-template score-position drift.

    Guards two silent failure modes documented in intake-1170:
    1. A thinking model emitting a reasoning token (e.g. ``<think>``, ``<|thought|>``)
       or non-score token at position 0 instead of the expected score distribution.
    2. A generation-oriented chat template (unaligned assistant prefix, active
       thinking mode, or missing score prompt suffix) shifting the score position.
    """
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ScorePositionError("position must be a non-negative integer")
    if expected_position is not None:
        if (
            isinstance(expected_position, bool)
            or not isinstance(expected_position, int)
            or expected_position < 0
        ):
            raise ScorePositionError("expected_position must be a non-negative integer")
        if position != expected_position:
            raise ScorePositionError(
                f"score readout position mismatch: expected {expected_position}, got {position}"
            )
    elif position != 0:
        raise ScorePositionError(f"score readout requires position 0, got {position}")

    if (
        observed_token is None
        and observed_token_id is None
        and top_logprobs is None
        and prompt is None
        and assistant_prefix is None
        and template_mode is None
        and chat_template_applied is None
        and enable_thinking is None
    ):
        raise ScorePositionError(
            "explicit score-position or template alignment evidence is required"
        )

    if isinstance(min_score_mass, bool) or not isinstance(min_score_mass, (int, float)):
        raise TypeError("min_score_mass must be numeric and not bool")
    floor = float(min_score_mass)
    if not math.isfinite(floor) or floor < 0.0 or floor > 1.0:
        raise ValueError("min_score_mass must be finite and in [0, 1]")

    # Guard 2: Generation-oriented chat template / prefix / suffix alignment.
    if enable_thinking is True:
        raise GenerationTemplateMisalignmentError(
            "enable_thinking=True shifts score readout off position 0; pin enable_thinking=False"
        )

    normalized_mode: str | None = None
    if template_mode is not None:
        if not isinstance(template_mode, str) or not template_mode.strip():
            raise GenerationTemplateMisalignmentError("template_mode must be a nonempty string")
        normalized_mode = template_mode.strip().lower()
        if (
            normalized_mode in _DISALLOWED_TEMPLATE_MODES
            or normalized_mode not in _SCORE_TEMPLATE_MODES
        ):
            raise GenerationTemplateMisalignmentError(
                f"generation-oriented or unsupported template_mode={template_mode!r}; "
                f"expected one of {sorted(_SCORE_TEMPLATE_MODES)}"
            )

    if chat_template_applied is True and not allow_chat_template and normalized_mode != "systemone":
        raise GenerationTemplateMisalignmentError(
            "generation-oriented chat template applied; disable chat template or use systemone"
        )

    if assistant_prefix is not None:
        if not isinstance(assistant_prefix, str):
            raise TypeError("assistant_prefix must be a string")
        if _has_open_reasoning_block(assistant_prefix):
            raise GenerationTemplateMisalignmentError(
                "assistant_prefix ends with an unclosed reasoning block"
            )

    prompt_suffix_verified = False
    if prompt is not None:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if _has_open_reasoning_block(prompt):
            raise GenerationTemplateMisalignmentError(
                "prompt ends with an unclosed reasoning block before score readout"
            )
        if (
            not allow_chat_template
            and normalized_mode != "systemone"
            and _CHAT_TEMPLATE_GENERATION_RE.search(prompt)
        ):
            raise GenerationTemplateMisalignmentError(
                "generation-oriented chat template markers detected in prompt"
            )

    if expected_prompt_suffix is not None:
        if not isinstance(expected_prompt_suffix, str) or not expected_prompt_suffix:
            raise ValueError("expected_prompt_suffix must be a nonempty string")
        if prompt is None:
            raise GenerationTemplateMisalignmentError(
                "prompt is required when expected_prompt_suffix is specified"
            )
        if not prompt.endswith(expected_prompt_suffix):
            raise GenerationTemplateMisalignmentError(
                f"prompt is missing expected score suffix {expected_prompt_suffix!r}"
            )
        prompt_suffix_verified = True

    # Guard 1: Reasoning / non-score token at position 0.
    reasoning_ids: set[int] = set()
    if reasoning_token_ids is not None:
        if isinstance(reasoning_token_ids, (str, bytes)) or not isinstance(
            reasoning_token_ids, Sequence
        ):
            raise TypeError("reasoning_token_ids must be a sequence of integer token IDs")
        for tid in reasoning_token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise ScorePositionError("reasoning_token_ids must contain non-negative integers")
            reasoning_ids.add(tid)

    expected_token_set: set[str] | None = None
    if expected_score_tokens is not None:
        if isinstance(expected_score_tokens, (str, bytes)) or not isinstance(
            expected_score_tokens, Sequence
        ):
            raise TypeError("expected_score_tokens must be a sequence of token strings")
        expected_token_set = {str(t) for t in expected_score_tokens}
        if not expected_token_set:
            raise ValueError("expected_score_tokens must be nonempty")

    expected_id_set: set[int] | None = None
    if expected_score_token_ids is not None:
        if isinstance(expected_score_token_ids, (str, bytes)) or not isinstance(
            expected_score_token_ids, Sequence
        ):
            raise TypeError("expected_score_token_ids must be a sequence of integer token IDs")
        expected_id_set = set()
        for tid in expected_score_token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise ScorePositionError(
                    "expected_score_token_ids must contain non-negative integers"
                )
            expected_id_set.add(tid)
        if not expected_id_set:
            raise ValueError("expected_score_token_ids must be nonempty")

    if observed_token is not None:
        if not isinstance(observed_token, str):
            raise TypeError("observed_token must be a string")
        if is_reasoning_token(observed_token):
            raise ReasoningTokenAtScorePositionError(
                f"reasoning token {observed_token!r} emitted at position {position} "
                "instead of a score token"
            )
        if expected_token_set is not None and observed_token not in expected_token_set:
            raise ReasoningTokenAtScorePositionError(
                f"unexpected non-score token {observed_token!r} at position {position}"
            )

    if observed_token_id is not None:
        if (
            isinstance(observed_token_id, bool)
            or not isinstance(observed_token_id, int)
            or observed_token_id < 0
        ):
            raise ScorePositionError("observed_token_id must be a non-negative integer")
        if observed_token_id in reasoning_ids:
            raise ReasoningTokenAtScorePositionError(
                f"reasoning token ID {observed_token_id} emitted at position {position}"
            )
        if expected_id_set is not None and observed_token_id not in expected_id_set:
            raise ReasoningTokenAtScorePositionError(
                f"unexpected non-score token ID {observed_token_id} at position {position}"
            )

    retained_mass: float | None = None
    top_token_out = observed_token
    top_id_out = observed_token_id
    if top_logprobs is not None:
        if isinstance(top_logprobs, (str, bytes)) or not isinstance(top_logprobs, Sequence):
            raise TypeError("top_logprobs must be a sequence of mappings")
        if not top_logprobs:
            raise ReasoningTokenAtScorePositionError(
                f"empty top_logprobs at score readout position {position}"
            )

        parsed_entries: list[tuple[str | None, int | None, float | None]] = []
        for index, entry in enumerate(top_logprobs):
            if not isinstance(entry, Mapping):
                raise TypeError(f"top_logprobs[{index}] must be a mapping")
            raw_tok = entry.get("token", entry.get("text"))
            tok = str(raw_tok) if raw_tok is not None else None
            raw_id = entry.get("id")
            if raw_id is not None and (
                isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0
            ):
                raise ScorePositionError(f"top_logprobs[{index}].id must be a non-negative integer")
            prob = _entry_prob(entry, index)
            parsed_entries.append((tok, raw_id, prob))

        if all(prob is not None for _, _, prob in parsed_entries):
            top_tok, top_id, _ = max(parsed_entries, key=lambda item: item[2] or 0.0)
        else:
            top_tok, top_id, _ = parsed_entries[0]

        if top_token_out is None:
            top_token_out = top_tok
        if top_id_out is None:
            top_id_out = top_id

        if top_tok is not None and is_reasoning_token(top_tok):
            raise ReasoningTokenAtScorePositionError(
                f"top token {top_tok!r} at position {position} is a reasoning token"
            )
        if top_id is not None and top_id in reasoning_ids:
            raise ReasoningTokenAtScorePositionError(
                f"top token ID {top_id} at position {position} is a reasoning token"
            )

        if expected_token_set is not None or expected_id_set is not None:
            matched_probs: list[float] = []
            any_matched = False
            for tok, tid, prob in parsed_entries:
                tok_match = expected_token_set is not None and tok in expected_token_set
                id_match = expected_id_set is not None and tid in expected_id_set
                if tok_match or id_match:
                    any_matched = True
                    if prob is not None:
                        matched_probs.append(prob)
            if not any_matched:
                raise ReasoningTokenAtScorePositionError(
                    f"no expected score tokens found in top_logprobs at position {position}"
                )
            if matched_probs:
                retained_mass = math.fsum(matched_probs)
                if retained_mass <= 0.0:
                    raise ReasoningTokenAtScorePositionError(
                        f"zero expected score-token mass at position {position}"
                    )
                if retained_mass < floor:
                    raise ReasoningTokenAtScorePositionError(
                        f"retained score-token mass {retained_mass:.6f} below floor {floor:.6f} "
                        f"at position {position}"
                    )

    return ScorePositionValidationResult(
        valid=True,
        position=position,
        observed_token=top_token_out,
        observed_token_id=top_id_out,
        retained_score_mass=retained_mass,
        template_mode=normalized_mode,
        prompt_suffix_verified=prompt_suffix_verified,
    )


def assert_score_readout_position(**kwargs: Any) -> ScorePositionValidationResult:
    """Assert EV-15c score-position and template alignment; fail loudly on drift."""
    return validate_score_position(**kwargs)


def _validate_probabilities(p1: np.ndarray, p2: np.ndarray) -> int:
    if not isinstance(p1, np.ndarray) or not isinstance(p2, np.ndarray):
        raise TypeError("p1 and p2 must be NumPy arrays")
    if p1.ndim < 1 or p2.ndim < 1:
        raise ValueError("probability arrays must have a score axis")
    if p1.shape != p2.shape:
        raise ValueError("p1 and p2 must have identical shapes")
    if p1.dtype != p2.dtype:
        raise ValueError("p1 and p2 must have the same dtype")
    if p1.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("only float32 and float64 probabilities are supported")

    k = p1.shape[-1]
    if k < 1:
        raise ValueError("the score axis must contain at least one option")

    for name, probabilities in (("p1", p1), ("p2", p2)):
        if not bool(np.isfinite(probabilities).all()):
            raise ValueError(f"{name} must contain only finite probabilities")
        if bool(((probabilities < 0.0) | (probabilities > 1.0)).any()):
            raise ValueError(f"{name} probabilities must be in [0, 1]")
        sums = probabilities.sum(axis=-1)
        eps = np.finfo(probabilities.dtype).eps
        tolerance = min(_MAX_SUM_ABS_TOLERANCE, max(_MIN_SUM_ABS_TOLERANCE, 10.0 * eps * k))
        if bool((np.abs(sums - 1.0) > tolerance).any()):
            raise ValueError(f"each {name} row must sum to one (tolerance={tolerance:g})")
    return k


def _scores(probabilities: np.ndarray) -> np.ndarray:
    return np.arange(1, probabilities.shape[-1] + 1, dtype=probabilities.dtype)


def _mean_on_supports(
    p1: np.ndarray,
    p2: np.ndarray,
    scores1: np.ndarray,
    scores2: np.ndarray,
) -> np.ndarray:
    """Mean comparison with independent distributions on possibly shifted supports."""
    mean1 = (p1 * scores1).sum(axis=-1)
    mean2 = (p2 * scores2).sum(axis=-1)
    expected_difference = mean1 - mean2

    difference = scores1[..., :, None] - scores2[..., None, :]
    joint = p1[..., :, None] * p2[..., None, :]
    expected_absolute_difference = (joint * np.abs(difference)).sum(axis=(-1, -2))

    variance1 = (p1 * np.square(scores1 - mean1[..., None])).sum(axis=-1)
    variance2 = (p2 * np.square(scores2 - mean2[..., None])).sum(axis=-1)
    standard_deviation_difference = np.sqrt(np.maximum(variance1 + variance2, 0.0))
    denominator = expected_absolute_difference + standard_deviation_difference
    nonzero = denominator != 0
    safe_denominator = np.where(nonzero, denominator, np.ones_like(denominator))
    quotient = expected_difference / safe_denominator
    return np.where(nonzero, quotient, np.zeros_like(quotient))


def mode(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Return sign(argmax score of p1 − argmax score of p2); refuse tied modes."""
    k = _validate_probabilities(p1, p2)
    maxima1 = p1 == p1.max(axis=-1, keepdims=True)
    maxima2 = p2 == p2.max(axis=-1, keepdims=True)
    if bool((maxima1.sum(axis=-1) != 1).any()) or bool((maxima2.sum(axis=-1) != 1).any()):
        raise ValueError("mode is undefined by the paper for a distribution with tied maxima")
    indices = np.arange(k)
    index1 = (maxima1 * indices).sum(axis=-1)
    index2 = (maxima2 * indices).sum(axis=-1)
    return np.sign((index1 - index2).astype(dtype=p1.dtype, copy=False))


def mean(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 mean comparator, with independent score draws."""
    _validate_probabilities(p1, p2)
    scores = _scores(p1)
    return _mean_on_supports(p1, p2, scores, scores)


def rounded_mean(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Compare each expected score's nearest support value; refuse half-way ties."""
    _validate_probabilities(p1, p2)
    scores = _scores(p1)
    means = ((p1 * scores).sum(axis=-1), (p2 * scores).sum(axis=-1))
    rounded = []
    for distribution_mean in means:
        distances = np.abs(distribution_mean[..., None] - scores)
        minimum = distances.min(axis=-1, keepdims=True)
        nearest = distances == minimum
        if bool((nearest.sum(axis=-1) != 1).any()):
            raise ValueError(
                "rounded mean is undefined by the paper for an exact nearest-score tie"
            )
        rounded.append((nearest * np.arange(1, scores.size + 1)).sum(axis=-1))
    difference = (rounded[0] - rounded[1]).astype(dtype=p1.dtype, copy=False)
    return np.sign(difference)


def _quantile_indices(probabilities: np.ndarray, q: float) -> np.ndarray:
    cumulative = probabilities.cumsum(axis=-1)
    # Count cumulative values strictly below q: this is the left inverse
    # inf{x : F(x) >= q}. Clamp only the tolerated floating-point simplex tail.
    indices = (cumulative < q).sum(axis=-1)
    return np.minimum(indices, probabilities.shape[-1] - 1)


def median(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Compare left-inverse 0.5 quantiles."""
    _validate_probabilities(p1, p2)
    q1 = _quantile_indices(p1, 0.5)
    q2 = _quantile_indices(p2, 0.5)
    return np.sign((q1 - q2).astype(dtype=p1.dtype, copy=False))


def first_percentile(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Compare left-inverse 0.01 quantiles."""
    _validate_probabilities(p1, p2)
    q1 = _quantile_indices(p1, 0.01)
    q2 = _quantile_indices(p2, 0.01)
    return np.sign((q1 - q2).astype(dtype=p1.dtype, copy=False))


def risk_averse_mean(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Shift each score support by lower semideviation, then recompute mean."""
    _validate_probabilities(p1, p2)
    scores = _scores(p1)
    means1 = (p1 * scores).sum(axis=-1)
    means2 = (p2 * scores).sum(axis=-1)
    lower1 = np.sqrt((p1 * np.square(np.maximum(means1[..., None] - scores, 0.0))).sum(axis=-1))
    lower2 = np.sqrt((p2 * np.square(np.maximum(means2[..., None] - scores, 0.0))).sum(axis=-1))
    shifted1 = scores - lower1[..., None]
    shifted2 = scores - lower2[..., None]
    # RAM is Table-3 mean applied to the shifted supports. Thus its E|D|
    # denominator is recomputed after shifting, not reused from raw scores.
    return _mean_on_supports(p1, p2, shifted1, shifted2)


def quantile_integral(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Integrate sign differences of left-inverse quantiles over [0, 1]."""
    k = _validate_probabilities(p1, p2)
    original_shape = p1.shape[:-1]
    flat1 = p1.reshape(-1, k)
    flat2 = p2.reshape(-1, k)
    if flat1.shape[0] == 0:
        return np.empty(original_shape, dtype=p1.dtype)

    cdf1 = np.clip(flat1.cumsum(axis=-1), 0.0, 1.0)
    cdf2 = np.clip(flat2.cumsum(axis=-1), 0.0, 1.0)
    results = np.empty((flat1.shape[0],), dtype=p1.dtype)
    for row in range(flat1.shape[0]):
        breakpoints = np.sort(np.concatenate(([0.0], cdf1[row], cdf2[row], [1.0])))
        lower = breakpoints[:-1]
        upper = breakpoints[1:]
        widths = upper - lower
        midpoints = (lower + upper) * 0.5
        index1 = np.minimum(np.searchsorted(cdf1[row], midpoints, side="left"), k - 1)
        index2 = np.minimum(np.searchsorted(cdf2[row], midpoints, side="left"), k - 1)
        signed = np.sign((index1 - index2).astype(dtype=p1.dtype, copy=False))
        results[row] = (widths * signed).sum(dtype=p1.dtype)
    return results.reshape(original_shape)


def probability_of_superiority(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Return P(X1 > X2) − P(X1 < X2) for independent score draws."""
    _validate_probabilities(p1, p2)
    below = np.concatenate((np.zeros_like(p2[..., :1]), p2.cumsum(axis=-1)[..., :-1]), axis=-1)
    reverse_cumulative = p2[..., ::-1].cumsum(axis=-1)[..., ::-1]
    above = np.concatenate((reverse_cumulative[..., 1:], np.zeros_like(p2[..., :1])), axis=-1)
    wins = (p1 * below).sum(axis=-1)
    losses = (p1 * above).sum(axis=-1)
    return wins - losses


_READOUT_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "mode": mode,
    "mean": mean,
    "rounded_mean": rounded_mean,
    "median": median,
    "first_percentile": first_percentile,
    "risk_averse_mean": risk_averse_mean,
    "quantile_integral": quantile_integral,
    "probability_of_superiority": probability_of_superiority,
}


def readout_with_score_position_guard(
    method: str | Callable[[np.ndarray, np.ndarray], np.ndarray],
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    position_left: Mapping[str, Any],
    position_right: Mapping[str, Any],
) -> np.ndarray:
    """Validate EV-15c score positions on both distributions before running a Table-3 readout."""
    if isinstance(method, str):
        if method not in _READOUT_FUNCTIONS:
            raise ValueError(f"unknown readout method: {method!r}")
        fn = _READOUT_FUNCTIONS[method]
    elif callable(method):
        fn = method
    else:
        raise TypeError("method must be a readout name or callable")

    if not isinstance(position_left, Mapping) or not isinstance(position_right, Mapping):
        raise TypeError("position_left and position_right must be mappings")

    assert_score_readout_position(**dict(position_left))
    assert_score_readout_position(**dict(position_right))
    return fn(p1, p2)
