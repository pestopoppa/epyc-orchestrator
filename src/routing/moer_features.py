"""Prefill ingestion and paired shadow scoring for ROUTE-MOER-SHADOW-1."""

from __future__ import annotations

import logging
import re
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

N_LAYERS = 40
N_EXPERTS = 256
FEATURE_DIM = N_LAYERS * N_EXPERTS
ROLES = ("worker_fast", "frontdoor", "coder_escalation", "architect_general")
HASH_DIM = 1 << 14
_MISSING = object()
logger = logging.getLogger(__name__)


def extract_prefill_moer(context: Mapping) -> tuple[np.ndarray | None, str | None]:
    """Read `moer_prefill` from router context or its response `metadata`.

    The payload contains either `gate_logits` (layer, prefill token, expert)
    or `vector` (the flat layer-major Hellinger vector from the producer).
    """
    payload = context.get("moer_prefill", _MISSING)
    if payload is _MISSING and isinstance(metadata := context.get("metadata"), Mapping):
        payload = metadata.get("moer_prefill", _MISSING)
    if payload is _MISSING:
        return None, "missing_features"
    if not isinstance(payload, Mapping):
        return None, "malformed_features"
    fields = payload.keys() & {"vector", "gate_logits"}
    if len(fields) != 1:
        return None, "malformed_features"
    field = next(iter(fields))
    try:
        values = np.asarray(payload[field])
        if values.dtype.kind not in "iuf":
            return None, "malformed_features"
        with np.errstate(over="ignore"):
            values = values.astype(np.float32, copy=False)
    except (TypeError, ValueError, OverflowError):
        return None, "malformed_features"

    if field == "vector":
        if values.shape != (FEATURE_DIM,):
            return None, "invalid_feature_shape"
    elif (
        values.ndim != 3
        or values.shape[0] != N_LAYERS
        or values.shape[1] == 0
        or values.shape[2] != N_EXPERTS
    ):
        return None, "invalid_feature_shape"

    if not np.isfinite(values).all():
        return None, "nonfinite_features"
    if field == "vector":
        mass = np.square(values.reshape(N_LAYERS, N_EXPERTS), dtype=np.float64).sum(axis=1)
        if np.any(values < 0) or not np.allclose(mass, 1, atol=1e-5, rtol=0):
            return None, "invalid_feature_normalization"
        return values, None

    # EIR@ae2bf89d3: softmax per token, mean over the prefill span, then
    # sqrt with a 1e-12 probability floor, flattened by layer then expert.
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(values - values.max(axis=2, keepdims=True))
    weights /= weights.sum(axis=2, keepdims=True)
    return np.sqrt(weights.mean(axis=1).clip(min=1e-12)).reshape(-1), None


def _text_features(prompts: Sequence[str], idf: np.ndarray | None = None):
    features = np.zeros((len(prompts), HASH_DIM), dtype=np.float32)
    for row, prompt in zip(features, prompts, strict=True):
        words = re.findall(r"\w+", prompt.lower())
        for token in words + [f"{a} {b}" for a, b in pairwise(words)]:
            row[zlib.crc32(token.encode()) % HASH_DIM] += 1
    np.log1p(features, out=features)
    if idf is None:
        idf = (np.log((1 + len(prompts)) / (1 + (features > 0).sum(axis=0))) + 1).astype(np.float32)
    features *= idf
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)
    return features, idf


@dataclass(frozen=True)
class MoERShadowScorer:
    """The research text-only and text+MoER ridge heads fitted on matched rows."""

    idf: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    intercept: np.ndarray
    text_weights: np.ndarray
    stacked_text_weights: np.ndarray
    moer_weights: np.ndarray

    @classmethod
    def from_capture(cls, path: Path) -> MoERShadowScorer:
        """Fit once from the runner's moer_dm.npz, excluding validation rows."""
        with np.load(path, allow_pickle=False) as capture:
            train = capture["valid"] & ~capture["is_val"]
            prompts = capture["prompts"][train]
            labels = capture["y"][train]
            moer = capture["X"][train].astype(np.float32)
        if (
            moer.shape != (len(prompts), FEATURE_DIM)
            or not np.isfinite(moer).all()
            or labels.dtype.kind not in "iu"
            or set(labels.tolist()) != set(range(len(ROLES)))
        ):
            raise ValueError("invalid MoER training capture")
        text, idf = _text_features(prompts)
        mean = moer.mean(axis=0)
        scale = (moer.std(axis=0) + 1e-6) * np.float32(np.sqrt(FEATURE_DIM))
        moer = (moer - mean) / scale
        targets = np.eye(len(ROLES), dtype=np.float32)[labels]
        intercept = targets.mean(axis=0)
        kernel = text @ text.T
        kernel.flat[:: len(text) + 1] += 0.1
        text_dual = np.linalg.solve(kernel, targets - intercept)
        stacked_dual = np.linalg.solve(kernel + moer @ moer.T, targets - intercept)
        return cls(
            idf,
            mean,
            scale,
            intercept,
            text.T @ text_dual,
            text.T @ stacked_dual,
            moer.T @ stacked_dual,
        )

    def score(self, prompt: str, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        text = _text_features([prompt], self.idf)[0][0]
        moer = (vector - self.mean) / self.scale
        return (
            text @ self.text_weights + self.intercept,
            text @ self.stacked_text_weights + moer @ self.moer_weights + self.intercept,
        )


def compare_moer_shadow(
    context: Mapping, baseline_choice: str | None, scorer: MoERShadowScorer | None
) -> dict:
    """Compare one live primary role against the research shadow on the same prompt.

    score_delta is the change in ridge score for the shadow winner between the
    matched text-only and stacked heads. A skipped comparison has null results.
    """
    vector, reason = extract_prefill_moer(context)
    trace = {
        "baseline_choice": baseline_choice,
        "shadow_choice": None,
        "agreement": None,
        "score_delta": None,
        "moer_available": vector is not None,
        "fallback_reason": reason,
        "text_only_choice": None,
    }
    if vector is None:
        return trace
    if scorer is None:
        trace["fallback_reason"] = "scorer_unavailable"
        return trace
    prompt = context.get("objective")
    if not isinstance(prompt, str) or not prompt.strip():
        trace["fallback_reason"] = "missing_prompt"
        return trace
    try:
        text, shadow = scorer.score(prompt, vector)
        if not np.isfinite((text, shadow)).all():
            raise ValueError("nonfinite shadow scores")
        choice = int(shadow.argmax())
        trace.update(
            shadow_choice=ROLES[choice],
            agreement=ROLES[choice] == baseline_choice,
            score_delta=float(shadow[choice]) - float(text[choice]),
            text_only_choice=ROLES[int(text.argmax())],
        )
    except Exception:  # noqa: BLE001 - advisory scoring cannot interrupt routing
        logger.debug("MoER shadow scoring failed", exc_info=True)
        trace["fallback_reason"] = "scoring_failed"
    return trace
