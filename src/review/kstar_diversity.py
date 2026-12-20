"""Offline effective-channel and trace diagnostics."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re
from typing import Any, Sequence

import numpy as np

SCALING_NOTE = "17.2x/4.4x and ~45% belong to arXiv:2512.08296, not MAST"


@dataclass(frozen=True)
class KStarResult:
    kstar: float
    entropy: float
    n_samples: int
    n_effective_dims: int
    eigenvalues: tuple[float, ...]


def compute_kstar(
    embeddings: Sequence[Sequence[float]] | np.ndarray, *, eps: float = 1e-12
) -> KStarResult:
    """Return the exponential spectral entropy of the centered covariance."""
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    arr = np.asarray(embeddings, dtype=float)
    if arr.ndim == 1 and arr.size == 0:
        arr = arr.reshape(0, 0)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("embeddings must be a finite two-dimensional array")
    n, d = arr.shape
    if n < 2:
        return KStarResult(1.0, 0.0, n, 0, ())
    s = np.linalg.svd(arr - arr.mean(axis=0), full_matrices=False, compute_uv=False)
    eig = s**2 / max(1, n - 1)
    pos = eig[eig > eps]
    if not pos.size or pos.sum() <= eps:
        return KStarResult(1.0, 0.0, n, 0, ())
    p = pos / pos.sum()
    entropy = -float(np.sum(p * np.log(p)))
    return KStarResult(
        max(1.0, min(float(min(n, d)), math.exp(entropy))),
        entropy,
        n,
        len(pos),
        tuple(map(float, pos)),
    )


def condition_on_single_agent_baseline(
    panel_accuracy: float, single_agent_accuracy: float, *, benchmark_tag: str = "v2.2.3+"
) -> dict[str, Any]:
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (panel_accuracy, single_agent_accuracy)):
        raise ValueError("accuracies must be finite proportions in [0, 1]")
    return {
        "panel_accuracy": panel_accuracy,
        "single_agent_accuracy": single_agent_accuracy,
        "delta_pp": 100.0 * (panel_accuracy - single_agent_accuracy),
        "high_baseline_regime": single_agent_accuracy >= 0.45,
        "repro_tag_valid": benchmark_tag,
        "scaling_note": SCALING_NOTE,
    }


def check_mast_failure_modes(
    turns: Sequence[dict[str, Any]], *, final_answer: str = ""
) -> dict[str, Any]:
    """Flag trace patterns heuristically; absence of a flag is not proof of success."""
    texts = [str(t.get("content") or t.get("text") or t.get("output") or "") for t in turns]
    normalized = [" ".join(t.lower().split()) for t in texts]
    repeats = sum(
        bool(a and b and SequenceMatcher(None, a, b).ratio() >= 0.95)
        for a, b in zip(normalized, normalized[1:])
    )
    calls = [t.get("tool_call") or t.get("tool_calls") for t in turns]
    repeats += sum(bool(a and b and a == b) for a, b in zip(calls, calls[1:]))
    combined = "\n".join(texts + [final_answer])
    open_think = len(re.findall(r"<think\b[^>]*>", combined, re.I)) > len(
        re.findall(r"</think\s*>", combined, re.I)
    )
    open_fence = combined.count("```") % 2 == 1
    maxed = any(
        t.get("max_turns_reached") or t.get("termination_reason") in ("max_turns", "max_steps")
        for t in turns
    )
    explicit_failure = bool(re.search(r"\[(?:FAILED|ERROR):", combined, re.I))
    termination_count = sum(
        (open_think, open_fence, bool(maxed and not final_answer.strip()), explicit_failure)
    )
    verification = re.compile(
        r"\b(?:verif(?:y|ied|ication)|check(?:ed|ing)?|tests?|pytest|assert|proof)\b", re.I
    )
    work = re.compile(r"```|\b(?:code|python|implement|equation|calculate|solve|derive)\b", re.I)
    failure = re.compile(r"\b(?:fail(?:ed|ure|ing)?|error|incorrect)\b", re.I)
    success = re.compile(r"\b(?:pass(?:ed|ing)?|success(?:ful|fully)?|correct|works)\b", re.I)
    verify_indices = [i for i, t in enumerate(texts) if verification.search(t)]
    partial = any(
        re.search(
            r"\b(?:partial|skipped|not (?:checked|verified|run)|todo|pending)\b", texts[i], re.I
        )
        for i in verify_indices
    )
    incomplete = (
        len(turns) >= 2 and any(work.search(t) for t in texts) and (not verify_indices or partial)
    )
    last_failure = max(
        (
            i
            for i, t in enumerate(texts)
            if failure.search(t)
            and (verification.search(t) or str(turns[i].get("role", "")).lower() == "tool")
        ),
        default=-1,
    )
    revised = last_failure >= 0 and any(
        verification.search(t) and success.search(t) and not failure.search(t)
        for t in texts[last_failure + 1 :]
    )
    contradiction = last_failure >= 0 and not revised and bool(success.search(final_answer))
    counts = {
        "FM-1.3": repeats,
        "FM-1.5": termination_count,
        "FM-3.2": int(incomplete),
        "FM-3.3": int(contradiction),
    }
    return {
        "flags": {key: bool(value) for key, value in counts.items()},
        "counts": counts,
        "mast_source": "intake-1110",
        "scaling_note": SCALING_NOTE,
    }


def compare_panel_diversity(
    qwen_only_embeddings: Sequence[Sequence[float]] | np.ndarray,
    cross_family_embeddings: Sequence[Sequence[float]] | np.ndarray,
    *,
    qwen_only_error_catch: float,
    cross_family_error_catch: float,
    single_agent_baseline: float,
) -> dict[str, Any]:
    from dataclasses import asdict

    qwen = compute_kstar(qwen_only_embeddings)
    cross = compute_kstar(cross_family_embeddings)
    baseline = condition_on_single_agent_baseline(cross_family_error_catch, single_agent_baseline)
    condition_on_single_agent_baseline(qwen_only_error_catch, single_agent_baseline)
    return {
        "qwen_only": asdict(qwen),
        "cross_family": asdict(cross),
        "delta_kstar": cross.kstar - qwen.kstar,
        "delta_error_catch_pp": 100.0 * (cross_family_error_catch - qwen_only_error_catch),
        "baseline_conditioning": baseline,
    }
