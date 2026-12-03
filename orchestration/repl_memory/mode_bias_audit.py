"""MemT eval_v2.py-derived dswap/dzero (warn_mode_bias) specificity audit for MemRL.

Adopts the memory-specificity control from ``kabedayo/memt`` (``memtv2/eval_v2.py``
lines 292-353) into MemRL offline evaluation suites:

* ``dzero = live_acc - empty_acc`` measures improvement over zero-state / no-memory
  prior (stop-on-futility gate when ``dzero < 0.30``, i.e. ``< +30 pp``).
* ``dswap = live_acc - swapped_acc`` measures improvement over partner/swapped
  memories (catches mode/template bias where any non-empty memory elicits the
  same answer).
* ``warn_mode_bias = (dzero < 0.30 or dswap < 0.15)`` (plus optional per-item NLL
  ratio check ``mz > 0.5 and ms / mz < 0.15`` when log-likelihoods are provided).
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.classifiers.subdecision_taxonomy import derive_sub_decision

from .episodic_store import EpisodicStore
from .memory_record import build_memory_record
from .q_scorer import ScoringConfig
from .retriever import RetrievalConfig, TwoPhaseRetriever

DEFAULT_MIN_DZERO = 0.30
DEFAULT_MIN_DSWAP = 0.15
DEFAULT_MIN_NLL_DZERO = 0.50
DEFAULT_MIN_NLL_RATIO = 0.15
DEFAULT_MAX_NLL_BIAS_RATE = 0.50


def memrl_dswap_bias_audit_enabled() -> bool:
    """Return True iff ``features().memrl_dswap_bias_audit`` is enabled (default off)."""
    try:
        from src.features import features as _get_features

        return bool(_get_features().memrl_dswap_bias_audit)
    except Exception:  # noqa: BLE001 - fail closed when off or outside src context
        return False


@dataclass(frozen=True)
class ModeBiasThresholds:
    """Thresholds for MemRL dswap/dzero specificity and stop-on-futility."""

    min_dzero: float = DEFAULT_MIN_DZERO
    min_dswap: float = DEFAULT_MIN_DSWAP
    min_nll_dzero: float = DEFAULT_MIN_NLL_DZERO
    min_nll_ratio: float = DEFAULT_MIN_NLL_RATIO
    max_nll_bias_rate: float = DEFAULT_MAX_NLL_BIAS_RATE


@dataclass(frozen=True)
class EpisodeSpecificityInput:
    """Per-episode outcome (and optional NLL) across live/empty/swapped arms."""

    episode_id: str
    live_correct: bool
    empty_correct: bool
    swapped_correct: bool
    live_nll: Optional[float] = None
    empty_nll: Optional[float] = None
    swapped_nll: Optional[float] = None
    live_action: Optional[str] = None
    empty_action: Optional[str] = None
    swapped_action: Optional[str] = None
    expected_action: Optional[str] = None


@dataclass(frozen=True)
class FrozenMemRLEpisode:
    """Frozen episode fixture for offline MemRL EpisodicStore specificity replay."""

    episode_id: str
    task_type: str
    objective: str
    query_embedding: np.ndarray
    expected_action: str
    correct_memory_embedding: np.ndarray
    correct_memory_action: str
    partner_memory_embedding: np.ndarray
    partner_memory_action: str
    fallback_empty_action: Optional[str] = None
    correct_memory_q: float = 0.92
    partner_memory_q: float = 0.92


@dataclass(frozen=True)
class ModeBiasAuditReport:
    """Summary of MemT-style dswap/dzero specificity checks over frozen episodes."""

    n_episodes: int
    live_acc: float
    empty_acc: float
    swapped_acc: float
    dzero: float
    dswap: float
    warn_mode_bias: bool
    stop_on_futility: bool
    reasons: tuple[str, ...] = ()
    nll_evaluated: int = 0
    nll_dzero_mean: Optional[float] = None
    nll_dswap_mean: Optional[float] = None
    nll_mode_bias_rate: Optional[float] = None
    per_episode: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_episodes": self.n_episodes,
            "live_acc": round(self.live_acc, 6),
            "empty_acc": round(self.empty_acc, 6),
            "swapped_acc": round(self.swapped_acc, 6),
            "dzero": round(self.dzero, 6),
            "dswap": round(self.dswap, 6),
            "warn_mode_bias": self.warn_mode_bias,
            "stop_on_futility": self.stop_on_futility,
            "reasons": list(self.reasons),
            "nll_evaluated": self.nll_evaluated,
            "nll_dzero_mean": (
                round(self.nll_dzero_mean, 6) if self.nll_dzero_mean is not None else None
            ),
            "nll_dswap_mean": (
                round(self.nll_dswap_mean, 6) if self.nll_dswap_mean is not None else None
            ),
            "nll_mode_bias_rate": (
                round(self.nll_mode_bias_rate, 6)
                if self.nll_mode_bias_rate is not None
                else None
            ),
            "per_episode": list(self.per_episode),
        }


def _coerce_episode_input(
    item: EpisodeSpecificityInput | Mapping[str, Any],
) -> EpisodeSpecificityInput:
    if isinstance(item, EpisodeSpecificityInput):
        return item
    return EpisodeSpecificityInput(
        episode_id=str(item["episode_id"]),
        live_correct=bool(item["live_correct"]),
        empty_correct=bool(item["empty_correct"]),
        swapped_correct=bool(item["swapped_correct"]),
        live_nll=(float(item["live_nll"]) if item.get("live_nll") is not None else None),
        empty_nll=(float(item["empty_nll"]) if item.get("empty_nll") is not None else None),
        swapped_nll=(
            float(item["swapped_nll"]) if item.get("swapped_nll") is not None else None
        ),
        live_action=item.get("live_action"),
        empty_action=item.get("empty_action"),
        swapped_action=item.get("swapped_action"),
        expected_action=item.get("expected_action"),
    )


def _exact_threshold(value: float) -> Fraction:
    """Decimal-exact rational for a threshold (``0.30`` -> ``3/10``, not the binary float)."""
    return Fraction(str(value))


def compute_mode_bias_audit(
    episodes: Sequence[EpisodeSpecificityInput | Mapping[str, Any]],
    *,
    thresholds: ModeBiasThresholds | None = None,
) -> ModeBiasAuditReport:
    """Compute ``dzero``, ``dswap``, and ``warn_mode_bias`` over frozen episodes.

    Follows MemT ``eval_v2.py``:
    - ``dzero = live_acc - empty_acc`` (< ``min_dzero`` => ``warn_mode_bias`` & ``stop_on_futility``)
    - ``dswap = live_acc - swapped_acc`` (< ``min_dswap`` => ``warn_mode_bias``)
    - If NLL triples are present, also checks per-episode and aggregate
      ``mz = empty_nll - live_nll``, ``ms = swapped_nll - live_nll``,
      flagging ``mz > min_nll_dzero and (ms / mz) < min_nll_ratio``.
    """
    cfg = thresholds or ModeBiasThresholds()
    if not episodes:
        return ModeBiasAuditReport(
            n_episodes=0,
            live_acc=0.0,
            empty_acc=0.0,
            swapped_acc=0.0,
            dzero=0.0,
            dswap=0.0,
            warn_mode_bias=True,
            stop_on_futility=True,
            reasons=("no_episodes",),
        )

    coerced = [_coerce_episode_input(ep) for ep in episodes]
    n = len(coerced)
    live_n = sum(1 for ep in coerced if ep.live_correct)
    empty_n = sum(1 for ep in coerced if ep.empty_correct)
    swapped_n = sum(1 for ep in coerced if ep.swapped_correct)
    live_acc = live_n / n
    empty_acc = empty_n / n
    swapped_acc = swapped_n / n
    # Exact rational deltas for threshold gating: float 0.7 - 0.4 == 0.2999...
    # would falsely flag exactly +30 pp as futile.
    dzero_exact = Fraction(live_n - empty_n, n)
    dswap_exact = Fraction(live_n - swapped_n, n)
    dzero = float(dzero_exact)
    dswap = float(dswap_exact)

    nll_dzeros: list[float] = []
    nll_dswaps: list[float] = []
    nll_bias_flags: list[bool] = []
    per_ep: list[dict[str, Any]] = []

    for ep in coerced:
        row: dict[str, Any] = {
            "episode_id": ep.episode_id,
            "live_correct": ep.live_correct,
            "empty_correct": ep.empty_correct,
            "swapped_correct": ep.swapped_correct,
            "live_action": ep.live_action,
            "empty_action": ep.empty_action,
            "swapped_action": ep.swapped_action,
            "expected_action": ep.expected_action,
        }
        if (
            ep.live_nll is not None
            and ep.empty_nll is not None
            and ep.swapped_nll is not None
        ):
            mz = ep.empty_nll - ep.live_nll
            ms = ep.swapped_nll - ep.live_nll
            item_nll_bias = mz > cfg.min_nll_dzero and (ms / mz) < cfg.min_nll_ratio
            nll_dzeros.append(mz)
            nll_dswaps.append(ms)
            nll_bias_flags.append(item_nll_bias)
            row["nll_dzero"] = round(mz, 6)
            row["nll_dswap"] = round(ms, 6)
            row["nll_mode_bias"] = item_nll_bias
        per_ep.append(row)

    reasons: list[str] = []
    stop_on_futility = dzero_exact < _exact_threshold(cfg.min_dzero)
    if stop_on_futility:
        reasons.append(f"dzero_below_threshold:{dzero:.4f}<{cfg.min_dzero:.2f}")
    if dswap_exact < _exact_threshold(cfg.min_dswap):
        reasons.append(f"dswap_below_threshold:{dswap:.4f}<{cfg.min_dswap:.2f}")

    nll_dzero_mean: Optional[float] = None
    nll_dswap_mean: Optional[float] = None
    nll_bias_rate: Optional[float] = None
    if nll_dzeros:
        nll_dzero_mean = sum(nll_dzeros) / len(nll_dzeros)
        nll_dswap_mean = sum(nll_dswaps) / len(nll_dswaps)
        nll_bias_rate = sum(1 for flag in nll_bias_flags if flag) / len(nll_bias_flags)
        if nll_bias_rate > cfg.max_nll_bias_rate or (
            nll_dzero_mean > cfg.min_nll_dzero
            and (nll_dswap_mean / nll_dzero_mean) < cfg.min_nll_ratio
        ):
            reasons.append(
                f"nll_mode_bias:rate={nll_bias_rate:.3f},mz={nll_dzero_mean:.3f},ms={nll_dswap_mean:.3f}"
            )

    warn_mode_bias = bool(reasons)
    return ModeBiasAuditReport(
        n_episodes=n,
        live_acc=live_acc,
        empty_acc=empty_acc,
        swapped_acc=swapped_acc,
        dzero=dzero,
        dswap=dswap,
        warn_mode_bias=warn_mode_bias,
        stop_on_futility=stop_on_futility,
        reasons=tuple(reasons),
        nll_evaluated=len(nll_dzeros),
        nll_dzero_mean=nll_dzero_mean,
        nll_dswap_mean=nll_dswap_mean,
        nll_mode_bias_rate=nll_bias_rate,
        per_episode=tuple(per_ep),
    )


def _predict_action_from_store(
    store: EpisodicStore,
    retriever: TwoPhaseRetriever,
    query_embedding: np.ndarray,
    fallback_action: Optional[str],
) -> Optional[str]:
    candidates = store.retrieve_by_similarity(
        query_embedding,
        k=retriever.config.semantic_k,
        action_type="routing",
        min_q_value=retriever.config.min_q_value,
    )
    if not candidates:
        return fallback_action

    by_action: dict[str, list[Any]] = {}
    for cand in candidates:
        by_action.setdefault(cand.action, []).append(cand)

    scored: list[tuple[str, float, float]] = []
    for action, memories in by_action.items():
        q_vals = [float(m.q_value) for m in memories]
        q_conf = retriever._compute_robust_confidence(
            q_vals[: max(retriever.config.confidence_min_neighbors, 1)]
        )
        expected_costs = []
        cold_costs = []
        for mem in memories:
            p_warm, warm_cost, cold_cost = retriever._estimate_cost_components(mem)
            expected_costs.append(p_warm * warm_cost + (1.0 - p_warm) * cold_cost)
            cold_costs.append(cold_cost)
        avg_expected = float(np.mean(expected_costs)) if expected_costs else 0.0
        avg_cold = float(np.mean(cold_costs)) if cold_costs else 1.0
        cost_ratio = avg_expected / max(avg_cold, 1e-6)
        posterior = q_conf - (float(retriever.config.cost_lambda) * cost_ratio)
        scored.append((action, posterior, q_conf))

    scored.sort(key=lambda item: item[1], reverse=True)
    top_action, _top_post, top_conf = scored[0]
    threshold = retriever.get_effective_confidence_threshold()
    if top_conf >= threshold:
        return top_action
    return fallback_action


class _NullEmbedder:
    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"_NullEmbedder.{name} called during offline mode-bias audit")


def evaluate_episodic_specificity(
    episodes: Sequence[FrozenMemRLEpisode],
    *,
    retrieval_config: RetrievalConfig | None = None,
    scoring_config: ScoringConfig | None = None,
    tmp_dir: Path | None = None,
    embedding_dim: int = 1024,
    thresholds: ModeBiasThresholds | None = None,
) -> ModeBiasAuditReport:
    """Run frozen episodes through isolated live/empty/swapped EpisodicStore arms."""
    _ = scoring_config  # reserved for future Q-shaping hooks
    r_cfg = retrieval_config or RetrievalConfig()
    owns_tmp = tmp_dir is None
    base_dir = Path(tempfile.mkdtemp(prefix="memrl_dswap_")) if owns_tmp else Path(tmp_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    null_embedder = _NullEmbedder()

    results: list[EpisodeSpecificityInput] = []
    try:
        for ep in episodes:
            arm_preds: dict[str, Optional[str]] = {}
            for arm_name in ("live", "empty", "swapped"):
                arm_dir = base_dir / f"{ep.episode_id}_{arm_name}_{uuid.uuid4().hex[:6]}"
                arm_dir.mkdir(parents=True, exist_ok=True)
                store = EpisodicStore(
                    db_path=arm_dir,
                    embedding_dim=embedding_dim,
                    use_faiss=True,
                )
                try:
                    if arm_name == "live":
                        rec = build_memory_record(
                            objective=ep.objective,
                            task_type=ep.task_type,
                            source="mode_bias_live",
                            extra={"role": ep.correct_memory_action},
                        )
                        store.store(
                            embedding=ep.correct_memory_embedding,
                            action=ep.correct_memory_action,
                            action_type="routing",
                            context=rec.to_context(),
                            outcome="success",
                            initial_q=ep.correct_memory_q,
                            sub_decision=derive_sub_decision(
                                ep.correct_memory_action,
                                "routing",
                            ),
                        )
                    elif arm_name == "swapped":
                        rec = build_memory_record(
                            objective=f"{ep.objective} [swapped]",
                            task_type=ep.task_type,
                            source="mode_bias_swapped",
                            extra={"role": ep.partner_memory_action},
                        )
                        store.store(
                            embedding=ep.partner_memory_embedding,
                            action=ep.partner_memory_action,
                            action_type="routing",
                            context=rec.to_context(),
                            outcome="success",
                            initial_q=ep.partner_memory_q,
                            sub_decision=derive_sub_decision(
                                ep.partner_memory_action,
                                "routing",
                            ),
                        )
                    retriever = TwoPhaseRetriever(
                        store=store,
                        embedder=null_embedder,
                        config=r_cfg,
                    )
                    arm_preds[arm_name] = _predict_action_from_store(
                        store,
                        retriever,
                        ep.query_embedding,
                        ep.fallback_empty_action,
                    )
                finally:
                    store.close()
                    shutil.rmtree(arm_dir, ignore_errors=True)

            results.append(
                EpisodeSpecificityInput(
                    episode_id=ep.episode_id,
                    live_correct=(arm_preds["live"] == ep.expected_action),
                    empty_correct=(arm_preds["empty"] == ep.expected_action),
                    swapped_correct=(arm_preds["swapped"] == ep.expected_action),
                    live_action=arm_preds["live"],
                    empty_action=arm_preds["empty"],
                    swapped_action=arm_preds["swapped"],
                    expected_action=ep.expected_action,
                )
            )
    finally:
        if owns_tmp:
            shutil.rmtree(base_dir, ignore_errors=True)

    return compute_mode_bias_audit(results, thresholds=thresholds)


__all__ = [
    "DEFAULT_MAX_NLL_BIAS_RATE",
    "DEFAULT_MIN_DSWAP",
    "DEFAULT_MIN_DZERO",
    "DEFAULT_MIN_NLL_DZERO",
    "DEFAULT_MIN_NLL_RATIO",
    "EpisodeSpecificityInput",
    "FrozenMemRLEpisode",
    "ModeBiasAuditReport",
    "ModeBiasThresholds",
    "compute_mode_bias_audit",
    "evaluate_episodic_specificity",
    "memrl_dswap_bias_audit_enabled",
]
