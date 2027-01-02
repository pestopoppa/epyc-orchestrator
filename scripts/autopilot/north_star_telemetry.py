"""Operator north-star telemetry: rescue/:8074-s, tokens/solved, decision-model coverage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

DECISION_MODEL_STRATEGIES = frozenset(
    {
        "learned",
        "embed",
        "tier2_first_consultation_cascade",
        "deterministic",
        "decision_model_pre_routing",
        "decision_model_pre_routing:debug_specialist",
        "decision_model_pre_routing:closed_book_factual",
        "dm_v7_utility_router",
        "dm_v7_utility_router:dm_fast_worker_gate",
    }
)


@dataclass
class NorthStarMetrics:
    quality_rescue_per_8074_s: float | None = None
    solved_per_8074_s: float | None = None
    tokens_per_solved_task: float | None = None
    decision_model_coverage_pct: float | None = None
    ds41f_8074_wall_s: float = 0.0
    solved_tasks: int = 0
    total_tokens: int = 0
    decision_model_decisions: int = 0
    total_orchestration_decisions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _num(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _wall_8074(payload: Mapping[str, Any]) -> float:
    if payload.get("ds41f_8074_wall_s") is not None:
        return _num(payload["ds41f_8074_wall_s"])
    for key in ("per_role_cost", "role_timings", "per_role_elapsed_s"):
        roles = payload.get(key)
        if isinstance(roles, Mapping):
            ent = roles.get("architect_general")
            if isinstance(ent, Mapping):
                for k in ("wall_s", "elapsed_s", "total_s", "seconds", "time_s"):
                    if ent.get(k) is not None:
                        return _num(ent[k])
            elif ent is not None:
                return _num(ent)
    return 0.0


def _is_decision_model_strategy(name: str) -> bool:
    name = str(name)
    while name.startswith("cheap_first:"):
        name = name.split(":", 1)[1]
    return name in DECISION_MODEL_STRATEGIES or name.startswith("dm_v7_utility_router:")


def _strategy_counts(payload: Mapping[str, Any]) -> tuple[int, int]:
    rs = payload.get("routing_strategies")
    if not isinstance(rs, Mapping):
        return 0, 0
    total = dm = 0
    for name, n in rs.items():
        c = int(_num(n))
        total += c
        if _is_decision_model_strategy(str(name)):
            dm += c
    return dm, total


def _question_rows(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    qr = payload.get("question_results")
    return [r for r in qr if isinstance(r, Mapping)] if isinstance(qr, list) else []


def _row_strategy(row: Mapping[str, Any]) -> str | None:
    det = row.get("details")
    if isinstance(det, Mapping):
        for k in ("routing_strategy", "routing_decider", "decision_strategy"):
            if det.get(k):
                return str(det[k])
    return None


def compute_north_star_metrics(payload: Mapping[str, Any]) -> NorthStarMetrics:
    payload = payload or {}
    rows = _question_rows(payload)
    wall = _wall_8074(payload)
    if payload.get("solved_tasks") is not None:
        solved = int(_num(payload.get("solved_tasks")))
    elif rows:
        solved = sum(1 for r in rows if r.get("correct") is True)
    else:
        solved = 0
    tokens = payload.get("total_tokens")
    if tokens is None and rows:
        tokens = sum(_num(r.get("tokens_generated")) for r in rows)
    if tokens is None:
        tokens = _num(payload.get("prompt_tokens")) + _num(payload.get("completion_tokens"))
    tokens = int(_num(tokens))
    if payload.get("total_orchestration_decisions") is not None:
        total = int(_num(payload["total_orchestration_decisions"]))
        dm = int(_num(payload.get("decision_model_decisions")))
    else:
        dm, total = _strategy_counts(payload)
        if total == 0 and rows:
            strategies = [_row_strategy(r) for r in rows]
            known = [x for x in strategies if x]
            if known:
                total = len(known)
                dm = sum(1 for x in known if _is_decision_model_strategy(x))
    # Live routing events carry counts in routing_meta; benchmark rows may wrap
    # the same metadata in details. Explicit aggregate counts retain precedence.
    if payload.get("total_orchestration_decisions") is None:
        live = []
        for row in [payload, *rows]:
            details = row.get("details", row)
            if isinstance(details, Mapping):
                meta = details.get("routing_meta", details)
                if (
                    isinstance(meta, Mapping)
                    and meta.get("total_orchestration_decisions") is not None
                ):
                    live.append(meta)
        if live:
            total = sum(int(_num(m.get("total_orchestration_decisions"))) for m in live)
            dm = sum(int(_num(m.get("decision_model_decisions"))) for m in live)
    net = payload.get("net_rescues_8074")
    if net is not None:
        rescue_num = _num(net)
    elif rows and wall > 0:
        rescued = sum(
            1 for r in rows if r.get("correct") is True and r.get("route") == "architect_general"
        )
        rescue_num = float(rescued) if rescued else float(solved)
    else:
        rescue_num = float(solved)
    return NorthStarMetrics(
        quality_rescue_per_8074_s=rescue_num / wall if wall > 0 else None,
        solved_per_8074_s=solved / wall if wall > 0 else None,
        tokens_per_solved_task=tokens / solved if solved > 0 else None,
        decision_model_coverage_pct=(
            min(100.0, max(0.0, 100.0 * dm / total)) if total > 0 else None
        ),
        ds41f_8074_wall_s=wall,
        solved_tasks=solved,
        total_tokens=tokens,
        decision_model_decisions=dm,
        total_orchestration_decisions=total,
    )


def format_north_star_summary(metrics: NorthStarMetrics) -> str:
    def f(v: float | None, fmt: str) -> str:
        return "n/a" if v is None else format(v, fmt)

    return (
        f"north_star: rescue/8074s={f(metrics.quality_rescue_per_8074_s, '.4f')} "
        f"tok/solved={f(metrics.tokens_per_solved_task, '.0f')} "
        f"dm_cov={f(metrics.decision_model_coverage_pct, '.1f')}"
        + ("" if metrics.decision_model_coverage_pct is None else "%")
    )
