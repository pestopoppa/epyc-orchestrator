"""HARNESS-ATIF-SAFE-CRC-1: Offline TRACE Conformal Risk Control for tool_picker.py.

Implements distribution-free Conformal Risk Control (CRC) calibration from
TRACE (arXiv:2611.34954v1 §4.2, Eqs. 3, 4, 6):
  - Net-degradation loss N_j(k) = max(0, b_j - c_j(k))
  - Breakage loss l_j(k) = 1 - c_j(k) over baseline-correct episodes C
  - Pointwise monotone majorant tilde_l_j(k) = max_{k' >= k} l_j(k')
  - Finite-sample CRC upper bound: (n * R_hat(k) + B) / (n + 1) <= alpha

Strictly preserves ``prompt_stable_prefix`` (``src/features.py:359``) and
conversation-frozen append-only selection (``src/prompt_builders/tool_picker.py``).
Runtime integration is gated behind default-``False``
``features().tool_picker_crc_calibration``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


DEFAULT_K_GRID: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16)


@dataclass(frozen=True)
class CalibrationEpisode:
    """One calibration instance across candidate top-k tool budgets."""

    episode_id: str
    role: str
    baseline_passed: bool
    k_outcomes: Mapping[int, bool]
    n_tools_full: int = 0
    prefix_tokens_full: int = 0
    prefix_tokens_by_k: Mapping[int, int] = field(default_factory=dict)
    breakage_by_k: Mapping[int, float] | None = None


@dataclass(frozen=True)
class CRCKMetrics:
    """Risk and prefix-retention metrics at one candidate k."""

    k: int
    n_episodes: int
    n_baseline_correct: int
    empirical_net_degradation: float
    monotone_net_degradation: float
    crc_upper_bound: float
    empirical_breakage: float | None
    monotone_breakage: float | None
    breakage_crc_bound: float | None
    breakage_check_passed: bool
    retained_prefix_token_ratio: float | None
    passes_crc: bool


@dataclass(frozen=True)
class CRCCalibrationResult:
    """Calibrated k(alpha) certificate and per-k diagnostic curve."""

    alpha: float
    breakage_alpha: float
    require_breakage_check: bool
    calibrated_k: int | None
    abstained: bool
    recommended_mode: str
    n_episodes: int
    n_baseline_correct: int
    retained_prefix_token_ratio: float | None
    per_k: tuple[CRCKMetrics, ...]


def is_tool_picker_crc_enabled() -> bool:
    try:
        from src.features import features

        return bool(getattr(features(), "tool_picker_crc_calibration", False))
    except Exception:
        return False


def compute_pointwise_monotone_majorant(
    losses_by_k: Mapping[int, float],
    k_grid: Sequence[int],
) -> dict[int, float]:
    """Compute ``tilde_l(k) = max_{k' >= k} l(k')`` over ascending ``k_grid``."""
    ordered = sorted(k_grid)
    majorant: dict[int, float] = {}
    running_max = 0.0
    for k in reversed(ordered):
        val = float(losses_by_k.get(k, 0.0))
        if val > running_max:
            running_max = val
        majorant[k] = running_max
    return majorant


def crc_upper_bound(empirical_risk: float, n: int, *, bound_b: float = 1.0) -> float:
    """Finite-sample CRC upper bound ``(n * R_hat + B) / (n + 1)``."""
    if n <= 0:
        return bound_b
    return (n * empirical_risk + bound_b) / (n + 1)


def calibrate_crc_k(
    episodes: Sequence[CalibrationEpisode],
    *,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    alpha: float = 0.10,
    breakage_alpha: float = 0.10,
    require_breakage_check: bool = True,
    bound_b: float = 1.0,
) -> CRCCalibrationResult:
    """Calibrate top-``k(alpha)`` via TRACE Conformal Risk Control + breakage check."""
    ordered_k = tuple(sorted({int(k) for k in k_grid if int(k) > 0}))
    n = len(episodes)
    baseline_correct_eps = [ep for ep in episodes if ep.baseline_passed]
    n_correct = len(baseline_correct_eps)

    if n == 0 or not ordered_k:
        return CRCCalibrationResult(
            alpha=alpha,
            breakage_alpha=breakage_alpha,
            require_breakage_check=require_breakage_check,
            calibrated_k=None,
            abstained=True,
            recommended_mode="full",
            n_episodes=n,
            n_baseline_correct=n_correct,
            retained_prefix_token_ratio=1.0 if n > 0 else None,
            per_k=(),
        )

    # Per-episode net-degradation & breakage majorants
    raw_net_by_ep: list[dict[int, float]] = []
    mono_net_by_ep: list[dict[int, float]] = []
    raw_brk_by_ep: list[dict[int, float]] = []
    mono_brk_by_ep: list[dict[int, float]] = []

    for ep in episodes:
        b = 1.0 if ep.baseline_passed else 0.0
        net_map = {
            k: max(0.0, b - (1.0 if ep.k_outcomes.get(k, False) else 0.0))
            for k in ordered_k
        }
        raw_net_by_ep.append(net_map)
        mono_net_by_ep.append(compute_pointwise_monotone_majorant(net_map, ordered_k))

        if ep.baseline_passed:
            if ep.breakage_by_k is not None:
                brk_map = {k: max(0.0, min(1.0, float(ep.breakage_by_k.get(k, 0.0)))) for k in ordered_k}
            else:
                brk_map = {
                    k: (0.0 if ep.k_outcomes.get(k, False) else 1.0)
                    for k in ordered_k
                }
            raw_brk_by_ep.append(brk_map)
            mono_brk_by_ep.append(compute_pointwise_monotone_majorant(brk_map, ordered_k))

    per_k_metrics: list[CRCKMetrics] = []
    calibrated_k: int | None = None
    calibrated_ratio: float | None = None

    for k in ordered_k:
        emp_net = sum(m[k] for m in raw_net_by_ep) / n
        mon_net = sum(m[k] for m in mono_net_by_ep) / n
        bound_net = crc_upper_bound(mon_net, n, bound_b=bound_b)

        if n_correct > 0:
            emp_brk: float | None = sum(m[k] for m in raw_brk_by_ep) / n_correct
            mon_brk: float | None = sum(m[k] for m in mono_brk_by_ep) / n_correct
            bound_brk: float | None = crc_upper_bound(mon_brk, n_correct, bound_b=bound_b)
            brk_ok = bound_brk <= breakage_alpha
        else:
            emp_brk = None
            mon_brk = None
            bound_brk = None
            brk_ok = True

        ratios = [
            ep.prefix_tokens_by_k[k] / ep.prefix_tokens_full
            for ep in episodes
            if ep.prefix_tokens_full > 0 and k in ep.prefix_tokens_by_k
        ]
        avg_ratio = (sum(ratios) / len(ratios)) if ratios else None

        passes = bound_net <= alpha and (brk_ok if require_breakage_check else True)
        if passes and calibrated_k is None:
            calibrated_k = k
            calibrated_ratio = avg_ratio

        per_k_metrics.append(
            CRCKMetrics(
                k=k,
                n_episodes=n,
                n_baseline_correct=n_correct,
                empirical_net_degradation=emp_net,
                monotone_net_degradation=mon_net,
                crc_upper_bound=bound_net,
                empirical_breakage=emp_brk,
                monotone_breakage=mon_brk,
                breakage_crc_bound=bound_brk,
                breakage_check_passed=brk_ok,
                retained_prefix_token_ratio=avg_ratio,
                passes_crc=passes,
            )
        )

    abstained = calibrated_k is None
    return CRCCalibrationResult(
        alpha=alpha,
        breakage_alpha=breakage_alpha,
        require_breakage_check=require_breakage_check,
        calibrated_k=calibrated_k,
        abstained=abstained,
        recommended_mode="full" if abstained else "narrow",
        n_episodes=n,
        n_baseline_correct=n_correct,
        retained_prefix_token_ratio=1.0 if abstained else calibrated_ratio,
        per_k=tuple(per_k_metrics),
    )


def episodes_from_tool_picker_logs(
    rows: Sequence[Mapping[str, Any]],
    *,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    base_prefix_tokens: int = 600,
    tokens_per_tool: int = 170,
) -> list[CalibrationEpisode]:
    """Reconstruct counterfactual ``CalibrationEpisode`` rows from picker/audit logs.

    Supports:
      1. Paired ``selection`` + ``outcome`` rows from ``tool_picker.py`` JSONL
         (joined on ``request_id``).
      2. Tool-call audit / diagnostic rows carrying ``called`` (or ``tools_called``)
         and ``scores_top16`` / ``passed``.
    """
    selections: dict[str, Mapping[str, Any]] = {}
    outcomes: dict[str, Mapping[str, Any]] = {}
    direct_rows: list[Mapping[str, Any]] = []

    for row in rows:
        rtype = row.get("type")
        req_id = str(row.get("request_id") or "")
        if rtype == "selection" and req_id:
            selections[req_id] = row
        elif rtype == "outcome" and req_id:
            outcomes[req_id] = row
        elif "tools_called" in row or "called" in row:
            direct_rows.append(row)

    episodes: list[CalibrationEpisode] = []
    ordered_k = sorted({int(k) for k in k_grid if int(k) > 0})

    for req_id, sel in selections.items():
        out = outcomes.get(req_id)
        if out is None:
            continue
        called = [str(x) for x in (out.get("called") or ())]
        if not called:
            continue
        core = set(str(x) for x in (sel.get("core") or ()))
        ranked = [str(pair[0]) for pair in (sel.get("scores_top16") or ()) if isinstance(pair, (list, tuple)) and pair]
        if not ranked:
            ranked = [str(x) for x in (sel.get("selected") or ())]
        n_tools_in = int(sel.get("n_tools_in") or max(len(ranked) + len(core), 1))
        full_tok = base_prefix_tokens + n_tools_in * tokens_per_tool

        k_outcomes: dict[int, bool] = {}
        prefix_by_k: dict[int, int] = {}
        for k in ordered_k:
            kept = core | set(ranked[:k])
            k_outcomes[k] = all(c in kept for c in called)
            prefix_by_k[k] = base_prefix_tokens + min(n_tools_in, len(core) + k) * tokens_per_tool

        baseline_ok = bool(out.get("passed", True))
        episodes.append(
            CalibrationEpisode(
                episode_id=req_id,
                role=str(sel.get("role") or "unknown"),
                baseline_passed=baseline_ok,
                k_outcomes=k_outcomes,
                n_tools_full=n_tools_in,
                prefix_tokens_full=full_tok,
                prefix_tokens_by_k=prefix_by_k,
            )
        )

    for idx, row in enumerate(direct_rows):
        called_raw = row.get("called") if "called" in row else row.get("tools_called")
        called = [str(x) for x in (called_raw or ())]
        if not called:
            continue
        # Audit rows without selection scores represent baseline tool traces
        n_tools_in = int(row.get("n_tools_in") or 56)
        core = {"read_file", "write_file", "list_dir"}
        non_core_called = [c for c in called if c not in core]
        full_tok = base_prefix_tokens + n_tools_in * tokens_per_tool
        baseline_ok = bool(row.get("passed", True))
        # Without ranking scores, only k >= len(non_core_called) can retain all non-core calls
        # when tool_picker selects them, or preserve exact coverage for core-only calls.
        k_outcomes = {k: (len(non_core_called) <= k if baseline_ok else False) for k in ordered_k}
        prefix_by_k = {
            k: base_prefix_tokens + min(n_tools_in, len(core) + k) * tokens_per_tool
            for k in ordered_k
        }
        episodes.append(
            CalibrationEpisode(
                episode_id=str(row.get("question_id") or row.get("request_id") or f"audit_{idx}"),
                role=str(row.get("role") or "unknown"),
                baseline_passed=baseline_ok,
                k_outcomes=k_outcomes,
                n_tools_full=n_tools_in,
                prefix_tokens_full=full_tok,
                prefix_tokens_by_k=prefix_by_k,
            )
        )

    return episodes


def verify_stable_prefix_invariance(
    *,
    system: str,
    tools: str,
    rules: str,
    task: str,
    instruction: str,
    selected_tools_turn1: str,
    selected_tools_turn2: str,
    history_turn1: str,
    history_turn2: str,
    state_turn1: str,
    state_turn2: str,
) -> dict[str, Any]:
    """Verify ``prompt_stable_prefix`` invariant across multi-turn tool additions.

    Under ``RootLMPrompt(prompt_stable_prefix=True)``, the core prefix
    ``(system, tools, rules, task, instruction)`` renders BEFORE ``selected_tools``,
    ``history``, and volatile ``state``, so appending newly discovered tools at the
    tail of ``selected_tools`` leaves 100% of the core prefix byte-identical.
    """
    from src.features import Features, features, reset_features, set_features
    from src.prompt_builders.types import RootLMPrompt

    prev = features()
    try:
        set_features(Features(prompt_stable_prefix=True))
        p1 = RootLMPrompt(
            system=system,
            tools=tools,
            selected_tools=selected_tools_turn1,
            rules=rules,
            task=task,
            instruction=instruction,
            history=history_turn1,
            state=state_turn1,
            turn_tail="Turn 1",
        ).to_string(stable_prefix=True)
        p2 = RootLMPrompt(
            system=system,
            tools=tools,
            selected_tools=selected_tools_turn2,
            rules=rules,
            task=task,
            instruction=instruction,
            history=history_turn2,
            state=state_turn2,
            turn_tail="Turn 2",
        ).to_string(stable_prefix=True)
    finally:
        set_features(prev)
        reset_features()

    lcp = 0
    for a, b in zip(p1, p2):
        if a != b:
            break
        lcp += 1

    # Find where selected_tools starts inside p1
    sel_idx = p1.find(selected_tools_turn1) if selected_tools_turn1 else len(p1)
    core_preserved = lcp >= sel_idx if sel_idx >= 0 else False
    return {
        "core_prefix_preserved": core_preserved,
        "shared_prefix_chars": lcp,
        "turn1_total_chars": len(p1),
        "turn2_total_chars": len(p2),
        "retained_prefix_char_ratio_turn1": lcp / max(1, len(p1)),
        "retained_prefix_char_ratio_turn2": lcp / max(1, len(p2)),
    }
