"""Float-precision regression tests for the MemRL dzero/dswap futility gate."""

from __future__ import annotations

from orchestration.repl_memory.mode_bias_audit import (
    EpisodeSpecificityInput,
    ModeBiasThresholds,
    compute_mode_bias_audit,
)


def _episodes(n: int, live: int, empty: int, swapped: int) -> list[EpisodeSpecificityInput]:
    return [
        EpisodeSpecificityInput(
            episode_id=f"ep{i}",
            live_correct=i < live,
            empty_correct=i < empty,
            swapped_correct=i < swapped,
        )
        for i in range(n)
    ]


def test_float_subtraction_is_actually_imprecise() -> None:
    assert 0.7 - 0.4 < 0.30  # the hazard this module must avoid


def test_exactly_30pp_is_not_futile() -> None:
    report = compute_mode_bias_audit(_episodes(10, live=7, empty=4, swapped=0))
    assert report.stop_on_futility is False
    assert not any(r.startswith("dzero_below_threshold") for r in report.reasons)
    assert report.warn_mode_bias is False


def test_just_below_30pp_is_futile() -> None:
    report = compute_mode_bias_audit(_episodes(100, live=70, empty=41, swapped=0))
    assert report.stop_on_futility is True
    assert report.warn_mode_bias is True


def test_exactly_15pp_dswap_does_not_warn() -> None:
    # live 0.7, swapped 0.55: float 0.7 - 0.55 == 0.1499... < 0.15
    assert 0.7 - 0.55 < 0.15
    report = compute_mode_bias_audit(_episodes(20, live=14, empty=0, swapped=11))
    assert not any(r.startswith("dswap_below_threshold") for r in report.reasons)
    assert report.warn_mode_bias is False


def test_custom_threshold_exact_boundary() -> None:
    cfg = ModeBiasThresholds(min_dzero=0.3, min_dswap=0.0)
    report = compute_mode_bias_audit(_episodes(10, live=7, empty=4, swapped=7), thresholds=cfg)
    assert report.stop_on_futility is False


def test_reported_deltas_remain_floats() -> None:
    report = compute_mode_bias_audit(_episodes(10, live=7, empty=4, swapped=0))
    assert isinstance(report.dzero, float)
    assert abs(report.dzero - 0.3) < 1e-12
    assert abs(report.dswap - 0.7) < 1e-12


def test_empty_episodes_still_futile() -> None:
    assert compute_mode_bias_audit([]).stop_on_futility is True
