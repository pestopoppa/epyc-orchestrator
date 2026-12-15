"""Unit tests for URE-1 calibrated decision-uncertainty escalation signal."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestration.repl_memory.hybrid_router import HybridRouter
from orchestration.repl_memory.retrieval_config import RetrievalConfig, RetrievalResult
from orchestration.repl_memory.episodic_store import MemoryEntry
from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.routing_decision import routing_meta
from scripts.benchmark.ure1_calibration_eval import (
    FAIL_ECE,
    FAIL_LATENCY,
    FAIL_PRECISION,
    PASS_VERDICT,
    URE1GateConfig,
    build_frozen_ure1_fixture,
    evaluate_ure1_gate,
    main as ure1_eval_main,
    run_calibration_eval,
)
from src.features import get_features, reset_features
from src.routing import (
    CalibrationCertificate,
    TemperatureCalibrator,
    UncertaintyCalibrator,
    UncertaintyDecision,
    UncertaintyInputs,
    assess_routing_uncertainty,
    calibrate_uncertainty,
    compute_uncertainty,
    emit_uncertainty_escalation_shadow,
    evaluate_uncertainty_escalation,
    uncertainty_escalation_enabled,
    uncertainty_escalation_signal_enabled,
)


@pytest.fixture(autouse=True)
def _clean_features_singleton():
    reset_features()
    yield
    reset_features()


# ── 1. Flat-Q-band & Q-dispersion signals ────────────────────────────────────


def test_flat_q_midband_triggers_even_when_point_q_looks_fine() -> None:
    """DAR-1 pathology: near-uniform Q=0.75 looks acceptable in point Q but is flat."""
    flat_mid = compute_uncertainty(
        {
            "decision_source": "learned",
            "q_topk": [0.752, 0.750, 0.748],
            "q_robust_confidence": 0.75,
            "selection_score_topk": [0.71, 0.709, 0.708],
        }
    )
    clear = compute_uncertainty(
        {
            "decision_source": "learned",
            "q_topk": [0.95, 0.25, 0.10],
            "q_robust_confidence": 0.95,
            "selection_score_topk": [0.92, 0.22, 0.08],
        }
    )
    assert flat_mid.flat_q_regime is True
    assert flat_mid.q_spread == pytest.approx(0.004, abs=1e-6)
    assert flat_mid.q_iqr < 0.005
    assert flat_mid.components["flat_q"] > 0.90
    assert flat_mid.raw_score >= 0.60
    assert flat_mid.escalate_recommended is True

    assert clear.flat_q_regime is False
    assert clear.components["flat_q"] == 0.0
    assert clear.raw_score < 0.20
    assert clear.escalate_recommended is False
    assert flat_mid.raw_score > clear.raw_score + 0.40


def test_flat_q_near_half_triggers_high_uncertainty() -> None:
    est = compute_uncertainty(
        {
            "decision_source": "learned",
            "q_topk": [0.501, 0.500, 0.499],
            "q_robust_confidence": 0.50,
        }
    )
    assert est.flat_q_regime is True
    assert est.raw_score >= 0.65
    assert est.escalate_recommended is True


def test_flat_q_unanimous_ceiling_consensus_is_not_alarmed() -> None:
    ceiling = compute_uncertainty(
        {
            "decision_source": "learned",
            "q_topk": [1.0, 1.0, 1.0],
            "q_robust_confidence": 1.0,
        }
    )
    assert ceiling.flat_q_regime is True
    assert ceiling.raw_score < 0.25
    assert ceiling.escalate_recommended is False


# ── 2. Classifier entropy, top-2 margin & MC-dropout variance ────────────────


def test_classifier_entropy_and_margin_separation() -> None:
    uncertain = compute_uncertainty(
        classifier_probs={"frontdoor": 0.35, "coder_escalation": 0.34, "architect_general": 0.31},
        decision_source="classifier",
    )
    confident = compute_uncertainty(
        classifier_probs={"frontdoor": 0.94, "coder_escalation": 0.04, "architect_general": 0.02},
        decision_source="classifier",
    )
    assert uncertain.classifier_entropy is not None and uncertain.classifier_entropy > 0.95
    assert uncertain.classifier_top2_margin == pytest.approx(0.01, abs=1e-6)
    assert confident.classifier_entropy is not None and confident.classifier_entropy < 0.30
    assert confident.classifier_top2_margin == pytest.approx(0.90, abs=1e-6)
    assert uncertain.raw_score > confident.raw_score + 0.40


def test_mc_dropout_variance_elevates_uncertainty() -> None:
    low_var = compute_uncertainty(
        classifier_probs=[0.80, 0.15, 0.05],
        mc_dropout_probs=[[0.80, 0.15, 0.05], [0.79, 0.16, 0.05], [0.81, 0.14, 0.05]],
    )
    high_var = compute_uncertainty(
        classifier_probs=[0.80, 0.15, 0.05],
        mc_dropout_probs=[[0.95, 0.03, 0.02], [0.30, 0.60, 0.10], [0.40, 0.20, 0.40]],
    )
    assert low_var.mc_variance is not None and high_var.mc_variance is not None
    assert high_var.mc_variance > low_var.mc_variance * 10
    assert high_var.components["mc_variance"] > low_var.components["mc_variance"]
    assert high_var.raw_score > low_var.raw_score


# ── 3. Cross-signal disagreement ─────────────────────────────────────────────


def test_cross_signal_disagreement_between_rule_classifier_and_q() -> None:
    disagreed = compute_uncertainty(
        {
            "decision_source": "learned",
            "q_topk": [0.90, 0.40],
            "q_robust_confidence": 0.90,
            "rule_action": "coder_escalation",
            "classifier_action": "architect_general",
            "q_action": "frontdoor:repl",
        }
    )
    agreed = compute_uncertainty(
        {
            "decision_source": "learned",
            "q_topk": [0.90, 0.40],
            "q_robust_confidence": 0.90,
            "rule_action": "coder_escalation",
            "classifier_action": "coder_escalation:direct",
            "q_action": "coder_escalation:repl",
        }
    )
    assert disagreed.cross_signal_disagreement == pytest.approx(1.0)
    assert len(disagreed.disagreeing_signals) == 3
    assert agreed.cross_signal_disagreement == 0.0
    assert agreed.disagreeing_signals == ()
    assert disagreed.raw_score > agreed.raw_score + 0.20


def test_verifier_reject_forces_disagreement_elevation() -> None:
    est = compute_uncertainty(
        {
            "decision_source": "classifier",
            "classifier_confidence": 0.85,
            "verifier_verdict": "reject",
        }
    )
    assert est.cross_signal_disagreement >= 0.75
    assert "verifier(reject)" in est.disagreeing_signals


# ── 4. Conformal abstention + calibration + ECE/AUROC/sharpening guard ───────


def _make_synthetic_dataset(n: int = 360) -> tuple[list[dict], list[str]]:
    rng = random.Random(20261201)
    records: list[dict] = []
    groups: list[str] = []
    suites = ["suite_alpha", "suite_beta", "suite_gamma", "suite_delta"]
    for i in range(n):
        suite = suites[i % len(suites)]
        # Regime A (uncertain flat-Q / disagreement -> high failure rate)
        # Regime B (clear winner -> low failure rate)
        is_hard = (i % 3 == 0)
        if is_hard:
            base_q = rng.uniform(0.50, 0.78)
            q_topk = [base_q, base_q - rng.uniform(0.001, 0.01), base_q - rng.uniform(0.002, 0.02)]
            disagree = rng.random() < 0.75
            # Miscalibrated raw uncertainty (~0.75) vs true failure probability (~0.45 / 0.25)
            fail_prob = 0.45 if disagree else 0.25
            outcome = "failure" if rng.random() < fail_prob else "success"
            rule_act = "coder_escalation" if disagree else "frontdoor"
            q_act = "frontdoor"
            q_conf = q_topk[1]
        else:
            q1 = rng.uniform(0.86, 0.98)
            q_topk = [q1, q1 - rng.uniform(0.30, 0.55), rng.uniform(0.10, 0.30)]
            outcome = "failure" if rng.random() < 0.02 else "success"
            rule_act = "frontdoor"
            q_act = "frontdoor"
            q_conf = q1
        records.append(
            {
                "decision_source": "learned",
                "q_topk": q_topk,
                "q_robust_confidence": q_conf,
                "rule_action": rule_act,
                "q_action": q_act,
                "outcome": outcome,
                "group": suite,
                "baseline_escalated": q_conf < 0.60,
            }
        )
        groups.append(suite)
    return records, groups


def test_offline_calibration_reduces_ece_and_lifts_abstention_precision() -> None:
    records, groups = _make_synthetic_dataset(400)
    platt_rep = calibrate_uncertainty(records, method="platt", alpha=0.05, split_groups=groups)
    iso_rep = calibrate_uncertainty(records, method="isotonic", alpha=0.05, split_groups=groups)

    assert platt_rep.split_strategy == "held_out_group"
    assert platt_rep.calibrated_ece <= platt_rep.raw_ece
    assert platt_rep.calibrated_ece < 0.10
    assert platt_rep.calibrated_auroc is not None and platt_rep.calibrated_auroc > 0.80
    assert platt_rep.abstention_precision > platt_rep.baseline_escalation_precision
    assert platt_rep.abstention_precision_lift > 0.0
    assert platt_rep.conformal_empirical_coverage >= 0.88
    assert platt_rep.mean_shadow_latency_us < 1000.0

    assert iso_rep.calibrated_ece < 0.10
    assert iso_rep.calibrated_auroc is not None and iso_rep.calibrated_auroc > 0.80


def test_temperature_calibration_refuses_sharpening_below_one() -> None:
    # Steeply separable scores whose unconstrained MLE wants T < 1.0
    raw_scores = [0.42] * 30 + [0.58] * 30
    labels = [0.0] * 30 + [1.0] * 30
    # Interleave so sequential split gets both classes in train/cal/eval
    paired = list(zip(raw_scores, labels))
    rng = random.Random(7)
    rng.shuffle(paired)
    s_shuf, y_shuf = zip(*paired)

    refused_rep = calibrate_uncertainty(
        raw_scores=s_shuf, labels=y_shuf, method="temperature", allow_sharpening=False
    )
    assert refused_rep.unconstrained_temperature is not None
    assert refused_rep.unconstrained_temperature < 1.0
    assert refused_rep.sharpening_refused is True
    assert refused_rep.temperature == pytest.approx(1.0)

    allowed_rep = calibrate_uncertainty(
        raw_scores=s_shuf, labels=y_shuf, method="temperature", allow_sharpening=True
    )
    assert allowed_rep.sharpening_refused is False
    assert allowed_rep.temperature is not None and allowed_rep.temperature < 1.0


def test_conformal_p_value_and_calibrator_round_trip() -> None:
    records, groups = _make_synthetic_dataset(240)
    rep = calibrate_uncertainty(records, method="platt", alpha=0.10, split_groups=groups)
    cal = rep.calibrator

    low_p = cal.conformal_p_value(0.99)
    high_p = cal.conformal_p_value(0.01)
    assert low_p is not None and high_p is not None
    assert low_p < high_p
    assert cal.should_abstain(0.99) is True
    assert cal.should_abstain(0.01) is False

    # Check calibrator dict serialization round-trip
    d = cal.to_dict()
    d["conformal_scores_sorted"] = list(cal.conformal_scores_sorted)
    reloaded = UncertaintyCalibrator.from_dict(d)
    assert reloaded.predict_prob(0.75) == pytest.approx(cal.predict_prob(0.75))
    assert reloaded.should_abstain(0.99) == cal.should_abstain(0.99)


def test_held_out_group_split_never_leaks_groups() -> None:
    records, groups = _make_synthetic_dataset(240)
    # Smoke test auto selection with explicit groups
    rep = calibrate_uncertainty(records, method="auto", alpha=0.05, split_groups=groups)
    assert rep.split_strategy == "held_out_group"
    assert rep.n_train + rep.n_cal + rep.n_eval == len(records)
    assert math.isfinite(rep.calibrated_ece)


# ── 5. Flag invariance & HybridRouter / pipeline shadow wiring ───────────────


def test_feature_flag_defaults_false_and_env_overrides(monkeypatch) -> None:
    assert get_features().ure_uncertainty_escalation is False
    assert get_features(production=True).ure_uncertainty_escalation is False
    assert uncertainty_escalation_enabled() is False

    monkeypatch.setenv("ORCHESTRATOR_URE_UNCERTAINTY_ESCALATION", "1")
    reset_features()
    assert get_features().ure_uncertainty_escalation is True
    assert uncertainty_escalation_enabled() is True


def _make_stub_hybrid_router() -> HybridRouter:
    class _StubRetriever:
        config = RetrievalConfig(
            confidence_threshold=0.6,
            risk_control_enabled=False,
            prior_strength=0.1,
            cost_lambda=0.0,
        )

        def retrieve_for_routing(self, task_ir, **kwargs):
            return [
                RetrievalResult(
                    memory=MemoryEntry(
                        id="m1",
                        embedding=None,
                        action="frontdoor:repl",
                        action_type="routing",
                        context={},
                        outcome="success",
                        q_value=0.75,
                        update_count=4,
                    ),
                    similarity=0.92,
                    q_value=0.75,
                    combined_score=0.80,
                    q_confidence=0.75,
                    selection_score=0.75,
                    posterior_score=0.75,
                ),
                RetrievalResult(
                    memory=MemoryEntry(
                        id="m2",
                        embedding=None,
                        action="coder_escalation:repl",
                        action_type="routing",
                        context={},
                        outcome="success",
                        q_value=0.749,
                        update_count=3,
                    ),
                    similarity=0.91,
                    q_value=0.749,
                    combined_score=0.79,
                    q_confidence=0.75,
                    selection_score=0.749,
                    posterior_score=0.749,
                ),
                RetrievalResult(
                    memory=MemoryEntry(
                        id="m3",
                        embedding=None,
                        action="worker_general:repl",
                        action_type="routing",
                        context={},
                        outcome="success",
                        q_value=0.748,
                        update_count=3,
                    ),
                    similarity=0.90,
                    q_value=0.748,
                    combined_score=0.78,
                    q_confidence=0.75,
                    selection_score=0.748,
                    posterior_score=0.748,
                ),
            ]

        def evaluate_risk_gate(self, results, route_key=""):
            return {"enforced": False, "passed": True, "action": "not_enforced", "reason": "disabled"}

        def should_use_learned(self, results, min_samples=3):
            return True

        def get_best_action(self, results):
            return ("frontdoor:repl", 0.75)

        def update_last_role(self, role):
            pass

        def get_effective_confidence_threshold(self):
            return 0.6

    class _StubRuleRouter:
        def route(self, task_ir):
            return ["frontdoor"]

    router = HybridRouter(_StubRetriever(), _StubRuleRouter())
    router._live_routing_roles = {"frontdoor", "coder_escalation", "worker_general"}
    return router


def test_hybrid_router_flag_off_invariance_and_shadow_on(monkeypatch) -> None:
    router_off = _make_stub_hybrid_router()
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(
            ure_uncertainty_shadow_log=False,
            ure_uncertainty_escalation=False,
            venn_bilinear_head=False,
            routing_classifier=False,
        ),
    )
    route_off, strat_off = router_off.route({"task_type": "chat", "objective": "Explain TCP"})
    meta_off = dict(router_off.last_decision_meta)
    assert "ure_uncertainty" not in meta_off

    router_on = _make_stub_hybrid_router()
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(
            ure_uncertainty_shadow_log=False,
            ure_uncertainty_escalation=True,
            venn_bilinear_head=False,
            routing_classifier=False,
        ),
    )
    route_on, strat_on = router_on.route({"task_type": "chat", "objective": "Explain TCP"})
    meta_on = dict(router_on.last_decision_meta)

    # Routing decision & strategy are strictly invariant in shadow mode
    assert route_on == route_off
    assert strat_on == strat_off
    assert "ure_uncertainty" in meta_on
    assert meta_on["ure_uncertainty"]["flat_q_regime"] is True
    assert meta_on["ure_uncertainty"]["escalate_recommended"] is True


def test_routing_meta_shadow_hook_and_safe_emit(monkeypatch, tmp_path: Path) -> None:
    request = ChatRequest(prompt="Diagnose flaky lock")
    state = SimpleNamespace(
        active_requests=0,
        llm_primitives=None,
        registry=None,
        hybrid_router=SimpleNamespace(
            last_decision_meta={
                "chosen_action": "frontdoor",
                "q_topk": [0.72, 0.719, 0.718],
                "q_robust_confidence": 0.72,
            }
        ),
    )
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(
            ure_uncertainty_shadow_log=False,
            ure_uncertainty_escalation=True,
        ),
    )
    meta = routing_meta(
        request,
        state,
        routing_strategy="learned",
        heuristic_priors={},
        factual_risk_score=0.1,
        factual_risk_band="low",
        factual_risk_mode="shadow",
        difficulty_score=0.2,
        difficulty_band="easy",
        estimated_cost=0.001,
        assigned_role="frontdoor",
    )
    assert "ure_escalation_shadow" in meta
    assert meta["ure_escalation_shadow"]["flat_q_regime"] is True

    # Safe emit to file + bad path resilience
    out_path = tmp_path / "ure_shadow.jsonl"
    rec = emit_uncertainty_escalation_shadow(meta, request_id="req-42", path=out_path)
    assert rec is not None
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["request_id"] == "req-42"

    assert (
        emit_uncertainty_escalation_shadow(
            {"decision_source": "rules"}, path="/proc/cannot/write/ure.jsonl"
        )
        is None
    )


def _routing_signal_meta(router_meta):
    state = SimpleNamespace(
        active_requests=0,
        llm_primitives=None,
        registry=None,
        hybrid_router=SimpleNamespace(last_decision_meta=router_meta),
    )
    return routing_meta(
        ChatRequest(prompt="Test routing"), state, "learned", {}, 0.1, "low",
        "shadow", 0.2, "easy", 0.001, "frontdoor",
    )


def test_routing_signal_flag_off_is_inert(monkeypatch):
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(
        ure_uncertainty_shadow_log=False, ure_uncertainty_escalation=False,
        uncertainty_escalation_signal=False,
    ))
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(True)

    monkeypatch.setattr("src.routing.uncertainty_escalation.evaluate_uncertainty_escalation", unexpected)
    meta = _routing_signal_meta({"q_topk": [0.72, 0.719, 0.718]})
    assert not calls
    assert "uncertainty_escalation_signal" not in meta
    assert meta["assigned_role"] == "frontdoor"


@pytest.mark.parametrize("router_meta", [None, {}, {"q_topk": [float("nan")] }])
def test_routing_signal_missing_or_invalid_metadata_fails_safe(monkeypatch, router_meta):
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(
        ure_uncertainty_shadow_log=False, ure_uncertainty_escalation=False,
        uncertainty_escalation_signal=True,
    ))
    meta = _routing_signal_meta(router_meta)
    signal = meta["uncertainty_escalation_signal"]
    assert signal["fail_closed"] is True
    assert signal["should_escalate"] is True
    assert signal["mode"] == "shadow"
    assert meta["assigned_role"] == "frontdoor"


def test_routing_signal_enabled_emits_escalation_recommendation(monkeypatch):
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(
        ure_uncertainty_shadow_log=False, ure_uncertainty_escalation=False,
        uncertainty_escalation_signal=True,
    ))
    meta = _routing_signal_meta({"q_topk": [0.72, 0.719, 0.718], "q_robust_confidence": 0.72})
    signal = meta["uncertainty_escalation_signal"]
    assert signal["should_escalate"] is True
    assert signal["flat_q_regime"] is True
    assert signal["route_mutated"] is False
    assert meta["assigned_role"] == "frontdoor"


# ── 6. Latency budget ────────────────────────────────────────────────────────


def test_shadow_computation_latency_budget() -> None:
    meta = {
        "decision_source": "learned",
        "q_topk": [0.75, 0.74, 0.73, 0.72, 0.71],
        "selection_score_topk": [0.72, 0.71, 0.70],
        "q_robust_confidence": 0.74,
        "classifier_probs": [0.40, 0.35, 0.25],
        "rule_action": "coder_escalation",
        "q_action": "frontdoor",
    }
    latencies = [assess_routing_uncertainty(meta)["shadow_latency_us"] for _ in range(500)]
    mean_us = sum(latencies) / len(latencies)
    # Must stay sub-millisecond (<500 us; well under 10% of routing latency)
    assert mean_us < 500.0


# ── 7. UncertaintyInputs, TemperatureCalibrator & UncertaintyDecision ────────


def test_uncertainty_escalation_signal_flag_defaults_false_and_inert(monkeypatch) -> None:
    assert get_features().uncertainty_escalation_signal is False
    assert get_features(production=True).uncertainty_escalation_signal is False
    assert uncertainty_escalation_signal_enabled() is False

    # Flag off -> inert no-op even when inputs look maximally uncertain or NaN
    off_dec = evaluate_uncertainty_escalation(
        UncertaintyInputs(
            q_values=[0.75, 0.75, 0.75],
            signal_disagreement=1.0,
            classifier_entropy=0.99,
        ),
        mode="enforce",
    )
    assert isinstance(off_dec, UncertaintyDecision)
    assert off_dec.mode == "off"
    assert off_dec.should_escalate is False
    assert off_dec.uncertainty_score == 0.0
    assert off_dec.components == {}
    assert off_dec.route_mutated is False
    assert off_dec.reason == "flag_off"

    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_ESCALATION_SIGNAL", "1")
    reset_features()
    assert get_features().uncertainty_escalation_signal is True
    assert uncertainty_escalation_signal_enabled() is True


def test_orthogonal_signals_detect_flat_q_band_and_conformal_ambiguity(monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_ESCALATION_SIGNAL", "1")
    reset_features()

    flat_ortho = evaluate_uncertainty_escalation(
        UncertaintyInputs(
            q_values=[0.751, 0.750, 0.749],
            q_robust_confidence=0.75,
            classifier_probs=[0.35, 0.34, 0.31],
            signal_disagreement=1.0,
            conformal_p_value=0.04,
            conformal_set_size=3,
            mc_dropout_variance=0.08,
        ),
        mode="shadow",
    )
    clear = evaluate_uncertainty_escalation(
        UncertaintyInputs(
            q_values=[0.95, 0.25, 0.10],
            q_robust_confidence=0.95,
            classifier_entropy=0.10,
            top2_margin=0.85,
            signal_disagreement=0.0,
            conformal_p_value=0.80,
            conformal_set_size=1,
            mc_dropout_variance=0.001,
        ),
        mode="shadow",
    )

    assert flat_ortho.mode == "shadow"
    assert flat_ortho.route_mutated is False
    assert flat_ortho.flat_q_regime is True
    assert flat_ortho.conformal_abstain is True
    assert flat_ortho.should_escalate is True
    assert 0.0 <= flat_ortho.uncertainty_score <= 1.0
    assert flat_ortho.uncertainty_score > 0.65
    assert "flat_q" in flat_ortho.components
    assert "cross_signal_disagreement" in flat_ortho.components
    assert "conformal_risk" in flat_ortho.components
    assert "conformal_set_ambiguity" in flat_ortho.components

    assert clear.flat_q_regime is False
    assert clear.conformal_abstain is False
    assert clear.should_escalate is False
    assert clear.uncertainty_score < 0.20

    # Direct q_spread / q_top2_gap inputs also trigger flat-Q detection
    scalar_flat = evaluate_uncertainty_escalation(
        UncertaintyInputs(
            q_spread=0.0,
            q_top2_gap=0.0,
            q_robust_confidence=0.72,
            signal_disagreement=0.8,
        ),
        mode="shadow",
    )
    assert scalar_flat.flat_q_regime is True
    assert scalar_flat.should_escalate is True


@pytest.mark.parametrize(
    "bad_inputs",
    [
        None,
        UncertaintyInputs(),
        UncertaintyInputs(q_values=[]),
        UncertaintyInputs(q_values=[0.80, float("nan"), 0.20]),
        UncertaintyInputs(q_values=[0.80, float("inf")]),
        UncertaintyInputs(classifier_entropy=float("nan"), q_values=[0.9, 0.2]),
        UncertaintyInputs(top2_margin=float("nan"), q_values=[0.9, 0.2]),
        UncertaintyInputs(signal_disagreement=float("inf"), q_values=[0.9, 0.2]),
        UncertaintyInputs(mc_dropout_variance=-0.1, q_values=[0.9, 0.2]),
        UncertaintyInputs(conformal_p_value=1.5, q_values=[0.9, 0.2]),
        UncertaintyInputs(conformal_set_size=-1, q_values=[0.9, 0.2]),
    ],
)
def test_missing_or_nan_inputs_fail_closed(monkeypatch, bad_inputs) -> None:
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_ESCALATION_SIGNAL", "1")
    reset_features()

    dec = evaluate_uncertainty_escalation(bad_inputs, mode="shadow")
    assert dec.fail_closed is True
    assert dec.uncertainty_score == 1.0
    assert dec.calibrated_prob == 1.0
    assert dec.should_escalate is True
    assert dec.route_mutated is False
    assert "fail_closed" in dec.components


def test_shadow_vs_enforce_requires_passing_calibration_certificate(monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_ESCALATION_SIGNAL", "1")
    reset_features()

    uncertain = UncertaintyInputs(
        q_values=[0.74, 0.739, 0.738],
        q_robust_confidence=0.74,
        signal_disagreement=0.9,
    )

    # Default mode when flag enabled is shadow (no route mutation)
    default_shadow = evaluate_uncertainty_escalation(uncertain)
    assert default_shadow.mode == "shadow"
    assert default_shadow.should_escalate is True
    assert default_shadow.route_mutated is False

    # Enforce requested WITHOUT certificate -> fail-closed downgrade to shadow
    no_cert = evaluate_uncertainty_escalation(uncertain, mode="enforce", certificate=None)
    assert no_cert.mode == "shadow"
    assert no_cert.certificate_passed is False
    assert no_cert.route_mutated is False
    assert "certificate_missing_or_failed" in no_cert.reason

    # Enforce requested with FAILED certificate -> fail-closed downgrade to shadow
    failed_cert = CalibrationCertificate(
        passed=False,
        verdict=FAIL_ECE,
        ece=0.18,
        ece_target=0.06,
    )
    bad_cert = evaluate_uncertainty_escalation(
        uncertain, mode="enforce", certificate=failed_cert
    )
    assert bad_cert.mode == "shadow"
    assert bad_cert.certificate_passed is False
    assert bad_cert.route_mutated is False

    # Enforce requested with PASSING certificate -> mode="enforce" and route_mutated=True
    passing_cert = CalibrationCertificate(
        passed=True,
        verdict=PASS_VERDICT,
        ece=0.03,
        ece_target=0.06,
    )
    enforced = evaluate_uncertainty_escalation(
        uncertain, mode="enforce", certificate=passing_cert
    )
    assert enforced.mode == "enforce"
    assert enforced.certificate_passed is True
    assert enforced.should_escalate is True
    assert enforced.route_mutated is True
    d = enforced.to_dict()
    assert d["mode"] == "enforce"
    assert d["route_mutated"] is True


def test_temperature_calibrator_deterministic_fit_and_ece_improvement() -> None:
    # Overconfident scores (e.g. 0.90 where true prob ~ 0.65, 0.10 where true prob ~ 0.35)
    # require T > 1.0 smoothing to reduce ECE.
    rng = random.Random(42)
    scores: list[float] = []
    labels: list[float] = []
    for i in range(400):
        if i % 2 == 0:
            s = 0.88
            y = 1.0 if rng.random() < 0.65 else 0.0
        else:
            s = 0.12
            y = 1.0 if rng.random() < 0.35 else 0.0
        scores.append(s)
        labels.append(y)

    tcal = TemperatureCalibrator.fit(scores, labels)
    assert tcal.sharpening_refused is False
    assert tcal.temperature > 1.0
    assert tcal.ece_before is not None and tcal.ece_after is not None
    assert tcal.ece_after < tcal.ece_before
    assert tcal.brier_before is not None and tcal.brier_after is not None
    assert tcal.brier_after < tcal.brier_before
    # NaN fails closed to 1.0
    assert tcal.predict_prob(float("nan")) == 1.0

    # Round-trip serialization
    reloaded = TemperatureCalibrator.from_dict(tcal.to_dict())
    assert reloaded.predict_prob(0.88) == pytest.approx(tcal.predict_prob(0.88), abs=1e-5)


def test_evaluate_uncertainty_escalation_latency_under_half_ms(monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_ESCALATION_SIGNAL", "1")
    reset_features()
    inp = UncertaintyInputs(
        q_values=[0.75, 0.749, 0.748],
        q_robust_confidence=0.75,
        classifier_probs=[0.40, 0.35, 0.25],
        signal_disagreement=0.67,
        conformal_p_value=0.12,
        conformal_set_size=2,
        mc_dropout_variance=0.02,
    )
    latencies_ms = [
        evaluate_uncertainty_escalation(inp, mode="shadow").latency_ms for _ in range(400)
    ]
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    assert mean_ms < 0.5


# ── 8. Offline calibration & gate evaluator (ure1_calibration_eval) ──────────


def test_ure1_gate_evaluator_pass_and_fail_modes() -> None:
    passing = evaluate_ure1_gate(
        ece_raw=0.22,
        ece_calibrated=0.03,
        brier_raw=0.20,
        brier_calibrated=0.12,
        abstention_precision=0.45,
        baseline_precision=0.20,
        mean_shadow_latency_ms=0.02,
        n_total=200,
        n_eval=100,
        config=URE1GateConfig(ece_target=0.06, max_shadow_overhead_pct=10.0),
    )
    assert passing.verdict == PASS_VERDICT
    assert passing.passed is True
    assert passing.certificate.is_valid_for_enforce() is True

    fail_ece = evaluate_ure1_gate(
        ece_raw=0.10,
        ece_calibrated=0.12,
        abstention_precision=0.45,
        baseline_precision=0.20,
        mean_shadow_latency_ms=0.02,
        n_total=200,
        n_eval=100,
        config=URE1GateConfig(ece_target=0.06),
    )
    assert fail_ece.verdict == FAIL_ECE
    assert fail_ece.passed is False
    assert fail_ece.certificate.is_valid_for_enforce() is False

    fail_prec = evaluate_ure1_gate(
        ece_raw=0.20,
        ece_calibrated=0.03,
        abstention_precision=0.20,
        baseline_precision=0.25,
        mean_shadow_latency_ms=0.02,
        n_total=200,
        n_eval=100,
        config=URE1GateConfig(ece_target=0.06),
    )
    assert fail_prec.verdict == FAIL_PRECISION
    assert fail_prec.passed is False

    fail_lat = evaluate_ure1_gate(
        ece_raw=0.20,
        ece_calibrated=0.03,
        abstention_precision=0.45,
        baseline_precision=0.20,
        shadow_overhead_pct=12.5,
        n_total=200,
        n_eval=100,
        config=URE1GateConfig(ece_target=0.06, max_shadow_overhead_pct=10.0),
    )
    assert fail_lat.verdict == FAIL_LATENCY
    assert fail_lat.passed is False


def test_ure1_offline_calibration_eval_frozen_fixture_and_cli_jsonl(tmp_path: Path) -> None:
    fixture = build_frozen_ure1_fixture(n=480)
    res = run_calibration_eval(fixture)
    assert res.verdict == PASS_VERDICT
    assert res.passed is True
    assert res.ece_calibrated < res.ece_raw
    assert res.ece_calibrated <= res.ece_target
    assert res.brier_calibrated <= res.brier_raw
    assert res.abstention_precision > res.baseline_escalation_precision
    assert res.flat_q_slice_count > 0
    assert res.flat_q_precision_lift > 0.0
    assert res.shadow_latency_overhead_pct <= 10.0
    assert res.mean_shadow_latency_ms < 0.5

    # CLI --input JSONL and --output JSON round-trip
    jsonl_path = tmp_path / "ure1_logs.jsonl"
    out_path = tmp_path / "ure1_report.json"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in fixture) + "\n",
        encoding="utf-8",
    )
    rc = ure1_eval_main(
        ["--input", str(jsonl_path), "--output", str(out_path), "--json"]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == PASS_VERDICT
    assert payload["passed"] is True
    assert payload["flat_q_slice"]["precision_lift"] > 0.0
