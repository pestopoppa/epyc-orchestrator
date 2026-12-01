"""Serial unit tests for W-23 (AP-27 EvalTower T0/T1/T2 RLVR Verifiers)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUTOPILOT_DIR = ROOT / "scripts" / "autopilot"
if str(AUTOPILOT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOPILOT_DIR))

from eval_tower import QuestionResult  # noqa: E402
from safety_gate import Baseline, EvalResult, SafetyGate  # noqa: E402
from src.autopilot_core.rlvr_verifiers import (  # noqa: E402
    RLVR_VERIFIER_SCHEMA_VERSION,
    EvalTowerRLVRVerifier,
    RLVRRewardSignal,
    RLVRVerifierConfig,
    rlvr_verifiers_enabled,
    verify_eval_result,
    verify_t0_result,
    verify_t1_result,
    verify_t2_result,
)
from src.features import Features, reset_features, set_features  # noqa: E402
from src.flag_env import reset_cache as reset_flag_env_cache  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOPILOT_RLVR_VERIFIERS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_RLVR_VERIFIERS", raising=False)
    reset_flag_env_cache()
    reset_features()
    yield
    reset_flag_env_cache()
    reset_features()


def _make_eval_result(
    *,
    tier: int = 1,
    quality: float = 2.4,
    speed: float = 20.0,
    reliability: float = 1.0,
    ece: float = 0.05,
    auroc: float = 0.85,
    confidence_is_real: bool | None = True,
    scoring_method: str = "code_execution",
    question_results: list | None = None,
    per_suite_quality: dict[str, float] | None = None,
    infra_failed_count: int = 0,
    task_failed_count: int = 0,
    scoring_failed_count: int = 0,
    quality_measured: bool = True,
    n_exogenous_unrecovered: int = 0,
) -> EvalResult:
    details: dict = {}
    if confidence_is_real is not None:
        details["confidence_is_real"] = confidence_is_real
        details["scoring_method"] = scoring_method
    rows = question_results if question_results is not None else []
    return EvalResult(
        tier=tier,
        quality=quality,
        speed=speed,
        cost=0.3,
        reliability=reliability,
        per_suite_quality=per_suite_quality or {"coder": quality},
        n_questions=len(rows),
        question_results=rows,
        details=details,
        infra_failed_count=infra_failed_count,
        task_failed_count=task_failed_count,
        scoring_failed_count=scoring_failed_count,
        quality_measured=quality_measured,
        n_exogenous_unrecovered=n_exogenous_unrecovered,
        ece=ece,
        auroc=auroc,
    )


def test_flag_defaults_false_and_respects_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Features().autopilot_rlvr_verifiers is False
    assert rlvr_verifiers_enabled() is False

    set_features(Features(autopilot_rlvr_verifiers=True))
    assert rlvr_verifiers_enabled() is True
    reset_features()
    assert rlvr_verifiers_enabled() is False

    monkeypatch.setenv("AUTOPILOT_RLVR_VERIFIERS", "1")
    reset_flag_env_cache()
    assert rlvr_verifiers_enabled() is True


def test_t0_binary_sentinel_verifier() -> None:
    passed = verify_t0_result(_make_eval_result(tier=0, quality=2.5, reliability=0.95))
    failed_q = verify_t0_result(_make_eval_result(tier=0, quality=2.1, reliability=1.0))
    failed_rel = verify_t0_result(_make_eval_result(tier=0, quality=3.0, reliability=0.85))

    assert isinstance(passed, RLVRRewardSignal)
    assert passed.schema_version == RLVR_VERIFIER_SCHEMA_VERSION
    assert passed.verifier_name == "t0_binary_sentinel_verifier"
    assert passed.reward_signal == "binary_outcome"
    assert passed.passed is True
    assert passed.scalar_reward == 1.0
    assert passed.fail_closed_masked is False
    assert passed.components.infra_mask == 1.0

    assert failed_q.passed is False
    assert failed_q.scalar_reward == 0.0
    assert failed_rel.passed is False
    assert failed_rel.scalar_reward == 0.0


def test_t1_calibrated_continuous_verifier_and_confidence_gates() -> None:
    real = verify_t1_result(
        _make_eval_result(
            tier=1,
            quality=2.4,
            speed=20.0,
            reliability=0.95,
            ece=0.05,
            auroc=0.85,
            confidence_is_real=True,
            scoring_method="code_execution",
        ),
        baseline={"quality": 2.4, "speed": 20.0},
    )
    stub = verify_t1_result(
        _make_eval_result(
            tier=1,
            quality=2.4,
            speed=20.0,
            reliability=0.95,
            ece=0.05,
            auroc=0.85,
            confidence_is_real=False,
            scoring_method="code_execution",
        ),
        baseline={"quality": 2.4, "speed": 20.0},
    )
    math_only = verify_t1_result(
        _make_eval_result(
            tier=1,
            quality=2.4,
            speed=20.0,
            reliability=0.95,
            ece=0.05,
            auroc=0.85,
            confidence_is_real=True,
            scoring_method="math_verify",
        ),
        baseline={"quality": 2.4, "speed": 20.0},
    )

    assert real.verifier_name == "t1_calibrated_continuous_verifier"
    assert real.reward_signal == "calibrated_continuous"
    assert real.passed is True
    assert 0.0 <= real.scalar_reward <= 1.0
    assert real.components.calibration == pytest.approx(0.95)
    assert real.components.discrimination == pytest.approx(0.85)
    assert real.components.speed == pytest.approx(1.0)
    assert real.scalar_reward > stub.scalar_reward

    assert stub.components.calibration == 0.0
    assert stub.components.discrimination == 0.0
    assert "confidence_not_real" in stub.blockers

    assert math_only.components.calibration == 0.0
    assert math_only.components.discrimination == 0.0
    assert "calibration_domain_observational" in math_only.blockers


def test_t2_process_attributed_supports_question_result_dataclasses_and_dicts() -> None:
    q1 = QuestionResult(
        question_id="q1",
        suite="coder",
        prompt="secret prompt",
        expected="secret expected",
        qid="q1",
        answer="secret answer",
        correct=True,
        tokens_generated=40,
        elapsed_s=1.0,
        confidence=0.9,
        confidence_source="completion_probabilities_geomean",
    )
    q2 = QuestionResult(
        question_id="q2",
        suite="coder",
        prompt="p2",
        expected="e2",
        qid="q2",
        answer="a2",
        correct=False,
        partial=True,
        tokens_generated=30,
        elapsed_s=1.5,
        confidence=0.4,
        confidence_source="completion_probabilities_geomean",
    )
    res_dc = _make_eval_result(tier=2, quality=1.5, reliability=1.0, question_results=[q1, q2])
    sig_dc = verify_t2_result(res_dc)

    dict_rows = [
        {
            "qid": "q1",
            "suite": "coder",
            "correct": True,
            "disposition": "scored",
            "tokens_generated": 40,
            "elapsed_s": 1.0,
            "confidence": 0.9,
            "confidence_source": "completion_probabilities_geomean",
        },
        {
            "qid": "q2",
            "suite": "coder",
            "correct": False,
            "disposition": "scored",
            "partial": True,
            "tokens_generated": 30,
            "elapsed_s": 1.5,
            "confidence": 0.4,
            "confidence_source": "completion_probabilities_geomean",
        },
    ]
    res_dict = _make_eval_result(tier=2, quality=1.5, reliability=1.0, question_results=dict_rows)
    sig_dict = verify_t2_result(res_dict)

    assert sig_dc.verifier_name == "t2_process_attributed_verifier"
    assert sig_dc.reward_signal == "process_attributed"
    assert sig_dc.components.process_integrity == 0.5
    assert sig_dc.question_count == 2
    assert sig_dc.scored_count == 2
    assert sig_dc.input_digest == sig_dict.input_digest
    assert sig_dc.output_digest == sig_dict.output_digest

    # Prompt/expected/answer text must never leak into serialized output.
    serialized = json.dumps(sig_dc.as_dict(), allow_nan=False)
    assert "secret prompt" not in serialized
    assert "secret expected" not in serialized
    assert "secret answer" not in serialized

    missing_rows = verify_t2_result(_make_eval_result(tier=2, quality=2.0, reliability=1.0, question_results=[]))
    assert missing_rows.passed is False
    assert "question_results_missing" in missing_rows.blockers


def test_fail_closed_reliability_and_infra_mask_zeros_reward() -> None:
    unmeasured = verify_eval_result(_make_eval_result(tier=1, quality=0.0, quality_measured=False))
    assert unmeasured.fail_closed_masked is True
    assert unmeasured.components.infra_mask == 0.0
    assert unmeasured.scalar_reward == 0.0
    assert unmeasured.passed is False
    assert "quality_not_measured" in unmeasured.mask_reasons

    low_rel = verify_eval_result(_make_eval_result(tier=1, quality=2.8, reliability=0.5))
    assert low_rel.fail_closed_masked is True
    assert low_rel.components.infra_mask == 0.0
    assert low_rel.scalar_reward == 0.0
    assert "reliability_below_floor" in low_rel.mask_reasons

    infra_row = QuestionResult(
        question_id="q_err",
        suite="coder",
        prompt="p",
        expected="e",
        qid="q_err",
        error="read_timeout",
        disposition="infra_failed",
    )
    infra_res = verify_eval_result(
        _make_eval_result(tier=2, quality=2.5, reliability=0.9, question_results=[infra_row])
    )
    assert infra_res.fail_closed_masked is True
    assert infra_res.components.infra_mask == 0.0
    assert infra_res.scalar_reward == 0.0
    assert "infra_error_present" in infra_res.mask_reasons

    exog = verify_eval_result(_make_eval_result(tier=1, quality=2.5, n_exogenous_unrecovered=1))
    assert exog.fail_closed_masked is True
    assert exog.scalar_reward == 0.0
    assert "exogenous_unrecovered" in exog.mask_reasons

    nan_q = verify_eval_result(_make_eval_result(tier=1, quality=float("nan"), ece=float("nan")))
    assert nan_q.fail_closed_masked is True
    assert nan_q.scalar_reward == 0.0
    assert "quality_missing_or_nonfinite" in nan_q.mask_reasons
    # Strict JSON serialization succeeds despite NaN inputs.
    json.dumps(nan_q.as_dict(), allow_nan=False)


def test_regression_penalty_and_bounded_rewards() -> None:
    baseline = Baseline(
        quality=2.4,
        frontdoor_speed=20.0,
        per_suite_quality={"coder": 2.4, "math": 2.4},
        baselines_by_tier={1: 2.4},
        per_suite_quality_by_tier={1: {"coder": 2.4, "math": 2.4}},
    )
    no_reg = verify_eval_result(
        _make_eval_result(tier=1, quality=2.35, speed=20.0, per_suite_quality={"coder": 2.35, "math": 2.35}),
        baseline=baseline,
    )
    regressed = verify_eval_result(
        _make_eval_result(tier=1, quality=1.5, speed=20.0, per_suite_quality={"coder": 1.5, "math": 2.4}),
        baseline=baseline,
    )
    suite_reg = verify_eval_result(
        _make_eval_result(tier=1, quality=2.35, speed=20.0, per_suite_quality={"coder": 1.2, "math": 2.4}),
        baseline=baseline,
    )

    assert no_reg.components.regression_penalty == 0.0
    assert no_reg.passed is True

    assert regressed.components.regression_penalty > 0.0
    assert regressed.passed is False
    assert regressed.scalar_reward < no_reg.scalar_reward
    assert 0.0 <= regressed.scalar_reward <= 1.0

    assert suite_reg.components.regression_penalty > 0.0
    assert suite_reg.passed is False


def test_reproducible_sha256_digests_and_tier_validation() -> None:
    verifier = EvalTowerRLVRVerifier(RLVRVerifierConfig(baseline_speed_tps=20.0))
    res = _make_eval_result(tier=1, quality=2.4, speed=25.0)
    s1 = verifier.verify(res)
    s2 = verifier.verify(res)
    s3 = verifier.verify(_make_eval_result(tier=1, quality=2.1, speed=25.0))

    assert len(s1.input_digest) == 64
    assert len(s1.output_digest) == 64
    assert s1.input_digest == s2.input_digest
    assert s1.output_digest == s2.output_digest
    assert s1.input_digest != s3.input_digest
    assert s1.output_digest != s3.output_digest

    # Speed component is bounded at 1.0 even when candidate exceeds baseline speed.
    assert s1.components.speed == 1.0

    with pytest.raises(ValueError, match="tier must be >= 0"):
        verifier.verify(SimpleNamespace(tier=-1, quality=1.0, reliability=1.0))


def test_safety_gate_accept_path_unchanged_off_and_attaches_only_when_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = Baseline(
        quality=2.0,
        frontdoor_speed=10.0,
        per_suite_quality={"coder": 2.0},
        baselines_by_tier={1: 2.0},
        per_suite_quality_by_tier={1: {"coder": 2.0}},
    )
    b_off = tmp_path / "b_off.yaml"
    baseline.save(b_off)
    gate_off = SafetyGate(baseline_path=b_off)
    gate_off.baseline = baseline
    res_off = _make_eval_result(tier=1, quality=2.4, speed=15.0, per_suite_quality={"coder": 2.4})

    called = False

    def _boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("verifier must not run when autopilot_rlvr_verifiers is OFF")

    monkeypatch.setattr("safety_gate.EvalTowerRLVRVerifier.verify", _boom)
    verdict_off = gate_off.check(res_off)
    assert called is False
    assert verdict_off.passed is True
    assert verdict_off.rlvr is None

    # Restore and test flag ON: verdict.rlvr is attached, accept/reject verdict stays identical.
    monkeypatch.undo()
    monkeypatch.setenv("AUTOPILOT_RLVR_VERIFIERS", "1")
    reset_flag_env_cache()

    b_on = tmp_path / "b_on.yaml"
    baseline.save(b_on)
    gate_on = SafetyGate(baseline_path=b_on)
    gate_on.baseline = baseline
    res_on = _make_eval_result(tier=1, quality=2.4, speed=15.0, per_suite_quality={"coder": 2.4})
    verdict_on = gate_on.check(res_on)

    assert verdict_on.passed == verdict_off.passed
    assert verdict_on.violations == verdict_off.violations
    assert verdict_on.categories == verdict_off.categories
    assert isinstance(verdict_on.rlvr, dict)
    assert verdict_on.rlvr["schema_version"] == RLVR_VERIFIER_SCHEMA_VERSION
    assert len(verdict_on.rlvr["input_digest"]) == 64
    assert len(verdict_on.rlvr["output_digest"]) == 64
