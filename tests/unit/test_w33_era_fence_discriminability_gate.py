import json

import pytest

from scripts.autopilot.era_fence_discriminability_gate import (
    OperatorEraBridgeWaiver,
    TrialRecord,
    evaluate_era_fence_discriminability,
)


def trial(era, scores):
    return TrialRecord(era, sum(scores) / len(scores), 100.0, scores)


@pytest.mark.parametrize("axis", ["goodput_qph", "task_rate", "tok_per_s"])
def test_cross_era_rate_refused(axis):
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.0] * 8),
        trial("E5-autopilot-speed", [1.0] * 8),
        axis=axis,
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "ERA_FENCE_MISMATCH"
    assert result.ci95 is None


def test_same_era_clear_win_passes_and_serializes_receipt():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.25] * 8),
        trial("E2", [0.5] * 8),
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    payload = json.loads(result.to_json())
    assert payload["verdict"] == "PASS"
    assert payload["incumbent_era"] == payload["candidate_era"] == "E2"
    assert payload["ci95"] == [0.25, 0.25]
    assert payload["n"] == 8


def test_ci_straddling_zero_blocks_even_positive_mean():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.5] * 8),
        trial("E2", [0.75] * 5 + [0.25] * 3),
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.mean_delta > 0
    assert result.ci95[0] < 0 < result.ci95[1]


def test_small_n_fails_closed_on_clear_observed_win():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.0] * 3),
        trial("E2", [1.0] * 3),
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.reason == "insufficient_paired_items"
    assert result.n == 3


def test_variance_ceiling_blocks_clear_observed_win():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.0] * 8),
        trial("E2", [0.25, 0.75] * 4),
        min_discriminable_n=8,
        variance_ceiling=0.01,
    )
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.reason == "variance_above_ceiling"


def test_operator_waiver_is_scoped_to_the_era_pair_and_axis():
    incumbent = trial("E2", [0.0] * 8)
    candidate = trial("E5-autopilot-speed", [1.0] * 8)
    waiver = OperatorEraBridgeWaiver("E2", "E5-autopilot-speed", "task_rate", "operator-42")
    result = evaluate_era_fence_discriminability(
        incumbent,
        candidate,
        axis="task_rate",
        operator_era_bridge_waiver=waiver,
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "PASS"
    assert result.waiver_ref == "operator-42"
    result = evaluate_era_fence_discriminability(
        incumbent,
        candidate,
        axis="tok_per_s",
        operator_era_bridge_waiver=waiver,
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "ERA_FENCE_MISMATCH"


# ── live caller: SafetyGate.update_baseline ──────────────────────────────────


def _live_gate(tmp_path, monkeypatch):
    from tests.unit.test_safety_gate_quality_measured import _eligible_gate

    return _eligible_gate(tmp_path, monkeypatch)


def _w33(inc_era, cand_era, inc_scores, cand_scores, **kw):
    from scripts.autopilot.safety_gate import W33GateInputs

    return W33GateInputs(
        trial(inc_era, inc_scores),
        trial(cand_era, cand_scores),
        min_discriminable_n=8,
        variance_ceiling=0.25,
        **kw,
    )


def _promote(g, w33):
    from tests.unit.test_safety_gate_quality_measured import _result

    return g.update_baseline(_result(quality=2.9, quality_measured=True, tier=2), w33_inputs=w33)


def test_live_caller_same_era_pass_promotes_with_receipt(tmp_path, monkeypatch):
    g = _live_gate(tmp_path, monkeypatch)
    out = _promote(g, _w33("E2", "E2", [0.25] * 8, [0.5] * 8))
    assert out.updated, out.reason
    assert out.w33_gate["verdict"] == "PASS"
    assert g.baseline.quality_for_tier(2, strict=True) == pytest.approx(2.9)


def test_live_caller_cross_era_rate_axis_fenced(tmp_path, monkeypatch):
    g = _live_gate(tmp_path, monkeypatch)
    before = g.baseline.quality_for_tier(2, strict=True)
    out = _promote(g, _w33("E2", "E5-autopilot-speed", [0.0] * 8, [1.0] * 8))
    assert not out.updated
    assert out.refusal_code == "refused_w33_era_fence_mismatch"
    assert out.w33_gate["verdict"] == "ERA_FENCE_MISMATCH"
    assert g.baseline.quality_for_tier(2, strict=True) == before


def test_live_caller_indistinguishable_blocked(tmp_path, monkeypatch):
    g = _live_gate(tmp_path, monkeypatch)
    out = _promote(g, _w33("E2", "E2", [0.5] * 4, [0.6] * 4))
    assert not out.updated
    assert out.refusal_code == "refused_w33_indistinguishable"
    assert out.w33_gate["reason"] == "insufficient_paired_items"


def test_live_caller_without_w33_inputs_unchanged(tmp_path, monkeypatch):
    g = _live_gate(tmp_path, monkeypatch)
    out = _promote(g, None)
    assert out.updated and out.w33_gate == {}


# ── live wiring: autopilot._build_w33_gate_inputs ────────────────────────────


def _live_shapes(g, inc_era, cand_era):
    from types import SimpleNamespace

    from tests.unit.test_safety_gate_quality_measured import _result

    inc_q = 2.0
    g.baseline.eval_quality_era = inc_era
    g.baseline.autopilot_speed_era = "S1"
    g._eval_quality_era = cand_era
    g._autopilot_speed_era = "S1"

    def qr(v):
        return [{"qid": f"q{i}", "correct": v} for i in range(8)]

    entry = SimpleNamespace(tier=2, quality=inc_q, speed=90.0, eval_details={"question_results": qr(0.25)})
    journal = SimpleNamespace(all_entries=lambda: [entry])
    res = _result(quality=2.9, quality_measured=True, tier=2)
    res.question_results = qr(0.5)
    return res, {"question_results": qr(0.5)}, journal


def test_build_inputs_same_era_promotes(tmp_path, monkeypatch):
    from scripts.autopilot.autopilot import _build_w33_gate_inputs
    from scripts.autopilot.safety_gate import W33GateInputs

    g = _live_gate(tmp_path, monkeypatch)
    res, row, journal = _live_shapes(g, "E2", "E2")
    g.baseline.baselines_by_tier = {2: 2.0}  # incumbent visible to the builder only
    w33 = _build_w33_gate_inputs(g, res, row, journal)
    g.baseline.baselines_by_tier = {}  # first-promotion path keeps the archive guard out
    assert isinstance(w33, W33GateInputs)
    out = g.update_baseline(res, w33_inputs=w33)
    assert out.updated, out.reason
    assert out.w33_gate["verdict"] == "PASS"


def test_build_inputs_cross_era_refuses(tmp_path, monkeypatch):
    from scripts.autopilot.autopilot import _build_w33_gate_inputs

    g = _live_gate(tmp_path, monkeypatch)
    res, row, journal = _live_shapes(g, "E1", "E2")
    g.baseline.baselines_by_tier = {2: 2.0}
    w33 = _build_w33_gate_inputs(g, res, row, journal)
    g.baseline.baselines_by_tier = {}
    g._eval_quality_era = None  # isolate W-33 from the older quality re-baseline hold
    out = g.update_baseline(res, w33_inputs=w33)
    assert not out.updated
    assert out.refusal_code == "refused_w33_era_fence_mismatch"


def test_build_inputs_kill_switch(tmp_path, monkeypatch):
    from scripts.autopilot.autopilot import _build_w33_gate_inputs

    g = _live_gate(tmp_path, monkeypatch)
    res, row, journal = _live_shapes(g, "E2", "E2")
    monkeypatch.setenv("AUTOPILOT_W33_GATE", "0")
    assert _build_w33_gate_inputs(g, res, row, journal) is None


def test_all_live_update_baseline_call_sites_pass_w33_inputs():
    import re
    from pathlib import Path

    src = Path("scripts/autopilot/autopilot.py").read_text()
    calls = [m.start() for m in re.finditer(r"gate\.update_baseline\(\n", src)]
    assert len(calls) == 3
    for pos in calls:
        assert "w33_inputs=" in src[pos : pos + 500]
