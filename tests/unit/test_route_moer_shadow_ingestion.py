import logging
from unittest.mock import Mock

import numpy as np
import pytest

from orchestration.repl_memory.hybrid_router import HybridRouter
from src.api.services.routing_models import load_moer_shadow_scorer
from src.routing.moer_features import (
    FEATURE_DIM,
    N_EXPERTS,
    N_LAYERS,
    extract_prefill_moer,
)


@pytest.fixture
def router():
    retriever = Mock()
    retriever.retrieve_for_routing.return_value = []
    retriever.should_use_learned.return_value = False
    retriever.evaluate_risk_gate.return_value = {"enforced": False}
    retriever.get_effective_confidence_threshold.return_value = 0.3
    rules = Mock()
    rules.route.return_value = ["frontdoor"]
    rules.route_with_mode.return_value = (["frontdoor"], "direct")
    return HybridRouter(retriever, rules, moer_shadow_scorer=Mock())


def test_prefill_logits_to_router_metadata(router):
    logits = np.zeros((N_LAYERS, 2, N_EXPERTS), dtype=np.float32)
    logits[1, 0, 3] = np.log(257)
    scorer = router._moer_shadow_scorer
    scorer.score.return_value = (np.array([0, 0.5, 0, 0]), np.array([0, 0.75, 0, 0]))

    decision = router.route(
        {"objective": "prompt", "metadata": {"moer_prefill": {"gate_logits": logits.tolist()}}}
    )

    assert decision == (["frontdoor"], "rules")
    prompt, vector = scorer.score.call_args.args
    assert prompt == "prompt"
    assert vector.shape == (FEATURE_DIM,)
    assert vector[0] == pytest.approx((1 / N_EXPERTS) ** 0.5)
    assert vector[N_EXPERTS + 3] == pytest.approx(((257 / 512 + 1 / 256) / 2) ** 0.5)
    assert np.square(vector.reshape(N_LAYERS, N_EXPERTS)).sum(axis=1) == pytest.approx(
        np.ones(N_LAYERS)
    )
    assert router.last_decision_meta["moer_shadow"] == {
        "baseline_choice": "frontdoor",
        "shadow_choice": "frontdoor",
        "agreement": True,
        "score_delta": 0.25,
        "moer_available": True,
        "fallback_reason": None,
        "text_only_choice": "frontdoor",
    }


@pytest.mark.parametrize(
    ("context", "reason"),
    [
        ({}, "missing_features"),
        ({"moer_prefill": None}, "malformed_features"),
        ({"moer_prefill": {"vector": ["bad"]}}, "malformed_features"),
        ({"moer_prefill": {"vector": [0.0625] * (FEATURE_DIM - 1)}}, "invalid_feature_shape"),
        ({"moer_prefill": {"gate_logits": [[[0.0] * N_EXPERTS]]}}, "invalid_feature_shape"),
        ({"moer_prefill": {"vector": [0.0] * FEATURE_DIM}}, "invalid_feature_normalization"),
        (
            {"moer_prefill": {"vector": [0.0625] * (FEATURE_DIM - 1) + [np.nan]}},
            "nonfinite_features",
        ),
        (
            {"moer_prefill": {"vector": [0.0625] * (FEATURE_DIM - 1) + [np.inf]}},
            "nonfinite_features",
        ),
    ],
)
def test_missing_or_invalid_features_preserve_live_route(router, context, reason):
    assert router.route_with_mode({"objective": "prompt", **context}) == (
        ["frontdoor"],
        "rules",
        "direct",
    )
    assert router.last_decision_meta["moer_shadow"] == {
        "baseline_choice": "frontdoor",
        "shadow_choice": None,
        "agreement": None,
        "score_delta": None,
        "moer_available": False,
        "fallback_reason": reason,
        "text_only_choice": None,
    }
    router._moer_shadow_scorer.score.assert_not_called()


def test_matched_batch_has_zero_live_route_changes(router):
    rows = [
        ([0.25, 0.5, 0, 0], [0.25, 0.75, 0, 0]),
        ([0.25, 0.5, 0, 0], [0.875, 0.25, 0, 0]),
        ([0, 0.875, 0.25, 0], [0, 0.625, 0.25, 0]),
    ]
    router._moer_shadow_scorer.score.side_effect = [
        (np.array(text), np.array(stacked)) for text, stacked in rows
    ]
    comparisons = []
    for i in range(len(rows)):
        task = {"objective": f"prompt {i}"}
        baseline = router.route(task)
        task["moer_prefill"] = {"vector": [0.0625] * FEATURE_DIM}
        assert router.route(task) == baseline == (["frontdoor"], "rules")
        trace = router.last_decision_meta["moer_shadow"]
        comparisons.append((trace["shadow_choice"], trace["agreement"], trace["score_delta"]))
    assert comparisons == [
        ("frontdoor", True, 0.25),
        ("worker_fast", False, 0.625),
        ("frontdoor", True, -0.25),
    ]
    assert [call.args[0] for call in router._moer_shadow_scorer.score.call_args_list] == [
        "prompt 0",
        "prompt 1",
        "prompt 2",
    ]


def test_runtime_scorer_fits_matched_capture_without_validation(tmp_path, router):
    path = tmp_path / "moer_dm.npz"
    vector = np.full(FEATURE_DIM, 0.0625, dtype=np.float32)
    np.savez(
        path,
        X=np.array([vector] * 4 + [np.full(FEATURE_DIM, np.nan)]),
        prompts=np.array(["quick", "route", "code", "plan", "heldout"]),
        valid=[True] * 5,
        is_val=[False] * 4 + [True],
        y=np.array([0, 1, 2, 3, 99]),
    )
    scorer = load_moer_shadow_scorer(
        logging.getLogger(__name__), {"ORCHESTRATOR_MOER_SHADOW_CAPTURE_PATH": str(path)}
    )
    assert scorer is not None
    extracted, reason = extract_prefill_moer({"moer_prefill": {"vector": vector}})
    assert reason is None
    text, stacked = scorer.score("code", extracted)
    assert text.argmax() == stacked.argmax() == 2
    np.testing.assert_array_equal(text, stacked)

    router._moer_shadow_scorer = scorer
    assert router.route({"objective": "code", "moer_prefill": {"vector": vector}}) == (
        ["frontdoor"],
        "rules",
    )
    trace = router.last_decision_meta["moer_shadow"]
    assert trace["shadow_choice"] == trace["text_only_choice"] == "coder_escalation"
    assert trace["agreement"] is False
    assert trace["score_delta"] == 0.0


def test_scoring_failure_preserves_routing(router):
    router._moer_shadow_scorer.score.side_effect = RuntimeError("shadow failed")
    assert router.route(
        {"objective": "prompt", "moer_prefill": {"vector": [0.0625] * FEATURE_DIM}}
    ) == (["frontdoor"], "rules")
    trace = router.last_decision_meta["moer_shadow"]
    assert trace["moer_available"] is True
    assert trace["fallback_reason"] == "scoring_failed"
    assert trace["shadow_choice"] is None
