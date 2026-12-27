import pytest

from src.typed_decisions import decision_backend_pin as pin
from src.typed_decisions.native import native_candidate_probabilities

MODEL = "knowline-4b-gen5.5"
ROUTE = "pre_routing/route_tier"
THINKING = "pre_routing/thinking_tier"
TEMPERATURES = {
    ROUTE: 2.6736,
    THINKING: 8.8600,
    "post_frontdoor/decision": 3.6283,
    "post_specialist/decision": 3.8813,
    "fast_worker_gate/decision": 2.6626,
}


def test_pinned_temperatures_and_provenance():
    assert pin.KNOWLINE_FOLDED_NORM_TEMPERATURES[MODEL] == 1.50
    assert pin.KNOWLINE_PER_EDGE_SCALAR_TEMPERATURES[MODEL] == TEMPERATURES
    provenance = pin.KNOWLINE_PER_EDGE_TEMP_PROVENANCE
    assert provenance["source"] == "EIR@b50db2b5b"
    assert provenance["artifact"] == "V141-DM-LORA-V4-T4-HOLDOUT-PROMOTE-1"
    assert provenance["qid_count"] == 60
    assert provenance["validation"] == "live GPU :8198 A/B"
    assert provenance["calibration_sha256"] == (
        "82bcaf1d0e43bb8bbb246716aefb16b29207544393bf81d60bc28e278ca8dc44"
    )


@pytest.mark.parametrize(("edge", "target"), TEMPERATURES.items())
def test_residual_scaling_matches_raw_scaling(edge, target):
    assert pin.resolve_knowline_edge_temperature(MODEL, edge) == pytest.approx(target / 1.50)
    assert pin.resolve_knowline_edge_temperature(MODEL, edge, folded_norm_applied=False) == target
    raw_logits = {"a": 0.1, "b": 3.0, "c": -2.0}
    folded_logits = {key: value / 1.50 for key, value in raw_logits.items()}
    assert pin.apply_knowline_edge_temperature(folded_logits, MODEL, edge) == pytest.approx(
        pin.apply_knowline_edge_temperature(raw_logits, MODEL, edge, folded_norm_applied=False)
    )


def test_fallbacks_and_native_opt_in():
    assert pin.resolve_knowline_edge_temperature(MODEL, "unknown") == 1.0
    assert (
        pin.resolve_knowline_edge_temperature(MODEL, "unknown", folded_norm_applied=False) == 1.50
    )
    assert pin.resolve_knowline_edge_temperature("unknown", ROUTE, folded_norm_applied=False) == 1.0
    logits = {"a": 0.0, "b": 2.0}
    baseline = native_candidate_probabilities(logits, MODEL)
    assert baseline == pin.apply_knowline_edge_temperature(logits, MODEL, "unknown")
    assert native_candidate_probabilities(logits, MODEL, folded_norm_applied=False) == baseline
    calibrated = native_candidate_probabilities(logits, MODEL, edge_family=ROUTE)
    assert calibrated == pin.apply_knowline_edge_temperature(logits, MODEL, ROUTE)
    assert calibrated["b"] < baseline["b"]


@pytest.mark.parametrize("edge", [ROUTE, THINKING])
def test_calibration_reduces_ece_with_exact_argmax_parity(edge):
    logits = {"b": 998.0, "a": 1000.0}
    labels = ["a", "a", "b"]
    baseline = pin.apply_knowline_edge_temperature(logits, MODEL, None)
    calibrated = pin.apply_knowline_edge_temperature(logits, MODEL, edge)
    accuracy = labels.count("a") / len(labels)
    for probabilities in (baseline, calibrated):
        predicted = max(probabilities, key=probabilities.__getitem__)
        assert predicted == max(logits, key=logits.__getitem__)
        assert labels.count(predicted) / len(labels) == accuracy
        assert sum(probabilities.values()) == pytest.approx(1.0)
    # Every sample shares the same confidence and occupies one ECE bin.
    assert abs(calibrated["a"] - accuracy) < abs(baseline["a"] - accuracy)


@pytest.mark.parametrize(("lower", "winner"), [(0.0, 1e-20), (1.0, 1.0)])
def test_argmax_ties_preserve_raw_prediction(lower, winner):
    logits = {"first": lower, "second": winner}
    probabilities = pin.apply_knowline_edge_temperature(logits, MODEL, THINKING)
    assert max(probabilities, key=probabilities.__getitem__) == max(logits, key=logits.__getitem__)


@pytest.mark.parametrize("logits", [{}, {"a": float("nan")}, {"a": float("inf")}])
def test_invalid_logits_rejected(logits):
    with pytest.raises(ValueError, match="logits"):
        pin.apply_knowline_edge_temperature(logits, MODEL, ROUTE)


@pytest.mark.parametrize("temperature", [True, 0, -0.5, 20.01, 54.60, float("nan"), float("inf")])
def test_invalid_edge_temperature_rejected(monkeypatch, temperature):
    monkeypatch.setitem(pin.KNOWLINE_PER_EDGE_SCALAR_TEMPERATURES[MODEL], ROUTE, temperature)
    with pytest.raises(ValueError, match="temperature"):
        pin.resolve_knowline_edge_temperature(MODEL, ROUTE)


def test_manifest_filters_exact_pairs_and_preserves_order():
    flagged = {"task_id": "aime_2024-I-2", "edge": "pre_routing"}
    other_edge = {**flagged, "edge": "post_specialist", "label": "clean"}
    other_task = {**flagged, "task_id": "another"}
    rows = [other_edge, flagged, other_task, flagged, other_edge]
    manifest = {"exclusions": [flagged]}
    assert pin.validate_ekfac_prune_manifest(manifest) == {("aime_2024-I-2", "pre_routing")}
    assert pin.filter_rows_with_ekfac_manifest(iter(rows), manifest) == [
        other_edge,
        other_task,
        other_edge,
    ]
    assert pin.filter_rows_with_ekfac_manifest(rows, {"exclusions": []}) == rows


@pytest.mark.parametrize(
    "manifest",
    [
        None,
        {},
        {"excluded": []},
        {"exclusions": [], "exclude": []},
        {"exclusions": "not a list"},
        {"exclusions": [{"task_id": "a"}]},
        {"exclusions": [{"task_id": 1, "edge": "pre_routing"}]},
        {"exclusions": [{"task_id": "a", "edge": " "}]},
        {"exclusions": [{"task_id": "a", "edge": "pre_routing", "extra": False}]},
        {"exclusions": [{"task_id": "a", "edge": "pre_routing"}] * 2},
    ],
)
def test_invalid_manifests_fail_closed(manifest):
    with pytest.raises(ValueError, match="EK-FAC"):
        pin.filter_rows_with_ekfac_manifest([], manifest)


def test_invalid_training_row_fails_closed():
    with pytest.raises(ValueError, match="EK-FAC"):
        pin.filter_rows_with_ekfac_manifest([{"task_id": "a"}], {"exclusions": []})


def test_v1_ekfac_prune_manifest_schema_accepted():
    manifest = {
        "schema": "epyc.dm_lora_v4.ekfac_prune_manifest.v1",
        "source_receipt": "epyc-inference-research@d04dbf51a:data/s4-colab-wave7-t2-knowline/KNOWLINE-LAPLACE-EKFAC-1.json",
        "prune_keys": [
            {"task_id": "omniscience_Psychology_0500", "edge": "pre_routing"},
            {"task_id": "aime_2024-I-2", "edge": "pre_routing"},
            {"task_id": "physreason_cal_problem_01420_sq1", "edge": "pre_routing"},
        ],
    }
    rows = [
        {"task_id": "omniscience_Psychology_0500", "edge": "pre_routing"},
        {"task_id": "aime_2024-I-2", "edge": "pre_routing"},
        {"task_id": "ma_comp_001:coder_escalation", "edge": "post_specialist"},
    ]
    kept = pin.filter_rows_with_ekfac_manifest(rows, manifest)
    assert kept == [{"task_id": "ma_comp_001:coder_escalation", "edge": "post_specialist"}]
