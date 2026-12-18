import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.analysis.ttc_adoption_receipt import (
    TaskBucket,
    build_ttc_receipt,
    validate_ttc_receipt,
)


TEMPLATE = Path(__file__).resolve().parents[2] / "docs/templates/ttc-adoption-receipt.template.json"


def template():
    return json.loads(TEMPLATE.read_text())


def test_template_and_serialization():
    data = template()
    receipt = validate_ttc_receipt(data)
    assert json.loads(receipt.model_dump_json()) == data
    assert set(receipt.model_json_schema()["properties"]) == set(data)


def test_builder_composition_and_existing_gate():
    data = template()
    refinement = TaskBucket.model_validate_json(json.dumps(data["refinement"]))
    composition = TaskBucket.model_validate_json(json.dumps(data["composition"]))
    receipt = build_ttc_receipt(
        refinement=refinement,
        composition=composition,
        delta_threshold_pp=5.0,
        existing_ttc_gate_passed=True,
    )
    assert receipt.claim == "composition_generalization"
    assert receipt.adoption_gate_passed
    assert validate_ttc_receipt(json.loads(receipt.model_dump_json())) == receipt


@pytest.mark.parametrize("composition", [None, {}, {"n_tasks": 0}])
def test_missing_or_empty_composition_cannot_support_claim(composition):
    data = template()
    data["composition"] = composition
    data["existing_ttc_gate_passed"] = True
    data["adoption_gate_passed"] = True
    with pytest.raises(ValidationError):
        validate_ttc_receipt(data)


def test_missing_bucket_key_and_conflated_bucket_rejected():
    data = template()
    del data["composition"]
    data["combined"] = data.pop("refinement")
    with pytest.raises(ValidationError):
        validate_ttc_receipt(data)


def test_refinement_only_when_composition_fails():
    data = template()
    data["composition"].update(ttc_pass_rate=0.41, delta_pp=1.0, ci_95=[-2.0, 4.0])
    with pytest.raises(ValidationError):
        validate_ttc_receipt(data)
    refinement = TaskBucket.model_validate_json(json.dumps(data["refinement"]))
    composition = TaskBucket.model_validate_json(json.dumps(data["composition"]))
    receipt = build_ttc_receipt(
        refinement=refinement,
        composition=composition,
        delta_threshold_pp=5.0,
        existing_ttc_gate_passed=True,
    )
    assert receipt.claim == "refinement_only"
    assert receipt.adoption_gate_passed


def test_no_gain_and_external_gate_fail_closed():
    data = template()
    refinement = TaskBucket.model_validate_json(json.dumps(data["refinement"]))
    receipt = build_ttc_receipt(
        refinement=refinement,
        composition=None,
        delta_threshold_pp=20.0,
        existing_ttc_gate_passed=True,
    )
    assert receipt.claim == "no_gain" and not receipt.adoption_gate_passed
    data["adoption_gate_passed"] = True
    with pytest.raises(ValidationError):
        validate_ttc_receipt(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("n_tasks", 0),
        ("baseline_pass_rate", 1.1),
        ("delta_pp", 99.0),
        ("ci_95", [11.0, 12.0]),
        ("compute_budget_ratio", 0.0),
    ],
)
def test_invalid_metrics(field, value):
    data = template()
    data["refinement"][field] = value
    with pytest.raises(ValidationError):
        validate_ttc_receipt(data)
