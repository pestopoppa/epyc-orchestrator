"""Wave P: combined {"autopilot_actions": [...], "autopilot_rationale": {...}} unwrap."""

import json

import pytest

from scripts.autopilot.controller_io import (
    extract_action,
    extract_action_with_repair,
    extract_rationale,
    extract_rationale_with_repair,
)

ACTION = {"type": "numeric_trial", "surface": "monitor"}
RAT = {"falsifier": "score drops below baseline", "vidya_claim_ids": ["c1"], "rubric_scores": {"info_gain": 4}}
COMBINED = {"autopilot_actions": [ACTION], "autopilot_rationale": RAT}


def _boom(*a, **k):
    raise AssertionError("repair completer must not be called")


FENCED = "Plan:\n```json\n" + json.dumps(COMBINED) + "\n```\n"
BARE = "Here: " + json.dumps(COMBINED) + " done"
RAW_ONLY = json.dumps(COMBINED)
SINGLE = "```json\n" + json.dumps({"autopilot_action": ACTION, "autopilot_rationale": RAT}) + "\n```"
TAGGED = "```json:autopilot_actions\n" + json.dumps(COMBINED) + "\n```"


@pytest.mark.parametrize("text", [FENCED, BARE, RAW_ONLY, SINGLE, TAGGED])
def test_action_unwrapped(text):
    assert extract_action(text) == ACTION
    r = extract_action_with_repair(text, complete=_boom)
    assert r.value == ACTION and r.status == "parsed"


@pytest.mark.parametrize("text", [FENCED, BARE, RAW_ONLY, SINGLE])
def test_rationale_unwrapped(text):
    out = extract_rationale(text)
    assert out["falsifier"] == RAT["falsifier"]
    assert out["vidya_claim_ids"] == ["c1"]
    assert out["rubric_scores"] == {"info_gain": 4}
    r = extract_rationale_with_repair(text, complete=_boom)
    assert r.value == out and r.status == "parsed"


def test_tagged_rationale_wrapper():
    text = "```json:autopilot_rationale\n" + json.dumps({"autopilot_rationale": RAT}) + "\n```"
    assert extract_rationale(text)["falsifier"] == RAT["falsifier"]


def test_separate_blocks_still_work():
    text = (
        "```json:autopilot_actions\n" + json.dumps([ACTION]) + "\n```\n"
        "```json:autopilot_rationale\n" + json.dumps(RAT) + "\n```"
    )
    assert extract_action(text) == ACTION
    assert extract_rationale(text)["falsifier"] == RAT["falsifier"]


def test_absent_defaults():
    assert extract_action("just prose") is None
    assert extract_rationale("just prose") == {"falsifier": "", "rubric_scores": {}}
    r = extract_rationale_with_repair("just prose", complete=_boom)
    assert r.value == {"falsifier": "", "rubric_scores": {}} and r.status == "parsed"
