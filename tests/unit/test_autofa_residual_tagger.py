import copy
import json

import pytest

from src.analysis import autofa_residual_tagger as t


def q(i, correct=False, **kw):
    d = {"qid": f"q{i}", "suite": "s", "route": "frontdoor", "correct": correct, "tools_used": 2,
         "latency_ms": 5000, "tokens_generated": 500, "scoring_method": "substring"}
    d.update(kw)
    return d


def test_primary_harness_cites_event():
    x = q(3, error=True, error_detail="[FAILED: repeated nudges at tier 5: x]", disposition="infra_failed")
    r = t.tag_event(x, 7, "T1")
    c = r["primary"]["cited_event"]
    assert r["primary"]["label"] == "harness"
    assert c["event_index"] == 7 and c["span"] == "error_detail" and "#" in c["error_signature"]


def test_primary_model_and_secondary_retained():
    x = q(1, tools_used=0, suite="agentic", confidence=0.95, latency_ms=100000)
    r = t.tag_event(x, 0, "T1")
    assert r["primary"]["label"] == "model" and r["primary"]["cited_event"]["qid"] == "q1"
    assert {"PREMATURE_SUCCESS_NO_CHECK", "LOOP_OR_BUDGET_STALL"} <= set(r["secondary_codes"])


def test_non_failure():
    assert t.tag_event(q(1, correct=True), 0, "T")["primary"]["label"] == "not_failure"


def _trials():
    disc = [q(i, scoring_method="exactX") for i in range(8)] + [q(100 + i, correct=True) for i in range(5)]
    held = [q(200, scoring_method="exactX"), q(201, scoring_method="exactX"), q(202, scoring_method="other"),
            q(203, correct=True), q(204, tools_used=0, suite="agentic", confidence=0.9)]
    return {"D": disc, "H": held}


def test_discovery_on_residual_only_declarative():
    items = t._mk({"D": _trials()["D"]})
    rules = t.discover_rules(items, min_support=5)
    assert rules and rules[0]["conditions"] == [{"field": "scoring_method", "op": "eq", "value": "exactX"}]
    json.dumps(rules)  # pure data
    assert all(c["op"] in t.OPS for r in rules for c in r["conditions"])


def test_heldout_retains_unknowns_and_nonhits():
    rep = t.compare(_trials(), ["D"], ["H"], min_support=5)
    h = rep["heldout_coverage"]
    assert h["n_failures"] == 4 and h["fixed_only_covered"] == 1
    assert h["discovery_assisted_covered"] == 3 and h["added_by_candidates"] == 2
    assert len(rep["heldout_failure_rows"]) == 4
    assert rep["heldout_status_counts"] == {"fixed": 1, "candidate_only": 2, "unknown_nonhit": 1}
    assert all(r["human_primary"] is None for r in rep["adjudication_table"])


def test_overlap_rejected():
    with pytest.raises(ValueError):
        t.compare(_trials(), ["D"], ["D"])


def test_zero_mutation_deterministic():
    tr = _trials()
    before = copy.deepcopy(tr)
    a = t.compare(tr, ["D"], ["H"], min_support=5)
    b = t.compare(tr, ["D"], ["H"], min_support=5)
    assert tr == before and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
