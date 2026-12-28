"""AP-RHE rubric gate + trigger audit: hermetic, offline."""
from __future__ import annotations

import importlib
import json

import pytest

g = importlib.import_module("rhe_rubric_gate")
rml = importlib.import_module("rejected_mutation_ledger")
hl = importlib.import_module("harness_layers")


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(g.RHE_GATE_ENV, raising=False)


def _store():
    s = g.RubricStore()
    s.add(g.make_rubric("r1", "retry the tool call after a parse error", "tool use", "not for plain chat", ["e1"]))
    s.add(g.make_rubric("r2", "verify the final answer format before submit", "answer formatting"))
    s.add(g.make_rubric("r3", "bound the output length of shell tools", "tool output"))
    s.add(g.make_rubric("r4", "decompose long tasks into numbered steps", "planning"))
    return s


def test_schema_and_outcome_free():
    r = g.make_rubric("x", "do the thing", evidence_refs=["a"])
    assert set(r) == set(g.RUBRIC_FIELDS) and g.validate_rubric(r) == []
    with pytest.raises(ValueError):
        g.make_rubric("y", "this rejected approach scored well")
    assert g.validate_rubric({"rubric_id": "z"})


def test_many_to_many_links():
    s = _store()
    s.link("r1", "real-a", "accepted")
    s.link("r1", "real-b", "rejected")
    s.link("r2", "real-a", "accepted")
    assert s.realizations("r1") == {"accepted": ["real-a"], "rejected": ["real-b"]}
    assert s.rubrics_for("real-a") == ["r1", "r2"]
    with pytest.raises(ValueError):
        s.link("r1", "q", "maybe")
    with pytest.raises(KeyError):
        s.link("nope", "q", "accepted")


def test_top3_retrieval_deterministic():
    s = _store()
    out = s.retrieve("tool call parse error retry output")
    assert len(out) <= 3 and out[0]["rubric_id"] == "r1"
    assert out == s.retrieve("tool call parse error retry output")
    assert s.retrieve("zzz qqq") == []
    assert len(s.retrieve("tool answer steps output", k=2)) <= 2


@pytest.mark.parametrize("text,reason", [
    ("fix for QID-123 failure", "benchmark_question_id"),
    ("handle humaneval/42 and t4-60", "benchmark_question_id"),
    ("see suites/hard_mode.jsonl", "suite_filename"),
    ("as seen in trial 1932", "trial_recitation"),
    ("because T1934 failed", "trial_recitation"),
])
def test_generalization_veto(text, reason):
    r = g.evaluate_generalization_gate(text)
    assert r["veto"] and reason in r["reasons"]


def test_generalization_clean_and_structural():
    assert not g.evaluate_generalization_gate("Bound tool output length.")["veto"]
    adv = "You should always check the format."
    assert not g.evaluate_generalization_gate(adv)["veto"]
    r = g.evaluate_generalization_gate(adv, structural_required=True)
    assert r["veto"] and "advisory_where_structural_required" in r["reasons"]
    assert not g.evaluate_generalization_gate(adv, kind="flag", structural_required=True)["veto"]


def test_inert_flag_audit():
    a = g.audit_mutation_triggers(["f.a", "f.b"], ["f.a"])
    assert a == [{"flag_path": "f.a", "status": "fired"}, {"flag_path": "f.b", "status": "inert"}]


def test_heldout_repeat_band():
    assert g.verify_heldout_repeat_band(test_view_delta=0.02, repeat_deltas=[0.01, 0.03])["promote"]
    assert not g.verify_heldout_repeat_band(test_view_delta=-0.1, repeat_deltas=[0.1, 0.2])["promote"]
    assert not g.verify_heldout_repeat_band(test_view_delta=0.1, repeat_deltas=[0.1, -0.01])["promote"]
    assert "insufficient_repeats" in g.verify_heldout_repeat_band(test_view_delta=0.1, repeat_deltas=[0.1])["reasons"]
    assert "no_test_view" in g.verify_heldout_repeat_band(test_view_delta=None, repeat_deltas=[1, 1])["reasons"]


def test_merge_manifest():
    m = g.build_winner_base_merge_manifest(
        ["Keep output short", "Cite sources"],
        [{"rule": "Use steps", "keep": True}, {"rule": "Cite sources", "keep": True}, {"rule": "Meh"}],
        ["keep output short"])
    assert m["kept"] == ["Cite sources"] and m["pruned_redundant"] == ["Keep output short"]
    assert m["salvaged_from_loser"] == ["Use steps"] and m["dropped_from_loser"] == ["Cite sources", "Meh"]


def test_offline_journal_replay(tmp_path):
    p = tmp_path / "j.jsonl"
    rows = [
        {"description": "patch for trial 1932", "verdict": "rejected"},
        {"description": "bound output", "verdict": "accepted", "flag_fired": False},
        {"description": "bound output", "verdict": "rejected"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    r = g.replay_journal_rhe_audit(p)
    assert r == {"n": 3, "veto_count": 1, "inert_count": 1, "sign_agreement_count": 2, "source_present": True}
    assert g.replay_journal_rhe_audit(tmp_path / "missing.jsonl")["n"] == 0
    assert g.replay_journal_rhe_audit(records=rows)["n"] == 3


def _rec():
    return rml.build_record(target="t.md", mutation_type="prompt", artifact_kind="prompt", rejecting_gate="g",
                            diff_text="+ fix trial 1932", timestamp="ts")


def test_flag_off_byte_identity(monkeypatch):
    off = _rec()
    assert "rhe_generalization" not in off and "rhe_rubric_links" not in off
    monkeypatch.setenv(g.RHE_GATE_ENV, "0")
    assert json.dumps(_rec(), sort_keys=True) == json.dumps(off, sort_keys=True)
    assert hl.rhe_generalization_veto({"description": "trial 1932"}) is None


def test_flag_on_hooks(monkeypatch):
    base = _rec()
    monkeypatch.setenv(g.RHE_GATE_ENV, "1")
    on = _rec()
    assert on["rhe_generalization"]["veto"] is True
    assert {k: v for k, v in on.items() if not k.startswith("rhe_")} == base
    assert on["rhe_rubric_links"]["realization_id"] == base["diff_sha256"][:16]
    v = hl.rhe_generalization_veto({"description": "see suite.jsonl"})
    assert v and v["veto"]
