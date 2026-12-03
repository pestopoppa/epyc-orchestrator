"""BSV-3 conflict-aware acceptance unit tests."""

from __future__ import annotations

import json

import pytest

from src.autopilot_core.conflict_aware_accept import (
    ACCEPT,
    COUPLED_SUBSYSTEMS,
    FLAG_VALUE_CLASH,
    HARD,
    OPPOSING_SENTINELS,
    REJECT,
    REPORT_SCHEMA,
    SAME_FILE,
    SAME_PROMPT_SECTION,
    SAME_SUBSYSTEM,
    SAME_SYMBOL,
    SERIALIZE,
    SHARED_FLAG,
    SOFT,
    ConflictAwareAcceptor,
    ConflictConfig,
    MutationFootprint,
    build_report,
    decide,
    detect_conflicts,
    to_json,
)

fp = MutationFootprint.build


def kinds(conflicts):
    return {c.kind for c in conflicts}


# --- normalization ---------------------------------------------------------


def test_build_normalizes_paths_symbols_and_subsystem():
    m = fp(
        " m1 ",
        subsystem=" Prompt ",
        files_touched=["./src/a.py", "src//b.py", "", "src/x/../c.py"],
        symbols_touched=["./src/a.py::Foo.bar "],
        prompt_sections_touched=[" rules ", ""],
    )
    assert m.mutation_id == "m1"
    assert m.subsystem == "prompt"
    assert m.files_touched == {"src/a.py", "src/b.py", "src/c.py"}
    assert m.symbols_touched == {"src/a.py::Foo.bar"}
    assert m.prompt_sections_touched == {"rules"}


def test_build_rejects_empty_id():
    with pytest.raises(ValueError):
        fp("  ")


def test_string_iterable_treated_as_single_value():
    assert fp("m", files_touched="src/a.py").files_touched == {"src/a.py"}


def test_from_mapping_ledger_row():
    m = MutationFootprint.from_mapping(
        {
            "trial_id": 42,
            "subsystem": "routing",
            "files_touched": ["src/r.py"],
            "feature_flags": {"X": True},
            "parent_trial": "41",
            "sequence": "3",
        }
    )
    assert m.mutation_id == "42" and m.parent_trial == "41" and m.sequence == 3
    assert m.flags == {"X": "true"}
    with pytest.raises(ValueError):
        MutationFootprint.from_mapping({"subsystem": "x"})


def test_to_dict_roundtrip_via_from_mapping():
    m = fp("m", subsystem="prompt", feature_flags={"a": 1, "b": "x"}, sentinel_delta={"q": 0.5}, sequence=2)
    assert MutationFootprint.from_mapping(m.to_dict()) == m


# --- pairwise detection ----------------------------------------------------


def test_disjoint_mutations_accept():
    a = fp("a", subsystem="prompt", files_touched=["p.md"])
    b = fp("b", subsystem="memory", files_touched=["m.py"])
    d = decide(b, [a])
    assert d.outcome == ACCEPT and d.conflicts == ()


def test_same_symbol_is_hard_reject():
    a = fp("a", subsystem="routing", files_touched=["r.py"], symbols_touched=["r.py::route"])
    b = fp("b", subsystem="routing", files_touched=["./r.py"], symbols_touched=["r.py::route"])
    d = decide(b, [a])
    assert d.outcome == REJECT
    assert d.rejected_by == ("a",)
    assert {SAME_SYMBOL, SAME_FILE, SAME_SUBSYSTEM} <= kinds(d.conflicts)
    assert d.serialize_after == ()


def test_same_file_different_symbols_serializes():
    a = fp("a", files_touched=["r.py"], symbols_touched=["r.py::f"])
    b = fp("b", files_touched=["r.py"], symbols_touched=["r.py::g"])
    d = decide(b, [a])
    assert d.outcome == SERIALIZE and d.serialize_after == ("a",)
    assert kinds(d.conflicts) == {SAME_FILE}


def test_two_prompts_same_subsystem_serialize():
    a = fp("a", subsystem="prompt", files_touched=["frontdoor.md"], prompt_sections_touched=["intro"])
    b = fp("b", subsystem="prompt", files_touched=["coder.md"], prompt_sections_touched=["tools"])
    d = decide(b, [a])
    assert d.outcome == SERIALIZE
    assert kinds(d.conflicts) == {SAME_SUBSYSTEM}


def test_same_prompt_section_rejects():
    a = fp("a", subsystem="prompt", prompt_sections_touched=["rules"])
    b = fp("b", subsystem="prompt", prompt_sections_touched=["rules", "other"])
    d = decide(b, [a])
    assert d.outcome == REJECT
    assert any(c.kind == SAME_PROMPT_SECTION and c.detail == ("rules",) for c in d.conflicts)


@pytest.mark.parametrize(
    "s1,s2",
    [("prompt", "routing"), ("routing", "prompt"), ("prompt", "tool_policy"), ("context_packer", "batch_editor")],
)
def test_coupled_subsystems_serialize(s1, s2):
    d = decide(fp("b", subsystem=s2), [fp("a", subsystem=s1)])
    assert d.outcome == SERIALIZE
    assert kinds(d.conflicts) == {COUPLED_SUBSYSTEMS}
    assert d.conflicts[0].detail == tuple(sorted((s1, s2)))


def test_uncoupled_subsystems_accept_and_custom_coupling():
    a, b = fp("a", subsystem="memory"), fp("b", subsystem="routing")
    assert decide(b, [a]).outcome == ACCEPT
    cfg = ConflictConfig(coupled_subsystems=frozenset({frozenset({"memory", "routing"})}))
    assert decide(b, [a], cfg).outcome == SERIALIZE


def test_empty_subsystem_never_matches():
    assert decide(fp("b"), [fp("a")]).outcome == ACCEPT


def test_flag_value_clash_rejects_and_same_value_serializes():
    a = fp("a", feature_flags={"F": True, "G": "x"})
    clash = decide(fp("b", feature_flags={"F": False}), [a])
    assert clash.outcome == REJECT and kinds(clash.conflicts) == {FLAG_VALUE_CLASH}
    same = decide(fp("c", feature_flags={"G": "x"}), [a])
    assert same.outcome == SERIALIZE and kinds(same.conflicts) == {SHARED_FLAG}
    # type-sensitive: "1" != 1
    assert decide(fp("d", feature_flags={"G": 1}), [fp("e", feature_flags={"G": "1"})]).outcome == REJECT


def test_opposing_sentinels_require_overlap_by_default():
    a = fp("a", subsystem="memory", sentinel_delta={"q1": 0.5})
    b = fp("b", subsystem="routing", sentinel_delta={"q1": -0.5})
    assert decide(b, [a]).outcome == ACCEPT
    cfg = ConflictConfig(opposing_requires_overlap=False)
    d = decide(b, [a], cfg)
    assert d.outcome == REJECT and kinds(d.conflicts) == {OPPOSING_SENTINELS}


def test_opposing_sentinels_escalate_soft_overlap_to_reject():
    a = fp("a", subsystem="prompt", sentinel_delta={"q1": 0.2, "q2": 0.3})
    b = fp("b", subsystem="routing", sentinel_delta={"q1": -0.2, "q2": 0.4})
    d = decide(b, [a])
    assert d.outcome == REJECT
    opp = [c for c in d.conflicts if c.kind == OPPOSING_SENTINELS]
    assert len(opp) == 1 and opp[0].detail == ("q1",)


def test_sentinel_epsilon_ignores_noise():
    a = fp("a", subsystem="prompt", sentinel_delta={"q1": 0.005})
    b = fp("b", subsystem="routing", sentinel_delta={"q1": -0.5})
    assert decide(b, [a]).outcome == SERIALIZE
    a0 = fp("a", subsystem="prompt", sentinel_delta={"q1": 0.0})
    assert decide(b, [a0], ConflictConfig(sentinel_epsilon=0.0)).outcome == SERIALIZE


def test_severity_classification():
    a = fp("a", files_touched=["f"], symbols_touched=["f::x"])
    b = fp("b", files_touched=["f"], symbols_touched=["f::x"])
    sev = {c.kind: c.severity for c in detect_conflicts(b, [a])}
    assert sev == {SAME_SYMBOL: HARD, SAME_FILE: SOFT}


# --- ancestry --------------------------------------------------------------


def test_descendant_of_accepted_is_not_in_conflict():
    a = fp("a", files_touched=["f"], symbols_touched=["f::x"])
    b = fp("b", files_touched=["f"], symbols_touched=["f::x"], parent_trial="a")
    assert decide(b, [a]).outcome == ACCEPT


def test_transitive_ancestry_via_known():
    a = fp("a", symbols_touched=["f::x"])
    mid = fp("mid", subsystem="memory", parent_trial="a")
    c = fp("c", symbols_touched=["f::x"], parent_trial="mid")
    assert decide(c, [a]).outcome == REJECT  # chain unknown -> conflict
    assert decide(c, [a], known={"a": a, "mid": mid}).outcome == ACCEPT


def test_ancestry_cycle_terminates():
    a = fp("a", parent_trial="b", symbols_touched=["s"])
    b = fp("b", parent_trial="a")
    c = fp("c", parent_trial="b", symbols_touched=["s"])
    assert decide(c, [a], known={"a": a, "b": b}).outcome == ACCEPT


def test_self_is_skipped():
    a = fp("a", symbols_touched=["s"])
    assert decide(a, [a]).outcome == ACCEPT


# --- multi-prior decisions -------------------------------------------------


def test_hard_and_soft_blockers_are_partitioned():
    a = fp("a", symbols_touched=["f::x"], files_touched=["f"])
    b = fp("b", files_touched=["g"])
    c = fp("c", symbols_touched=["f::x"], files_touched=["f", "g"])
    d = decide(c, [b, a])
    assert d.outcome == REJECT
    assert d.rejected_by == ("a",)
    assert d.serialize_after == ()
    assert {x.accepted_id for x in d.conflicts} == {"a", "b"}


def test_serialize_after_sorted_unique():
    priors = [fp("z", subsystem="prompt"), fp("a", subsystem="prompt", files_touched=["p"])]
    d = decide(fp("c", subsystem="prompt", files_touched=["p"]), priors)
    assert d.outcome == SERIALIZE and d.serialize_after == ("a", "z")


# --- acceptor --------------------------------------------------------------


def test_acceptor_only_accepts_join_set():
    acc = ConflictAwareAcceptor()
    d1 = acc.submit(fp("a", subsystem="prompt", prompt_sections_touched=["r"]))
    d2 = acc.submit(fp("b", subsystem="prompt", prompt_sections_touched=["r"]))
    d3 = acc.submit(fp("c", subsystem="routing"))
    d4 = acc.submit(fp("d", subsystem="memory"))
    assert [d.outcome for d in (d1, d2, d3, d4)] == [ACCEPT, REJECT, SERIALIZE, ACCEPT]
    assert [m.mutation_id for m in acc.accepted] == ["a", "d"]


def test_rejected_mutation_does_not_block_later():
    acc = ConflictAwareAcceptor()
    acc.submit(fp("a", symbols_touched=["s"]))
    acc.submit(fp("b", symbols_touched=["s", "t"]))  # rejected
    assert acc.submit(fp("c", symbols_touched=["t"])).outcome == ACCEPT


def test_acceptor_rejects_duplicate_ids():
    acc = ConflictAwareAcceptor()
    acc.submit(fp("a"))
    with pytest.raises(ValueError):
        acc.submit(fp("a"))


def test_serialized_then_rebased_child_accepts():
    acc = ConflictAwareAcceptor()
    acc.submit(fp("a", subsystem="prompt"))
    assert acc.submit(fp("b", subsystem="routing")).outcome == SERIALIZE
    assert acc.submit(fp("b2", subsystem="routing", parent_trial="a")).outcome == ACCEPT


def test_submit_all_order_is_input_order_independent():
    items = [
        fp("b", subsystem="prompt", prompt_sections_touched=["r"], sequence=1),
        fp("a", subsystem="prompt", prompt_sections_touched=["r"], sequence=1),
        fp("c", subsystem="routing", sequence=0),
    ]
    r1 = ConflictAwareAcceptor()
    r1.submit_all(items)
    r2 = ConflictAwareAcceptor()
    r2.submit_all(list(reversed(items)))
    assert [d.mutation_id for d in r1.decisions] == ["c", "a", "b"]
    assert to_json(r1.report()) == to_json(r2.report())
    # a is serialized behind c, so it never joins the accepted set; b only sees c.
    assert [d.outcome for d in r1.decisions] == [ACCEPT, SERIALIZE, SERIALIZE]


# --- report ----------------------------------------------------------------


def test_report_shape_counts_and_digest():
    acc = ConflictAwareAcceptor()
    acc.submit_all(
        [
            fp("a", subsystem="prompt", files_touched=["p.md"], sequence=0),
            fp("b", subsystem="routing", sequence=1),
            fp("c", subsystem="prompt", files_touched=["p.md"], symbols_touched=["p.md::x"], sequence=2),
        ]
    )
    rep = acc.report()
    assert rep["schema"] == REPORT_SCHEMA
    assert rep["counts"] == {ACCEPT: 1, SERIALIZE: 2, REJECT: 0}
    assert rep["accepted_ids"] == ["a"]
    assert [d["mutation_id"] for d in rep["decisions"]] == ["a", "b", "c"]
    assert len(rep["digest"]) == 64
    body = {k: v for k, v in rep.items() if k != "digest"}
    import hashlib

    expect = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert rep["digest"] == expect
    json.loads(to_json(rep))


def test_report_digest_changes_with_content():
    d1 = decide(fp("b", subsystem="prompt"), [fp("a", subsystem="prompt")])
    d2 = decide(fp("b", subsystem="prompt"), [fp("a", subsystem="routing")])
    assert build_report([d1])["digest"] != build_report([d2])["digest"]


def test_report_deterministic_across_set_construction_order():
    a1 = fp("a", files_touched=["z", "y", "x"], symbols_touched=["x::1", "x::2"])
    a2 = fp("a", files_touched=["x", "y", "z"], symbols_touched=["x::2", "x::1"])
    c = fp("c", files_touched=["y", "x"], symbols_touched=["x::1", "x::2"])
    assert to_json(build_report([decide(c, [a1])])) == to_json(build_report([decide(c, [a2])]))


def test_empty_report():
    rep = build_report([])
    assert rep["counts"] == {ACCEPT: 0, SERIALIZE: 0, REJECT: 0}
    assert rep["decisions"] == [] and rep["conflicts"] == []
