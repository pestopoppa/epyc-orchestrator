# ruff: noqa: E701,E702
import pytest

from orchestration.repl_memory.slot_lineage_schema import (
    ConflictReviewRecord, DeclaredSlotRegistry, DeclaredSlotSpec, DuplicateReviewRecord,
    check_before_act, compare_vayl_rules, compute_prov_gauge_metrics, replay_memory_proposals)
from src.retrieval.tmem_supersession import COEXIST, CONFIRM, SUPERSEDE, ScopedSlotLineageStore
from src.typed_decisions.memory_write_record import (
    ConfidenceStatistic, MemoryWriteRecord, MemoryWriteRecordError)


class RS:
    def __init__(self):
        self.d = {}

    def update(self, k, v, s):
        self.d[k] = v


def reg():
    return DeclaredSlotRegistry([DeclaredSlotSpec("office", ("hq",), "single"),
                                 DeclaredSlotSpec("hobby", ("hobbies",), "multi")])


def test_registry_resolve():
    r = reg()
    assert r.resolve("HQ")[0] == "office" and r.is_declared("hobbies") and not r.is_declared("x")
    with pytest.raises(ValueError):
        DeclaredSlotSpec("a", cardinality="bad")  # type: ignore[arg-type]


def test_multi_coexist_single_supersede_alias():
    s = ScopedSlotLineageStore(RS(), registry=reg())
    assert s.observe("bob", "hobby", "chess").kind == COEXIST
    assert s.observe("bob", "hobbies", "go").kind == COEXIST
    assert s.observe("bob", "hobby", "chess").kind == CONFIRM
    assert len(s.live_facts("bob", "hobby")) == 2
    s.observe("bob", "office", "Lisbon")
    assert s.observe("bob", "hq", "Porto").kind == SUPERSEDE
    assert [f.value for f in s.history("bob", "office")] == ["lisbon", "porto"]
    assert s.history("bob", "office")[0].superseded_by


def test_open_world_unchanged():
    a, b = ScopedSlotLineageStore(RS()), ScopedSlotLineageStore(RS(), registry=reg())
    for st in (a, b):
        st.observe("x", "color", "red"); assert st.observe("x", "color", "blue").kind == SUPERSEDE
    assert a.facts[0].cardinality is None and b.facts[0].cardinality is None


def test_prov_gauge():
    s = ScopedSlotLineageStore(RS(), registry=reg())
    s.observe("a", "hobby", "x"); s.observe("a", "office", "p"); s.observe("a", "office", "q"); s.observe("b", "zzz", "1")
    m = compute_prov_gauge_metrics(s)
    assert m.total_records == 4 and m.declared_slot_share == 0.75 and m.distinct_subjects == 2
    assert m.lost_list_count == 0 and m.stale_single_count == 0
    s.facts[0].superseded_by = "fX"
    assert compute_prov_gauge_metrics(s).lost_list_count == 1
    assert compute_prov_gauge_metrics([]).declared_slot_share == 0.0


def test_check_before_act():
    s = ScopedSlotLineageStore(RS(), registry=reg())
    s.observe("a", "office", "p"); s.observe("a", "office", "q")
    r = check_before_act(["f1"], s)
    assert not r.allowed and r.rollback_pointers["a|office"]["prior_value"] == "p"
    assert check_before_act(["f2"], s).allowed
    d = check_before_act([("a", "office")], s, disputed_predicates=["hq"])
    assert not d.allowed and d.disputed_keys == ("a|office",)
    assert not check_before_act(["nope"], s).allowed
    s.facts[1].session_id = "S"  # type: ignore[attr-defined]
    s.observe("a", "office", "z")
    assert not check_before_act(["f3"], s, session_id="S").allowed


PROPS = [
    {"id": "p1", "entity": "a", "predicate": "office", "value": "lisbon"},
    {"id": "p2", "entity": "a", "predicate": "hq", "value": "porto"},
    {"id": "p3", "entity": "a", "predicate": "hq", "value": "Porto"},
    {"id": "p4", "entity": "a", "predicate": "city", "value": "x"},
    {"id": "p5", "entity": "a", "predicate": "city", "value": "y", "flag": True},
]


def test_replay_rules():
    r = reg()
    out = compare_vayl_rules(PROPS, r)
    assert set(out) == {"same_slot", "links_only", "keep_all", "newer_wins_on_flag"}
    ss = out["same_slot"]
    assert [x.state for x in ss.records if isinstance(x, ConflictReviewRecord)] == [
        "accept", "supersede", "accept", "abstain_ambiguous"]
    dup = [x for x in ss.records if isinstance(x, DuplicateReviewRecord)][0]
    assert dup.proposal_id == "p3" and dup.duplicate_of == "p2"
    assert out["keep_all"].stale_count == 2 and ss.stale_count == 1
    nw = out["newer_wins_on_flag"]
    assert nw.records[-1].state == "supersede" and nw.records[-1].prior_record_id == "p4"
    assert nw.active_ids == ["p2", "p5"]
    lo = replay_memory_proposals([{"id": "q1", "entity": "a", "predicate": "k", "value": "1"},
                                  {"id": "q2", "entity": "a", "predicate": "k", "value": "2", "supersedes": "q1"}],
                                 rule="links_only")
    assert lo.records[1].state == "supersede" and lo.active_ids == ["q2"]
    with pytest.raises(ValueError):
        replay_memory_proposals([], rule="bogus")  # type: ignore[arg-type]


def _rec(**kw):
    return MemoryWriteRecord("ADD", "k", "h", (), ConfidenceStatistic("s", 0.5), "c", "1", {"m": "x"},
                             ("e1",), **kw)


def test_write_record_backcompat():
    base = _rec()
    assert base.declared_slot is None
    ext = _rec(declared_slot="office", cardinality="single", rollback_prior_value="p", rollback_prior_record_id="f1")
    assert ext.digest() != base.digest() and base.digest() == _rec().digest()
    with pytest.raises(MemoryWriteRecordError):
        _rec(cardinality="many")
