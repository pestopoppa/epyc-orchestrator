"""Deterministic fixtures for MEM-TMEM-SUPERSESSION-AND-CONFIDENCE-1 (offline)."""

import pytest

from orchestration.repl_memory.skill_evolution import CompressiveRuleStore, scoped_lineage_store
from src.retrieval.tmem_supersession import (
    COEXIST, CONFIRM, SUPERSEDE,
    ClaimFamilyValiditySidecar, FourFactorConfidenceScorer, ScopedSlotLineageStore,
)

Ob = dict  # observation kwargs shorthand


def _templates(i):
    e = f"ent{i}"
    return [
        ("scoped", [Ob(entity=e, predicate="p", value="a", scope="eu"),
                    Ob(entity=e, predicate="p", value="b", scope="us")], [COEXIST, COEXIST], 0),
        ("supersede", [Ob(entity=e, predicate="p", value="a"), Ob(entity=e, predicate="p", value="b"),
                       Ob(entity=e, predicate="p", value="b")], [COEXIST, SUPERSEDE, CONFIRM], 1),
        ("historical", [Ob(entity=e, predicate="p", value="new", valid_from=100),
                        Ob(entity=e, predicate="p", value="old", valid_from=0, valid_to=100)],
         [COEXIST, COEXIST], 0),
        ("multi_entity", [Ob(entity=e + "x", predicate="p", value="a"),
                          Ob(entity=e + "y", predicate="p", value="b")], [COEXIST, COEXIST], 0),
        ("backdated", [Ob(entity=e, predicate="p", value="new", valid_from=100),
                       Ob(entity=e, predicate="p", value="older", valid_from=50)], [COEXIST, COEXIST], 0),
        ("chain", [Ob(entity=e, predicate="p", value="a"), Ob(entity=e, predicate="p", value="a"),
                   Ob(entity=e, predicate="p", value="b"), Ob(entity=e, predicate="p", value="c")],
         [COEXIST, CONFIRM, SUPERSEDE, SUPERSEDE], 2),
    ]


CASES = [(f"{n}-{i}", obs, exp, sup) for i in range(10) for n, obs, exp, sup in _templates(i)]
assert len(CASES) == 60


@pytest.mark.parametrize("name,obs,exp,n_sup", CASES, ids=[c[0] for c in CASES])
def test_microhistory(name, obs, exp, n_sup):
    st = ScopedSlotLineageStore()
    kinds = [st.observe(**o, step=k).kind for k, o in enumerate(obs)]
    assert kinds == exp
    assert sum(1 for f in st.facts if f.superseded_by) == n_sup  # zero false supersessions
    assert len(st.facts) == len(exp) - exp.count(CONFIRM)  # history immutable


def test_historical_live_value_untouched():
    st = ScopedSlotLineageStore()
    st.observe("x", "p", "new", valid_from=100)
    st.observe("x", "p", "old", valid_from=0, valid_to=100)
    assert [f.value for f in st.live_facts("x", "p")] == ["new", "old"]


def test_supersede_link_and_wrapped_store():
    cs = CompressiveRuleStore(1 << 16)
    st = scoped_lineage_store(cs)
    a = st.observe("x", "p", "a")
    b = st.observe("x", "p", "b")
    assert b.prior_id == a.fact_id and st.get(a.fact_id).superseded_by == b.fact_id
    assert [e.text for e in cs.entries if e.superseded_by is None] == ["b"]


def test_sidecar_validity_filter():
    sc = ClaimFamilyValiditySidecar()
    sc.register("old.md", "fam", step=1)
    sc.register("new.md", "fam", step=2)
    sc.register("eu.md", "fam", scope="eu", step=3)
    res = [{"file": f, "score": 0.5} for f in ("old.md", "new.md", "eu.md", "free.md")]
    assert [r["file"] for r in sc.filter(res)] == ["new.md", "eu.md", "free.md"]
    assert not sc.is_valid("old.md") and sc.lineage_state("new.md") == "live"


def test_confidence_ordering():
    sc = ClaimFamilyValiditySidecar()
    sc.register("old.md", "fam", step=1)
    sc.register("new.md", "fam", step=2)
    s = FourFactorConfidenceScorer()
    hi, _ = s.score(evidence=0.8, lineage="live")
    lo, _ = s.score(evidence=0.8, lineage="superseded")
    assert hi > lo
    assert s.score(evidence=0.9)[0] > s.score(evidence=0.3)[0]
    assert s.score(evidence=0.5, age_days=1)[0] > s.score(evidence=0.5, age_days=400)[0]
    assert s.score(evidence=0.5, scope="eu", query_scope="eu")[0] > s.score(evidence=0.5, scope="us", query_scope="eu")[0]
    out = s.annotate([{"file": "old.md", "score": 0.9}, {"file": "new.md", "score": 0.8}], sc)
    assert [r["file"] for r in out] == ["new.md", "old.md"] and "confidence_factors" in out[0]
    assert abs(sum(s.weights.values()) - 1.0) < 1e-9


def test_calibrate_shifts_weights():
    s = FourFactorConfidenceScorer()
    dev = [({"evidence_support": 0.5, "recency_decay": 0.5, "scope_specificity": 0.5, "lineage_consistency": 1.0}, 1),
           ({"evidence_support": 0.5, "recency_decay": 0.5, "scope_specificity": 0.5, "lineage_consistency": 0.0}, 0)]
    assert s.calibrate(dev).weights["lineage_consistency"] == 1.0
