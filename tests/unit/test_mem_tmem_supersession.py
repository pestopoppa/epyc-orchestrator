"""Deterministic fixtures for MEM-TMEM-SUPERSESSION-AND-CONFIDENCE-1 (offline)."""

import json

import pytest

from orchestration.repl_memory.skill_bank import Skill
from orchestration.repl_memory.skill_evolution import (
    CompressiveRuleStore,
    EvolutionMonitor,
    scoped_lineage_store,
)
from src.retrieval import kb_rag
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


def test_kb_query_uses_default_index_claims(tmp_path, monkeypatch):
    from tests.support.kb_retrieval_helpers import _build, _query, _tiny_corpus

    monkeypatch.delenv("ORCHESTRATOR_TMEM_SUPERSESSION", raising=False)
    monkeypatch.setenv("KB_RAG_TMEM_SUPERSESSION", "0")
    config, index_dir = _tiny_corpus(tmp_path)
    _build(config, index_dir)
    baseline, _ = _query(index_dir)
    old, new = dict.fromkeys(hit["file"] for hit in baseline)
    monkeypatch.delenv("KB_RAG_TMEM_SUPERSESSION")
    assert _query(index_dir)[0] == baseline

    manifest = index_dir / "claim_family_validity.json"
    manifest.write_text(json.dumps({"claims": [{"source": old, "family": "route"}]}))
    assert kb_rag.register_claim_family(index_dir, new, "route").kind == SUPERSEDE
    hits, _ = _query(index_dir)
    assert hits and {hit["file"] for hit in hits} == {new}
    assert [hit["confidence"] for hit in hits] == sorted(
        (hit["confidence"] for hit in hits), reverse=True
    )
    for hit in hits:
        factors = hit["confidence_factors"]
        assert set(factors) == set(FourFactorConfidenceScorer.FACTORS)
        assert factors["lineage_consistency"] == 1
        assert factors["recency_decay"] < 1

    monkeypatch.setenv("KB_RAG_TMEM_SUPERSESSION", "0")
    assert _query(index_dir)[0] == baseline
    monkeypatch.delenv("KB_RAG_TMEM_SUPERSESSION")
    monkeypatch.setenv("ORCHESTRATOR_TMEM_SUPERSESSION", "off")
    assert _query(index_dir)[0] == baseline

    manifest.unlink()
    sidecar = kb_rag.get_default_validity_sidecar(index_dir)
    assert sidecar.is_valid(old)
    assert sidecar.lineage_state(new) == "live"
    assert not kb_rag.get_default_validity_sidecar(tmp_path / "other").has_claims()


def test_federation_retrieves_live_hit_beyond_stale_maxsim_cutoff(tmp_path, monkeypatch):
    from functools import partial

    from src.retrieval import federation
    from tests.support.kb_retrieval_helpers import _build, _recording_encoder, _tiny_corpus

    monkeypatch.delenv("ORCHESTRATOR_TMEM_SUPERSESSION", raising=False)
    monkeypatch.delenv("KB_RAG_TMEM_SUPERSESSION", raising=False)
    config, index_dir = _tiny_corpus(tmp_path)
    _build(config, index_dir)
    _, encode = _recording_encoder()
    monkeypatch.setattr(kb_rag.colbert_encoder, "ensure_loaded", lambda: True)
    monkeypatch.setattr(kb_rag.colbert_encoder, "encode", encode)
    monkeypatch.setattr(kb_rag, "query", partial(kb_rag.query, index_dir=index_dir))
    monkeypatch.setattr(federation, "encoder_status", lambda: {"kb_queryable": True})
    monkeypatch.setattr(
        federation,
        "resolve_symbol",
        lambda *args, **kwargs: dict(notes=[], resolved=None, neighbors=[], candidates=[]),
    )
    baseline = federation.symbol_to_kb("query", top_k=1)["kb_hits"]
    old = baseline[0]["file"]
    new = next(hit["file"] for hit in kb_rag.query("query") if hit["file"] != old)
    kb_rag.register_claim_family(index_dir, old, "routing")
    kb_rag.register_claim_family(index_dir, new, "routing")

    assert [hit["file"] for hit in federation.symbol_to_kb("query", top_k=1)["kb_hits"]] == [new]


@pytest.mark.parametrize("enabled", [True, False])
def test_evolution_cycle_records_scoped_lineage(tmp_path, monkeypatch, enabled):
    from tests.support.skill_bank import make_skill_bank

    monkeypatch.setenv("ORCHESTRATOR_TMEM_SUPERSESSION", "1" if enabled else "0")
    bank = make_skill_bank(tmp_path)
    skill = Skill(
        id="route",
        title="Routing rule",
        skill_type="routing",
        principle="Choose an appropriate worker",
        when_to_apply="Always",
        task_types=["coding"],
        retrieval_count=10,
        effectiveness_score=1.0,
    )
    bank.store(skill)
    monitor = EvolutionMonitor(bank)
    monitor.get_evolution_summary()
    assert monitor.run_evolution_cycle().skills_promoted == 1
    assert bank.get_by_id(skill.id).confidence == pytest.approx(0.53)
    bank.update(skill.id, task_types=["review"], confidence=0.7)
    assert monitor.run_evolution_cycle().skills_promoted == 1

    lineage = monitor.lineage_store
    if not enabled:
        assert lineage is None
        return

    history = lineage.history(skill.id, "confidence")
    assert [(fact.scope, float(fact.value)) for fact in history] == [
        ("coding", 0.5), ("coding", 0.53), ("review", 0.7), ("review", 0.73)
    ]
    assert [link.kind for link in lineage.links] == [
        COEXIST, COEXIST, CONFIRM, CONFIRM, SUPERSEDE, COEXIST, COEXIST, SUPERSEDE,
    ]
    assert lineage.get(history[0].fact_id).superseded_by == history[1].fact_id
    assert lineage.get(history[2].fact_id).superseded_by == history[3].fact_id
    assert {fact.scope for fact in lineage.live_facts(skill.id, "confidence")} == {"coding", "review"}
    assert all(fact.superseded_by is None for fact in lineage.history(skill.id, "deprecated"))
