"""Causal-gate guards for ICSL prune advisory (SKILLBANK-ICSL-CAUSAL-PRUNE-GATE-1)."""
from orchestration.repl_memory.skill_bank import Skill, SkillBank, replay_icsl_prune_ab


def _bank(tmp_path):
    return SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path)


def _skill(sid, **kw):
    return Skill(id=sid, title=sid, skill_type="general", principle="p", when_to_apply="w", **kw)


def test_all_in_zero_pick_refused(tmp_path):
    bank = _bank(tmp_path)
    for i in range(3):
        bank.store(_skill(f"s{i}", offered_count=20, picked_count=0))
    adv = bank.identify_icsl_prune_advisory()
    assert adv["candidates"] == []
    assert adv["low_pick_status"] == "refused_no_pick_opportunity"
    assert adv["pick_opportunity_measured"] is False
    assert adv["low_pick_refusal_reason"]
    assert bank.identify_icsl_prune_candidates() == []
    bank.close()


def test_explicit_unmeasured_flag_refuses_even_with_picks(tmp_path):
    bank = _bank(tmp_path)
    bank.store(_skill("a", offered_count=10, picked_count=0))
    bank.store(_skill("b", offered_count=10, picked_count=9, reward_sum=9.0, reward_count=9))
    adv = bank.identify_icsl_prune_advisory(pick_opportunity_measured=False)
    assert adv["low_pick_status"] == "refused_no_pick_opportunity"
    assert adv["candidates"] == []
    bank.close()


def test_measured_picks_flag_low_pick(tmp_path):
    bank = _bank(tmp_path)
    bank.store(_skill("low", offered_count=20, picked_count=0))
    bank.store(_skill("ok", offered_count=10, picked_count=8, reward_sum=7.0, reward_count=8))
    adv = bank.identify_icsl_prune_advisory()
    assert adv["low_pick_status"] == "evaluated"
    assert {c["skill_id"]: c["reason"] for c in adv["candidates"]} == {"low": "low_pick_rate"}
    assert adv["advisory_only"] is True
    bank.close()


def test_replay_descriptive_only_metadata():
    recs = [{"offered": ["bad"], "picked": [], "reward": 0.1} for _ in range(6)]
    recs += [{"offered": ["ok"], "picked": ["ok"], "reward": 0.9} for _ in range(4)]
    out = replay_icsl_prune_ab(recs)
    assert out["analysis_type"] == "descriptive_cohort_filter"
    assert out["causal_evidence"] is False
    assert "selection_bias" in out["selection_bias_caveat"] or "bias" in out["selection_bias_caveat"]
    assert out["no_live_mutation"] is True
    assert "selection bias" in (replay_icsl_prune_ab.__doc__ or "").lower()


def test_no_live_eviction_mutation(tmp_path):
    bank = _bank(tmp_path)
    bank.store(_skill("low", offered_count=20, picked_count=0))
    bank.store(_skill("bad", offered_count=10, picked_count=5, reward_sum=0.5, reward_count=5))
    bank.store(_skill("ok", offered_count=10, picked_count=8, reward_sum=7.0, reward_count=8))
    for kw in ({}, {"pick_opportunity_measured": False}, {"pick_opportunity_measured": True}):
        bank.identify_icsl_prune_advisory(**kw)
        bank.identify_icsl_prune_candidates(**kw)
    assert not any(bank.get_by_id(i).deprecated for i in ("low", "bad", "ok"))
    bank.close()
