import copy
import pytest
from orchestration.repl_memory.shadow_memory_ops import *  # noqa: F403
from orchestration.repl_memory import shadow_memory_ops as m


def test_shadow_isolation_extend_derive_forget():
    live = [m.ShadowMemoryRecord("a", "Alice owns X"), m.ShadowMemoryRecord("b", "Bob owns Y")]
    snap = copy.deepcopy(live)
    eng = m.ShadowMemoryEngine(live)
    e = eng.extend("a", "since 2026", step=1)
    assert e.op == "EXTEND" and e.parent_ids == ("a",)
    with pytest.raises(ValueError):
        eng.derive(["a", "a"], "x")
    d = eng.derive(["a", "b"], "both own things", forget_after=10)
    assert d.parent_ids == ("a", "b")
    eng.set_forget_after("b", 5)
    ids = {r.record_id for r in eng.read(now=7)}
    assert "b" not in ids and d.record_id in ids and "a" in ids
    assert d.record_id not in {r.record_id for r in eng.read(now=11)}
    assert live == snap and eng.live_snapshot() == snap
    assert any(r.record_id == "b" for r in eng.read())


REF = ["Alice moved to Paris.", "Alice and Bob founded Acme.", "Acme ships on Friday."]


def test_learner1_gate_passes_and_catches_weak_scorer():
    r = m.evaluate_learner1_corruption_gate(REF)
    assert r["strict_monotonic_pass"] and set(r["families"]) == set(m.CORRUPTION_FAMILIES)
    assert all(s < r["reference_score"] for s in r["corrupted_scores"].values())
    bad = m.evaluate_learner1_corruption_gate(REF, scorer_fn=lambda c, r: 1.0)
    assert not bad["strict_monotonic_pass"] and bad["block_run"]


def test_paraphrase_matcher():
    f = m.compatible_paraphrase_matcher
    assert f("DS41F-1214 batch size is 32 tokens", "The batch size for DS41F-1214: 32 tokens.")
    assert f("Qwen4-35B-A3B context window is 32768", "Qwen4-35B-A3B: context window 32,768")
    assert not f("DS41F-1214 batch size is 32 tokens", "DS41F-1214 batch size is 64 tokens")
    assert not f("feature is enabled", "feature is not enabled")


@pytest.mark.parametrize("ent", ["DS41F-1214", "Qwen4-35B-A3B"])
def test_daily_dedup_n30(ent):
    r = m.run_daily_paraphrase_dedup_harness(30, entity=ent)
    assert r["spurious_supersede_count"] == 0 and r["confirm_rate"] == 1.0
    assert r["final_active_slot_count"] == 1
    g = m.run_daily_paraphrase_dedup_harness(30, entity=ent, contradiction_days=(29,))
    assert g["genuine_update_supersede_count"] == 1 and g["spurious_supersede_count"] == 0


def test_dq_exact():
    r = m.debiased_between_branch_variance([[1, 1], [1, 1], [0, 0], [0, 0]])
    assert r["d_q"] == pytest.approx(1.0) and r["noise_correction"] == 0
    # K=2, n=4: rates .75/.25 -> raw=.0625; noise=(1/4)*(2*.1875/3)=.03125
    r = m.debiased_between_branch_variance([[1, 1, 1, 0], [0, 0, 0, 1]])
    assert r["raw_variance"] == pytest.approx(0.0625)
    assert r["noise_correction"] == pytest.approx(0.03125)
    assert r["debiased_variance"] == pytest.approx(0.03125)
    assert r["d_q"] == pytest.approx(0.125) and r["d_raw"] == pytest.approx(0.25)
    same = m.debiased_between_branch_variance([[1, 0, 1, 0]] * 3)
    assert same["d_q"] == 0.0


ENT = [{"slot": "pet", "text": "Alice owns a cat", "provenance": ["s1"]},
       {"slot": "langs", "text": "Bob speaks French and German", "provenance": ["s2"]}]
SEG = {"s1": "Alice said she owns a cat.", "s2": "Bob speaks French and German."}


def test_blind_reader_gates():
    P = m.RecallProbe
    ok = m.blind_reader_recall_probe(ENT, SEG, [P("1", "pet", "what does Alice own", "cat"),
                                                 P("2", "langs", "Bob languages", "French",
                                                   ("French", "German"))])
    assert ok["gates"] == {"correctness": True, "uniqueness": True, "list_item_support": True}
    assert ok["reader_saw_segments"] is False

    seen = {}
    def rd(q, entries):
        seen["e"] = entries
        return "dog"
    bad = m.blind_reader_recall_probe(ENT, SEG, [P("1", "pet", "q", "cat")], reader_fn=rd)
    assert not bad["gates"]["correctness"] and "s1" not in str(seen["e"][0:0])

    dup = ENT + [{"slot": "pet", "text": "Alice owns a dog", "provenance": ["s1"]}]
    assert not m.blind_reader_recall_probe(dup, SEG, [P("1", "pet", "Alice own", "cat")])["gates"]["uniqueness"]
    ls = m.blind_reader_recall_probe(ENT, SEG, [P("2", "langs", "Bob languages", "French", ("Spanish",))])
    assert ls["results"][0]["unsupported_items"] == ["Spanish"]
