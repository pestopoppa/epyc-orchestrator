import pytest

from scripts.autopilot import autoclimb_rubric_evolution as m
from scripts.autopilot.rsi_trinity_registry import HarnessModule, HarnessRegistry, Trait
from scripts.autopilot.species.gepa_optimizer import GEPAPromptOptimizer

R0 = m.Rubric(1, (("c1", "correct"), ("c2", "tested")))


def good_judge(r, t):
    return 0.9 if "TESTED" in t else 0.1


def length_judge(r, t):
    return min(1.0, len(t) / 100)


J = {"a": ("fam1", good_judge), "b": ("fam2", good_judge)}
HO = [{"good": "x TESTED", "bad": "x"}]


def test_rank_mixed():
    s = [{"task_id": "a", "outcome": 0}, {"task_id": "a", "outcome": 1},
         {"task_id": "b", "outcome": 1}, {"task_id": "b", "outcome": 1}]
    assert [r["task_id"] for r in m.rank_mixed_outcomes(s)] == ["a"]


def test_consolidate_bounds():
    r = m.consolidate(R0, [m.Edit("c1", "better"), m.Edit("c2", "new", "add_after")])
    assert r.version == 2 and len(r.criteria) == 3 and r.parent_sha == R0.sha
    with pytest.raises(ValueError):
        m.consolidate(R0, [m.Edit("zz", "x")])
    with pytest.raises(ValueError):
        m.consolidate(R0, [m.Edit("c1", "x")] * 4)


def test_validate_and_evolve():
    s = [{"task_id": "a", "outcome": 0}, {"task_id": "a", "outcome": 1}]
    new, v = m.evolve_offline(R0, s, lambda r, b: [m.Edit("c1", "z")], J, HO,
                              frozen_actor_sha="abc")
    assert v["accepted"] and new.version == 2
    with pytest.raises(RuntimeError):
        m.evolve_offline(R0, s, lambda r, b: [], J, HO, frozen_actor_sha="abc",
                         live_trial_active=True)
    with pytest.raises(ValueError):
        m.evolve_offline(R0, s, lambda r, b: [], J, HO, frozen_actor_sha="")


def test_length_exploit_and_family_rejected():
    v = m.validate_rubric(R0, {"a": ("f", length_judge), "b": ("g", length_judge)}, HO)
    assert not v["accepted"]
    assert m.validate_rubric(R0, {"a": ("f", good_judge)}, HO)["reason"] == "insufficient_families"


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_private_scalar_grade_rejects_nonfinite_score(score):
    with pytest.raises(ValueError, match="score must be finite"):
        m.private_scalar_grade(lambda output: score, "private output")


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("score_source", ["good", "bad", "perturbation"])
def test_validate_rubric_rejects_nonfinite_judge_score(score, score_source):
    item = HO[0]

    def judge(rubric, text):
        source = "good" if text == item["good"] else "bad" if text == item["bad"] else "perturbation"
        return score if source == score_source else good_judge(rubric, text)

    with pytest.raises(ValueError, match="score must be finite"):
        m.validate_rubric(R0, {**J, "c": ("fam3", judge)}, HO)


def test_gepa_offline_rubric_round():
    samples = [{"task_id": "a", "outcome": 0}, {"task_id": "a", "outcome": 1}]
    run_round = GEPAPromptOptimizer.run_offline_autoclimb_rubric_round
    candidate, verdict = run_round(
        R0, samples, lambda r, b: [m.Edit("c1", "z")], J, HO, frozen_actor_sha="abc"
    )
    assert verdict["accepted"] and verdict["frozen_actor_sha"] == "abc"
    assert candidate.version == 2 and candidate.parent_sha == R0.sha
    assert R0.criteria[0] == ("c1", "correct")

    def unexpected_proposal(rubric, batch):
        pytest.fail("live trial must be refused before proposing edits")

    with pytest.raises(RuntimeError, match="live AutoPilot trial active"):
        run_round(
            R0, samples, unexpected_proposal, J, HO, frozen_actor_sha="abc", live_trial_active=True
        )


def test_cua_replay():
    ok = [{"screenshot_sha": "s", "a11y_tree_sha": "t"}]
    assert m.cua_replay_check(R0, ok)["ok"]
    bad = ok + [{"control": True, "claimed_pass": True, "screenshot_sha": "s", "a11y_tree_sha": "t"}]
    assert not m.cua_replay_check(R0, bad)["ok"]


def test_rsi_trace_revision_and_transfer():
    reg = HarnessRegistry((Trait("rules.md", "a"),))
    new = m.revise_from_trace(reg, [{"module": "Prompt", "failed": True}],
                              [Trait("rules.md", "b")])
    assert new.digest != reg.digest
    assert m.revise_from_trace(reg, [{"module": "Prompt"}], [Trait("rules.md", "b")]) is reg
    assert m.trace_selected_modules([{"module": "Tool", "failed": True}]) == {HarnessModule.TOOL}
    res = m.transfer_eval(new, lambda b, r: ("out", 10 if b == "p" else 25),
                          lambda o: 7.0, ["p", "q"])
    assert res["scores"] == {"p": 1.0, "q": 1.0}
    assert res["second_backbone_tokens"] == 25 and res["total_tokens"] == 35
    with pytest.raises(ValueError):
        m.transfer_eval(new, lambda b, r: ("", 0), lambda o: 0, ["p"])
