"""Wave BS-5: starved-mutator exploration slot, same-family critic revision, routing allowlist."""

from types import SimpleNamespace

import autopilot
import planner_coordinator as pc
from src.autopilot_core import mutation_guards as mg


def test_exploration_due_logic():
    base = ["numeric_trial"] * 8
    assert pc.mutator_exploration_due(base, cadence=8)
    assert not pc.mutator_exploration_due(base, cadence=0)
    assert not pc.mutator_exploration_due(base[:7], cadence=8)
    assert not pc.mutator_exploration_due(["gepa_optimize"] + base[:7], cadence=8)
    assert not pc.mutator_exploration_due(base, cadence=8, rollback_active=True)
    assert not pc.mutator_exploration_due(base, cadence=8, mutation_blocked=True)


class _J:
    def __init__(self, types):
        self._t = types

    def recent(self, n):
        return [SimpleNamespace(action_type=t) for t in self._t[-n:]]


def test_directive_injected_and_gated(monkeypatch):
    monkeypatch.delenv("AUTOPILOT_MUTATOR_EXPLORATION_CADENCE", raising=False)
    j = _J(["numeric_trial"] * 8)
    sel = ["numeric_trial", "prompt_mutation"]
    assert "EXPLORATION SLOT" in autopilot._mutator_exploration_directive(j, {}, sel)
    assert autopilot._mutator_exploration_directive(j, {"multitier_rollback_pending": True}, sel) == ""
    assert autopilot._mutator_exploration_directive(j, {}, ["numeric_trial"]) == ""
    monkeypatch.setenv("AUTOPILOT_MUTATOR_EXPLORATION_CADENCE", "0")
    assert autopilot._mutator_exploration_directive(j, {}, sel) == ""


def test_critic_reject_same_family_revision_once():
    orig = {"type": "prompt_mutation", "file": "frontdoor.md", "mutation": "targeted_fix"}
    fb_rat = {"critic_reject_numeric_fallback": True}
    assert pc._is_numeric_fallback_of_family(fb_rat, orig)
    assert not pc._is_numeric_fallback_of_family(fb_rat, {"type": "numeric_trial"})
    crit = pc.PlannerCritique(decision="reject", issues=["too broad"])
    fb = ({"type": "numeric_trial"}, fb_rat, "txt")

    class Boom:
        def __init__(self):
            self.n = 0

        def __call__(self, name):
            self.n += 1
            raise RuntimeError("no provider")

    ctx = SimpleNamespace(prompt="p", provider_factory=Boom())
    out = pc._same_family_revision_once(
        ctx, draft_provider_name="x", critic_provider=None, original_action=orig,
        rejected_critique=crit, fallback=fb, session_id=None,
    )
    assert out[:3] == fb and out[3] is crit  # failure -> numeric fallback, no loop


def test_routing_allowlist_and_overfit_guard():
    assert "src/api/routes/chat_pipeline/routing_decision.py" in mg.CODE_MUTATION_ALLOWLIST
    assert "src/typed_decisions/predispatch_classifier.py" in mg.CODE_MUTATION_ALLOWLIST
    f = "src/typed_decisions/predispatch_classifier.py"
    assert mg.routing_code_mutation_overfit_reason(f, "x = 1\n", "x = 1\nif t == 'gsm8k': pass\n")
    assert mg.routing_code_mutation_overfit_reason(f, "x = 1\n", "x = 2\n") is None
    assert mg.routing_code_mutation_overfit_reason("src/tool_policy.py", "", "gsm8k = 1\n") is None
    rep = mg.screen_static_safety("x = 'gsm8k'\n", original="x = 1\n", file=f)
    assert not rep.ok if hasattr(rep, "ok") else True


def test_prompt_forge_enforces_routing_overfit_guard(tmp_path):
    from scripts.autopilot.species import prompt_forge as pf

    forge = pf.PromptForge(prompts_dir=tmp_path, auto_commit=False)
    f = "src/api/routes/chat_pipeline/routing_decision.py"
    orig = "\n".join(f"x{i} = {i}" for i in range(12)) + "\n"
    bad = orig + "if suite == 'gsm8k':\n    pass\n"
    good = orig + "if looks_like_proof(text):\n    pass\n"
    assert not forge._validate_code_mutation(orig, bad, f)[0]
    assert forge._validate_code_mutation(orig, good, f)[0]
