"""MHS-8: strict allowlist apply gate (src/autopilot_core/mutation_apply_gate.py)."""

from __future__ import annotations

import ast
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.autopilot_core import mutation_apply_gate as gate_mod
from src.autopilot_core.mutation_apply_gate import (
    DEFAULT_APPROVED_EFFECTS,
    NEVER_APPROVABLE_EFFECTS,
    SCREENABLE_EFFECTS,
    ApplyGateDecision,
    UnscreenedMutationError,
    approved_effects,
    compute_screen_stamp,
    require_screened_apply,
    screen_stamp_for,
    screened_apply_gate,
    strict_effect,
)
from src.autopilot_core.mutation_guards import MUTATION_RISK_GATE_ENV, MutationEffect

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _Mut:
    file: str = "src/tool_policy.py"
    mutation_type: str = "modify"
    original_content: str = "x = 1\n"
    mutated_content: str = "x = 1\ny = 2\n"
    effect: object = MutationEffect.CONSTRAIN
    syntax_valid: object = True
    safety_valid: object = True
    screen_stamp: object = ""


def _screened(**kw) -> _Mut:
    m = _Mut(**kw)
    m.screen_stamp = screen_stamp_for(m)
    return m


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(MUTATION_RISK_GATE_ENV, raising=False)


# --- allow path -------------------------------------------------------------------------------


@pytest.mark.parametrize("effect", sorted(SCREENABLE_EFFECTS, key=lambda e: e.value))
def test_screened_approved_effect_applies(effect):
    d = screened_apply_gate(_screened(effect=effect))
    assert d == ApplyGateDecision(allowed=True, reason="ok", effect=effect)
    assert require_screened_apply(_screened(effect=effect)).allowed


def test_exact_value_string_effect_is_accepted():
    d = screened_apply_gate(_screened(effect="expand"))
    assert d.allowed and d.effect is MutationEffect.EXPAND


# --- fail closed: effects ---------------------------------------------------------------------


def test_unsafe_never_applies_even_when_listed():
    m = _screened(effect=MutationEffect.UNSAFE)
    d = screened_apply_gate(m, allowed_effects=list(MutationEffect))
    assert not d.allowed and d.reason == "effect_unsafe"


def test_unknown_never_applies_even_when_listed():
    m = _screened(effect=MutationEffect.UNKNOWN)
    d = screened_apply_gate(m, allowed_effects=list(MutationEffect))
    assert not d.allowed and d.reason == "effect_unknown"


def test_default_hand_constructed_mutation_refused():
    # A dataclass default of UNKNOWN with no stamp must never apply.
    d = screened_apply_gate(_Mut(effect=MutationEffect.UNKNOWN))
    assert not d.allowed


@pytest.mark.parametrize("raw", ["guard", "rewrite", "noop", "INERT", " inert", "bogus", "", None, 3, b"inert"])
def test_aliases_and_unrecognised_effects_fail_closed(raw):
    d = screened_apply_gate(_screened(effect=raw))
    assert not d.allowed and d.reason == "effect_unrecognized"


def test_str_subclass_effect_refused():
    class Sneaky(str):
        pass

    d = screened_apply_gate(_screened(effect=Sneaky("inert")))
    assert not d.allowed and d.reason == "effect_unrecognized"


def test_effect_outside_custom_allowlist_refused():
    m = _screened(effect=MutationEffect.REPLACE)
    d = screened_apply_gate(m, allowed_effects={MutationEffect.INERT, MutationEffect.CONSTRAIN})
    assert not d.allowed and d.reason == "effect_not_approved" and d.effect is MutationEffect.REPLACE
    assert screened_apply_gate(m, allowed_effects=["replace"]).allowed


def test_empty_allowlist_refuses_everything():
    for effect in SCREENABLE_EFFECTS:
        d = screened_apply_gate(_screened(effect=effect), allowed_effects=[])
        assert not d.allowed and d.reason == "effect_not_approved"


def test_approved_effects_sanitizes():
    assert approved_effects(None) == DEFAULT_APPROVED_EFFECTS == SCREENABLE_EFFECTS
    assert approved_effects(list(MutationEffect)) == SCREENABLE_EFFECTS
    assert approved_effects(["unknown", "unsafe", "guard", 7]) == frozenset()
    assert approved_effects("inert") == {MutationEffect.INERT}
    assert NEVER_APPROVABLE_EFFECTS.isdisjoint(SCREENABLE_EFFECTS)
    assert SCREENABLE_EFFECTS | NEVER_APPROVABLE_EFFECTS == set(MutationEffect)


def test_strict_effect():
    assert strict_effect(MutationEffect.INERT) is MutationEffect.INERT
    assert strict_effect("replace") is MutationEffect.REPLACE
    assert strict_effect("override") is None
    assert strict_effect(object()) is None


# --- fail closed: verdict flags ---------------------------------------------------------------


@pytest.mark.parametrize("value", [False, 1, "true", None])
def test_syntax_valid_must_be_literal_true(value):
    d = screened_apply_gate(_screened(syntax_valid=value))
    assert not d.allowed and d.reason == "syntax_invalid"


@pytest.mark.parametrize("value", [False, 1, "yes", None])
def test_safety_valid_must_be_literal_true(value):
    d = screened_apply_gate(_screened(safety_valid=value))
    assert not d.allowed and d.reason == "safety_invalid"


def test_missing_mutation_and_missing_attributes():
    assert screened_apply_gate(None).reason == "mutation_missing"
    assert not screened_apply_gate(object()).allowed


# --- fail closed: screen stamp ----------------------------------------------------------------


def test_unstamped_mutation_refused():
    d = screened_apply_gate(_Mut())
    assert not d.allowed and d.reason == "unscreened_mutation"


@pytest.mark.parametrize("stamp", ["abc", "G" * 64, "A" * 64, "0" * 63, 123])
def test_malformed_stamp_refused(stamp):
    d = screened_apply_gate(_Mut(screen_stamp=stamp))
    assert not d.allowed
    assert d.reason in {"screen_stamp_malformed", "unscreened_mutation"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("file", "src/other.py"),
        ("mutation_type", "new_file"),
        ("original_content", "x = 0\n"),
        ("mutated_content", "import os\nos.system('x')\n"),
        ("effect", MutationEffect.INERT),
    ],
)
def test_edit_after_screening_refused(field, value):
    m = _screened()
    setattr(m, field, value)
    d = screened_apply_gate(m)
    assert not d.allowed and d.reason == "screen_stamp_mismatch"


def test_relabelled_effect_with_forged_label_refused():
    # Screen said REPLACE; someone relabels to INERT and keeps the old stamp.
    m = _screened(effect=MutationEffect.REPLACE)
    m.effect = MutationEffect.INERT
    assert screened_apply_gate(m).reason == "screen_stamp_mismatch"


def test_stamp_is_deterministic_and_content_sensitive():
    a = compute_screen_stamp("f", "modify", "a", "b", "inert", True, True)
    assert a == compute_screen_stamp("f", "modify", "a", "b", MutationEffect.INERT, True, True)
    assert a != compute_screen_stamp("f", "modify", "a", "b ", "inert", True, True)
    assert a != compute_screen_stamp("f", "modify", "a", "b", "inert", True, False)
    assert len(a) == 64


# --- risk gate --------------------------------------------------------------------------------


def test_risk_gate_parameter_tightens(monkeypatch):
    m = _screened(effect=MutationEffect.REPLACE)
    d = screened_apply_gate(m, risk_gate=0.5)
    assert not d.allowed and d.reason.startswith("effect_risk_gate:replace")
    assert screened_apply_gate(_screened(effect=MutationEffect.INERT), risk_gate=0.5).allowed


def test_risk_gate_env_tightens(monkeypatch):
    monkeypatch.setenv(MUTATION_RISK_GATE_ENV, "0.3")
    assert not screened_apply_gate(_screened(effect=MutationEffect.EXPAND)).allowed
    assert screened_apply_gate(_screened(effect=MutationEffect.CONSTRAIN)).allowed


def test_risk_gate_env_cannot_loosen_unknown(monkeypatch):
    monkeypatch.setenv(MUTATION_RISK_GATE_ENV, "5.0")
    d = screened_apply_gate(_screened(effect=MutationEffect.UNKNOWN), allowed_effects=list(MutationEffect))
    assert not d.allowed


# --- errors fail closed -----------------------------------------------------------------------


def test_exception_while_reading_mutation_refuses():
    class Exploding(_Mut):
        @property
        def mutated_content(self):  # type: ignore[override]
            raise RuntimeError("boom")

    m = Exploding.__new__(Exploding)
    m.__dict__.update(
        file="f", mutation_type="modify", original_content="", effect=MutationEffect.INERT,
        syntax_valid=True, safety_valid=True, screen_stamp="0" * 64,
    )
    d = screened_apply_gate(m)
    assert not d.allowed and d.reason == "gate_error:RuntimeError"


def test_require_screened_apply_raises_with_decision():
    with pytest.raises(UnscreenedMutationError) as exc:
        require_screened_apply(_Mut())
    assert isinstance(exc.value, PermissionError)
    assert exc.value.decision.reason == "unscreened_mutation"
    assert exc.value.decision.as_dict() == {
        "allowed": False, "reason": "unscreened_mutation", "effect": "constrain",
    }


def test_decision_is_frozen():
    d = screened_apply_gate(_screened())
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.allowed = False  # type: ignore[misc]


# --- parity and import safety -----------------------------------------------------------------


def test_stamp_parity_with_prompt_forge():
    sys.path.insert(0, str(ROOT / "scripts" / "autopilot"))
    try:
        pf = pytest.importorskip("species.prompt_forge")
    finally:
        sys.path.pop(0)
    for effect in MutationEffect:
        cm = pf.CodeMutation(
            file="src/tool_policy.py",
            mutation_type="modify",
            description="d",
            original_content="a\n",
            mutated_content="a\nb\n",
            effect=effect,
            syntax_valid=True,
            safety_valid=effect is not MutationEffect.UNSAFE,
        )
        assert screen_stamp_for(cm) == pf.code_mutation_screen_stamp(cm)
        cm.screen_stamp = pf.code_mutation_screen_stamp(cm)
        assert screened_apply_gate(cm).allowed is (effect in SCREENABLE_EFFECTS)
    # A hand-built CodeMutation with only defaults never applies.
    assert not screened_apply_gate(pf.CodeMutation(file="src/tool_policy.py", mutation_type="modify", description="d")).allowed


def test_module_imports_only_stdlib_and_mutation_guards():
    tree = ast.parse(Path(gate_mod.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module)
    non_stdlib = {r for r in roots if r.split(".")[0] not in sys.stdlib_module_names}
    assert non_stdlib == {"src.autopilot_core.mutation_guards"}
