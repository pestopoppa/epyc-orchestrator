"""delegation_scope_fence: turn-0-only role instructions + scope-fence block."""
from __future__ import annotations

import pytest

from src.api.routes import chat_delegation_reports as m
from src.features import Features, reset_features, set_features

ROLE = "ROLE-INSTR " * 300


@pytest.fixture(autouse=True)
def _role(monkeypatch):
    import src.prompt_builders.agent_file as af
    import src.prompt_builders.resolver as rs

    monkeypatch.setattr(rs, "resolve_prompt", lambda *a, **k: "base")
    monkeypatch.setattr(af, "with_agent_file", lambda t, r: ROLE)
    yield
    reset_features()


def _p(turn=0, brief="do it", **kw):
    return m._build_compact_specialist_prompt("coder_escalation", "q", brief, turn, "out", "", **kw)


def _on():
    set_features(Features(delegation_scope_fence=True))


def test_default_off_unchanged_and_ignores_scope():
    set_features(Features())
    a = _p(2)
    assert ROLE.strip() in a
    assert a == _p(2, scope_fence={"target_files": ["x"]})
    assert "Anti-Ceremony" not in a


def test_on_turn0_has_role_later_turns_reminder():
    _on()
    assert ROLE.strip() in _p(0)
    p1 = _p(1)
    assert ROLE.strip() not in p1
    assert m._ROLE_CONTINUATION_REMINDER in p1


def test_prefill_reduction():
    set_features(Features())
    off = len(_p(3))
    _on()
    on = len(_p(3))
    assert on < off - 2000


def test_scope_dict_block():
    _on()
    p = _p(0, scope_fence={"target_files": ["a.py"], "forbidden_files": ["b.py"],
                           "acceptance_cmd": "pytest -q", "anti_goals": ["refactor"]})
    for s in ("Anti-Ceremony & File-Boundary Contract", "a.py", "b.py", "pytest -q", "refactor", "<=6 locate"):
        assert s in p


def test_inline_scope_parse():
    _on()
    p = _p(0, brief="[SCOPE target=a.py,c.py forbidden=CLAUDE.md accept=pytest -q x] go")
    assert "a.py, c.py" in p and "CLAUDE.md" in p and "Acceptance: pytest -q x" in p


def test_no_scope_no_block():
    _on()
    assert "Anti-Ceremony" not in _p(0)
