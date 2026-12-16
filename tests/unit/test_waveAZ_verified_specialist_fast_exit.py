"""Wave AZ-3: verified standalone specialist fast-exit (skip CPU architect loop-1 review)."""

from unittest.mock import MagicMock, patch

import pytest

from src.api.routes import chat_delegation as d

OK = "The answer is 42."


def _h(**kw):
    base = dict(
        loop=0, brief="verify the closed form", delegate_to="coder_escalation",
        report=OK, specialist_tools=1, specialist_infer_meta={"verified_clean": True},
    )
    base.update(kw)
    return d._is_verified_standalone_specialist_result(**base)


def test_helper_true(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", raising=False)
    assert _h() and _h(delegate_to="worker_general")


@pytest.mark.parametrize("kw", [
    {"brief": "identify the files, call paths, tests, and unknowns"},
    {"specialist_infer_meta": {"verified_clean": False}},
    {"specialist_infer_meta": {}},
    {"report": "[ERROR: boom]"},
    {"report": "[Delegation timeout after 30s]"},
    {"loop": 1},
    {"delegate_to": "architect_general"},
    {"specialist_infer_meta": {"verified_clean": True, "finish_reason": "length"}},
])
def test_helper_false(monkeypatch, kw):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", raising=False)
    assert not _h(**kw)


def test_env_disables(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", "0")
    assert not _h()


def _run(monkeypatch, tmp_path, meta, brief_flag="investigate"):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_REPORT_DIR", str(tmp_path))
    prim = MagicMock()
    prim._backends = {"t": True}
    prim.total_tokens_generated = 0
    prim.llm_call = MagicMock(return_value="s")
    state = MagicMock()
    state.tool_registry = None
    cache = MagicMock()
    cache.make_key.return_value = "k"
    cache.get.return_value = None
    dec = MagicMock(return_value=(f"I|brief:{brief_flag}|to:coder_escalation", 1, 0))
    with patch.object(d, "_run_architect_decision", dec), patch.object(
        d, "_run_specialist_loop",
        return_value=(OK, 1, [], [], False, False, meta, []),
    ), patch.object(d, "_compress_report_for_loop", return_value=(OK, None)), patch(
        "src.delegation_cache.get_delegation_cache", return_value=cache
    ):
        ans, stats = d._architect_delegated_answer(
            question="compute x", context="", primitives=prim, state=state,
            max_loops=3, force_response_on_cap=True,
        )
    return ans, stats, dec


def test_fast_exit_skips_loop1(monkeypatch, tmp_path):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", raising=False)
    ans, stats, dec = _run(monkeypatch, tmp_path, {"verified_clean": True})
    assert ans == OK
    assert stats["break_reason"] == "verified_specialist_fast_exit"
    assert dec.call_count == 1


def test_unverified_cycles_back(monkeypatch, tmp_path):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", raising=False)
    _, stats, dec = _run(monkeypatch, tmp_path, {"verified_clean": False})
    assert stats.get("break_reason") != "verified_specialist_fast_exit"
    assert dec.call_count > 1


def test_env_off_cycles_back(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", "0")
    _, stats, dec = _run(monkeypatch, tmp_path, {"verified_clean": True})
    assert stats.get("break_reason") != "verified_specialist_fast_exit"
    assert dec.call_count > 1
