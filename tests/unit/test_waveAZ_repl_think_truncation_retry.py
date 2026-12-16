"""Wave AZ-2: thinking-off retry when a REPL turn burned its budget in <think>."""
import asyncio
from types import SimpleNamespace

from src.backends.repl_thinking_budget import current_thinking_controls
from src.graph import helpers as h
from src.prompt_builders import auto_wrap_final, extract_code_from_response

LONG_THINK = "<think>" + "hmm " * 200


def _deps(fn):
    return SimpleNamespace(primitives=SimpleNamespace(llm_call=fn))


def _state():
    return SimpleNamespace(turns=1, aggregate_tokens=0)


def _run(deps, state):
    return asyncio.run(h._think_truncation_retry(deps, state, "coder_escalation", "P", {}))


def _code(raw):
    return auto_wrap_final(extract_code_from_response(raw))


def test_unclosed_think_is_eligible_and_retry_recovers(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_THINK_TRUNCATION_RETRY", raising=False)
    assert _code(LONG_THINK).strip() == "" or h._is_comment_only(_code(LONG_THINK))
    assert h._think_truncation_retry_eligible(LONG_THINK, _code(LONG_THINK), {})

    seen = []

    def fake(prompt, **kw):
        seen.append((prompt, current_thinking_controls().get("enable_thinking")))
        return "```python\nFINAL('42')\n```"

    monkeypatch.setattr(h, "_call_llm_capturing_meta",
                        lambda f, p, *a, **k: _async((f(*a, **k), {"output_tokens_reported": 7})))
    st = _state()
    out, meta = _run(_deps(fake), st)
    assert len(seen) == 1 and seen[0][1] is False
    assert "Thinking is disabled" in seen[0][0]
    assert st.aggregate_tokens == 7
    assert "FINAL(" in _code(out) and not h._is_comment_only(_code(out))


async def _async(v):
    return v


def test_length_empty_eligible(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_THINK_TRUNCATION_RETRY", raising=False)
    assert h._think_truncation_retry_eligible("short", "", {"completion_reason": "length"})


def test_executable_code_no_retry():
    assert not h._think_truncation_retry_eligible(
        "<think>x", "FINAL('a')", {"completion_reason": "length"})


def test_toggle_off(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_THINK_TRUNCATION_RETRY", "0")
    assert not h._think_truncation_retry_eligible(LONG_THINK, "", {"completion_reason": "length"})


def test_retry_exception_falls_through(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(h, "_call_llm_capturing_meta", boom)
    assert _run(_deps(lambda *a, **k: ""), _state()) is None


def test_retry_infra_sentinel_falls_through(monkeypatch):
    monkeypatch.setattr(h, "_call_llm_capturing_meta",
                        lambda *a, **k: _async(("out", {"error": "boom"})))
    assert _run(_deps(lambda *a, **k: ""), _state()) is None
