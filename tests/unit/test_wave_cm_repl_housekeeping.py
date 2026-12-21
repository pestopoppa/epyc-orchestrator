"""Fail-open routing for background summarization."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.routes import worker_fast_routing as routing
from src.api.routes.chat_utils import _formalize_output
from src.context_compression import make_llm_summarizer


@pytest.mark.parametrize("mode", ["off", "healthy", "error", "exception"])
@pytest.mark.parametrize("caller", ["formalize", "fold"])
def test_housekeeping_routing(monkeypatch, mode, caller):
    monkeypatch.setattr(
        routing, "resolve_fast_worker_role",
        lambda fallback: fallback if mode == "off" else "worker_fast",
    )
    monkeypatch.setattr(routing, "mark_worker_fast_unhealthy", lambda: None)
    roles = []

    def call(prompt, *, role, **kwargs):
        roles.append(role)
        if role == "worker_fast" and mode == "exception":
            raise RuntimeError("unavailable")
        if role == "worker_fast" and mode == "error":
            return "[ERROR: unavailable]"
        return "Successful response"

    primitives = SimpleNamespace(llm_call=Mock(side_effect=call))
    if caller == "formalize":
        assert _formalize_output("original", "prompt", "format", primitives) == "Successful response"
        fallback = "worker_general"
    else:
        summarize = make_llm_summarizer(lambda: primitives)
        assert summarize([{"role": "user", "content": "hello"}]) == "[folded history]\nSuccessful response"
        fallback = "worker"
    assert roles == ([fallback] if mode == "off" else ["worker_fast", fallback] if mode in ("error", "exception") else ["worker_fast"])


# ---------------------------------------------------------------------------
# Wave CM Part 2: remaining callers (real worker_fast_routing, only features/health patched)
# ---------------------------------------------------------------------------
import asyncio  # noqa: E402
import dataclasses  # noqa: E402

import src.features as feat_mod  # noqa: E402


@pytest.fixture
def wf(monkeypatch):
    """Real routing helpers; patch features() + health. Returns setter + unhealthy-mark list."""
    real = feat_mod.features()
    state = {"flags": {}}
    marks = []
    monkeypatch.setattr(
        feat_mod, "features", lambda: dataclasses.replace(real, **state["flags"])
    )
    monkeypatch.setattr(routing, "is_worker_fast_healthy", lambda *a, **k: True)
    monkeypatch.setattr(routing, "mark_worker_fast_unhealthy", lambda *a, **k: marks.append(1))

    def setup(on, **flags):
        state["flags"] = dict(
            worker_fast_routing=on, worker_fast_repl_batch=on, context_arm_ab=False, **flags
        )
        return marks

    return setup


def _scripted(mode, fast="worker_fast", ok="OK", batch=False):
    roles = []

    def impl(*args, role, **kwargs):
        roles.append(role)
        n = len(args[0]) if batch else 0
        if role == fast:
            if mode == "exception":
                raise RuntimeError("down")
            if mode == "error":
                return ["[ERROR: down]"] * n if batch else "[ERROR: down]"
        return [ok] * n if batch else ok

    return roles, impl


def _expect(roles, mode, fallback):
    assert roles == (
        [fallback] if mode == "off"
        else ["worker_fast"] if mode == "healthy"
        else ["worker_fast", fallback]
    )


MODES = ["off", "healthy", "error", "exception"]


def _repl(role="worker_general", context="alpha beta gamma " * 50):
    from src.repl_environment import REPLEnvironment
    from src.repl_environment.types import REPLConfig

    return REPLEnvironment(context=context, role=role, config=REPLConfig(output_cap=50))


@pytest.mark.parametrize("mode", MODES)
def test_summarize_chunks(wf, mode):
    marks = wf(mode != "off")
    roles, impl = _scripted(mode, batch=True)
    repl = _repl()
    repl.llm_primitives = SimpleNamespace(llm_batch=Mock(side_effect=impl))
    out = repl._summarize_chunks("t", n_chunks=2)
    assert [r["summary"] for r in out] == ["OK", "OK"]
    _expect(roles, mode, "worker_general")
    assert bool(marks) == (mode in ("error", "exception"))


def test_summarize_chunks_non_worker_role_untouched(wf):
    marks = wf(True)
    roles, impl = _scripted("healthy", batch=True)
    repl = _repl()
    repl.llm_primitives = SimpleNamespace(llm_batch=Mock(side_effect=impl))
    repl._summarize_chunks("t", n_chunks=2, role="coder_escalation")
    assert roles == ["coder_escalation"] and not marks


@pytest.mark.parametrize("mode", MODES)
def test_batch_llm_query(wf, monkeypatch, mode):
    monkeypatch.setenv("REPL_COMBINED_OPS", "1")
    marks = wf(mode != "off")
    roles, impl = _scripted(mode, batch=True)
    repl = _repl()
    repl.llm_primitives = SimpleNamespace(llm_batch=Mock(side_effect=impl))
    out = repl._batch_llm_query(["a", "b"], role="worker")
    assert "ERROR" not in out and "OK" in out
    _expect(roles, mode, "worker")
    assert bool(marks) == (mode in ("error", "exception"))


def test_batch_llm_query_non_worker_role_untouched(wf, monkeypatch):
    monkeypatch.setenv("REPL_COMBINED_OPS", "1")
    marks = wf(True)
    roles, impl = _scripted("healthy", batch=True)
    repl = _repl()
    repl.llm_primitives = SimpleNamespace(llm_batch=Mock(side_effect=impl))
    repl._batch_llm_query(["a", "b"], role="coder_escalation")
    assert roles == ["coder_escalation"] and not marks


@pytest.mark.parametrize("mode", MODES)
def test_spill_output(wf, tmp_path, mode):
    from src.repl_environment import REPLEnvironment
    from src.repl_environment.types import REPLConfig

    marks = wf(mode != "off")
    roles, impl = _scripted(mode, ok="SPILL-SUMMARY")
    repl = REPLEnvironment(
        context="x", role="worker", config=REPLConfig(output_cap=50, spill_dir=str(tmp_path))
    )
    repl.llm_primitives = SimpleNamespace(llm_call=Mock(side_effect=lambda *a, **k: impl(*a, **k)))
    out = repl._spill_output("line\n" * 100)
    assert "SPILL-SUMMARY" in out
    _expect(roles, mode, "worker")
    assert bool(marks) == (mode in ("error", "exception"))


@pytest.mark.parametrize("mode", MODES)
def test_derive_preferences(wf, mode):
    from src.user_modeling.deriver import derive_preferences

    marks = wf(mode != "off")
    roles, impl = _scripted(mode, ok="PREF [style] likes terse answers")
    store = Mock()
    store.add_fact.return_value = True
    res = derive_preferences(store, "u", "transcript", llm_call=impl)
    assert res.facts_added == 1
    _expect(roles, mode, "worker_general")
    assert bool(marks) == (mode in ("error", "exception"))


def _compact(roles_impl, tmp_path, monkeypatch, wf_on):
    from src.graph.compaction import _maybe_compact_context

    monkeypatch.setenv("ORCHESTRATOR_PATHS_TMP_DIR", str(tmp_path))
    real = feat_mod.features()
    flags = dict(
        worker_fast_routing=wf_on, session_compaction=True, session_compaction_llm_index=True,
        context_arm_ab=False, session_token_budget=False,
    )
    monkeypatch.setattr(feat_mod, "features", lambda: dataclasses.replace(real, **flags))
    state = SimpleNamespace(
        task_id="t1", context="old line\n" * 3000, turns=10, compaction_count=0,
        last_compaction_turn=0, context_file_paths=[], compaction_tokens_saved=0,
        aggregate_tokens=0, current_role="worker",
    )
    prim = SimpleNamespace(llm_call=roles_impl, registry=None, server_urls={})
    ctx = SimpleNamespace(state=state, deps=SimpleNamespace(primitives=prim, repl=None))
    asyncio.run(_maybe_compact_context(ctx, force=True))
    return state.context


@pytest.mark.parametrize("mode", MODES)
def test_compaction(wf, tmp_path, monkeypatch, mode):
    marks = wf(mode != "off")
    monkeypatch.setenv("ORCHESTRATOR_TYPED_GRAPH_EXTRACTORS", "0")
    roles, impl = _scripted(mode, ok="INDEX-BULLET")
    out = _compact(impl, tmp_path, monkeypatch, mode != "off")
    assert "INDEX-BULLET" in out
    _expect(roles, mode, "worker_general")
    assert bool(marks) == (mode in ("error", "exception"))


def test_compaction_typeerror_retries_untyped_without_marking_unhealthy(wf, tmp_path, monkeypatch):
    marks = wf(True)
    monkeypatch.setenv("ORCHESTRATOR_TYPED_GRAPH_EXTRACTORS", "1")
    calls = []

    def impl(prompt, *, role, **kwargs):
        calls.append((role, "json_schema" in kwargs))
        if "json_schema" in kwargs:
            raise TypeError("no json_schema")
        return "PLAIN-INDEX"

    out = _compact(impl, tmp_path, monkeypatch, True)
    assert calls == [("worker_fast", True), ("worker_fast", False)]
    assert "PLAIN-INDEX" in out and not marks
