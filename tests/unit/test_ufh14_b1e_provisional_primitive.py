"""Unit tests for UFH14-B1e: PROVISIONAL(answer) REPL primitive behind provisional_answer flag.

Tests cover:
1. Feature flag default-False, env override, and runtime_flags.spec.yaml sync.
2. Flag-OFF zero-change behavior (PROVISIONAL absent from REPL globals, prompts, and ChatResponse).
3. Non-terminal PROVISIONAL(answer) execution in REPLEnvironment (insertion order, immutability,
   bounded buffer, checkpoint/restore, reset, tool_broker bridging, FINAL() precedence).
4. Max-turns "JSON-first and last-complete" selection against output_schema (dict & JSON string,
   Pydantic schema, skipping trailing malformed/schema-invalid provisionals).
5. Fail-closed fallback when all provisionals fail output_schema or list is empty.
6. output_schema=None behavior (last non-empty provisional, skipping empty/whitespace/None).
7. End-to-end _execute_repl + run_task graph integration (zero live model inference).
"""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.repl_executor import _execute_repl
from src.api.routes.chat_utils import RoutingResult
from src.features import (
    _FEATURE_REGISTRY,
    Features,
    features,
    get_features,
    reset_features,
    set_features,
)
from src.graph.helpers import select_provisional_answer
from src.graph.langgraph.state import lg_to_task_state, task_state_to_lg
from src.graph.state import TaskResult, TaskState
from src.prompt_builders.builder import PromptBuilder
from src.prompt_builders.types import PromptConfig, PromptStyle
from src.repl_environment import tool_broker
from src.repl_environment.context import MAX_PROVISIONAL_ANSWERS
from src.repl_environment.environment import REPLEnvironment
from src.roles import Role
from src.runtime_flag_spec import load_spec, spec_coverage


class _AnswerModel(BaseModel):
    answer: str
    score: int


_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "score": {"type": "integer"},
    },
    "required": ["answer", "score"],
    "additionalProperties": False,
}


@pytest.fixture(autouse=True)
def _clean_features(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "runtime_flags.json"))
    monkeypatch.delenv("ORCHESTRATOR_PROVISIONAL_ANSWER", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_PROVISIONAL_ANSWER", raising=False)
    reset_features()
    yield
    reset_features()


def _enable_provisional(final_schema_validation: bool = False) -> None:
    set_features(
        Features(
            provisional_answer=True,
            final_schema_validation=final_schema_validation,
            mock_mode=False,
        )
    )


def _make_routing(role: Role = Role.FRONTDOOR):
    return RoutingResult(
        task_id="test-ufh14-b1e",
        task_ir={"task_type": "chat", "objective": "test"},
        use_mock=False,
        routing_strategy="rules",
        formalization_applied=False,
        document_result=None,
        routing_decision=[role],
        difficulty_band="medium",
    )


def _make_primitives(responses=None):
    prims = MagicMock()
    prims.total_tokens_generated = 0
    prims.total_prompt_eval_ms = 0.0
    prims.total_generation_ms = 0.0
    prims._last_predicted_tps = 0.0
    prims.total_http_overhead_ms = 0.0
    prims._backends = {}
    prims.get_request_deadline_s.return_value = None
    prims.get_request_id.return_value = "req-ufh14-b1e"
    prims.get_cache_stats.return_value = None
    if responses is not None:
        it = iter(responses)
        prims.llm_call.side_effect = lambda *a, **kw: next(it)
    return prims


def _make_state():
    st = MagicMock()
    st.progress_logger = None
    st.failure_graph = None
    st.hypothesis_graph = None
    st.session_store = None
    st.tool_registry = None
    st.script_registry = None
    st.hybrid_router = None
    st.registry = None
    return st


# ── 1. Flag & runtime_flags.spec.yaml sync ────────────────────────────────


def test_flag_default_off_and_env_override(monkeypatch):
    assert Features().provisional_answer is False
    assert get_features(production=False).provisional_answer is False
    assert get_features(production=True).provisional_answer is False
    assert features().provisional_answer is False

    spec = next(s for s in _FEATURE_REGISTRY if s.name == "provisional_answer")
    assert spec.default_test is False
    assert spec.default_prod is False
    assert spec.env_var == "PROVISIONAL_ANSWER"

    monkeypatch.setenv("ORCHESTRATOR_PROVISIONAL_ANSWER", "1")
    reset_features()
    assert features().provisional_answer is True


def test_runtime_flags_spec_is_synced():
    missing, unknown = spec_coverage()
    assert not missing
    assert not unknown
    spec = load_spec()
    assert "provisional_answer" in spec.flags
    assert spec.flags["provisional_answer"].follows_baseline is True


# ── 2. Flag-OFF zero-change behavior ──────────────────────────────────────


def test_flag_off_hides_provisional_and_keeps_prompt_byte_identical():
    env = REPLEnvironment(context="ctx")
    assert "PROVISIONAL" not in env._globals
    assert "PROVISIONAL" not in tool_broker.exposed_surface(env)

    res = env.execute('PROVISIONAL({"answer": "x", "score": 1})')
    assert res.is_final is False
    assert res.error is not None
    assert "NameError" in res.error

    with pytest.raises(PermissionError, match="disabled"):
        env._provisional("x")

    pb_off = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL))
    tools_off = pb_off._resolve_tools()
    assert "PROVISIONAL" not in tools_off

    _enable_provisional()
    pb_on = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL))
    tools_on = pb_on._resolve_tools()
    assert "PROVISIONAL(answer)" in tools_on
    assert tools_on.startswith(tools_off)


def test_flag_off_max_turns_ignores_provisional_answers_and_omits_telemetry():
    request = ChatRequest(
        prompt="solve",
        context="",
        real_mode=True,
        mock_mode=False,
        max_turns=2,
        output_schema=_SCHEMA,
    )
    mock_repl = MagicMock()
    mock_repl.artifacts = {}
    mock_repl._tool_invocations = 0
    mock_repl.tool_registry = None
    mock_repl._provisional_answers = [{"answer": "should_be_ignored", "score": 1}]
    mock_repl.log_exploration_completed = MagicMock()

    async def _run():
        with (
            patch(
                "src.api.routes.chat_pipeline.repl_executor.REPLEnvironment",
                return_value=mock_repl,
            ),
            patch(
                "src.api.routes.chat_pipeline.repl_executor.run_task",
                return_value=TaskResult(
                    answer="",
                    success=False,
                    turns=2,
                    role_history=["frontdoor"],
                ),
            ),
        ):
            return await _execute_repl(
                request=request,
                routing=_make_routing(),
                primitives=_make_primitives(),
                state=_make_state(),
                start_time=time.perf_counter(),
                initial_role=Role.FRONTDOOR,
            )

    resp = asyncio.run(_run())
    assert "[Max turns (2) reached without FINAL()]" in resp.answer
    assert resp.provisional_telemetry is None
    dumped = resp.model_dump(exclude_none=True)
    assert "provisional_telemetry" not in dumped


# ── 3. Non-terminal REPL primitive behavior ───────────────────────────────


def test_provisional_is_non_terminal_preserves_order_and_final_wins():
    _enable_provisional()
    env = REPLEnvironment(context="alpha beta")
    assert "PROVISIONAL" in env._globals
    assert "PROVISIONAL" in tool_broker.bridged_tools(env)

    # First turn: multiple PROVISIONAL calls + mutation after call + print
    res1 = env.execute(
        'draft = {"answer": "v1", "score": 1}\n'
        "msg = PROVISIONAL(draft)\n"
        'draft["answer"] = "mutated_after"\n'
        'PROVISIONAL(\'{"answer": "v2", "score": 2}\')\n'
        "print(msg)"
    )
    assert res1.is_final is False
    assert res1.final_answer is None
    assert res1.error is None
    assert "Recorded provisional answer #1" in res1.output

    # Second turn: structured + keyword alias, still non-terminal
    res2 = env.execute('PROVISIONAL(result={"answer": "v3", "score": 3})\nprint("turn2")')
    assert res2.is_final is False
    assert res2.error is None
    assert "turn2" in res2.output

    records = env.get_provisional_answers()
    assert len(records) == 3
    assert [r["seq"] for r in records] == [1, 2, 3]
    assert json.loads(records[0]["raw"]) == {"answer": "v1", "score": 1}  # immutable snapshot
    assert json.loads(records[1]["raw"]) == {"answer": "v2", "score": 2}
    assert json.loads(records[2]["raw"]) == {"answer": "v3", "score": 3}
    assert all(r["is_json"] is True for r in records)

    # Third turn: FINAL() terminates and wins
    res3 = env.execute('FINAL(\'{"answer": "final", "score": 99}\')')
    assert res3.is_final is True
    assert json.loads(res3.final_answer) == {"answer": "final", "score": 99}


def test_provisional_validation_errors_bound_checkpoint_and_reset():
    _enable_provisional()
    env = REPLEnvironment(context="ctx")

    with pytest.raises(ValueError, match="requires an answer"):
        env._provisional()
    with pytest.raises(ValueError, match="unsupported keyword"):
        env._provisional(answer="ok", bogus=1)
    with pytest.raises(ValueError, match="object, not an answer"):
        env._provisional(lambda: 1)

    # Pydantic model support
    env._provisional(_AnswerModel(answer="pyd", score=7))
    assert json.loads(env.get_provisional_answers()[-1]["raw"]) == {"answer": "pyd", "score": 7}

    # Bounded buffer keeps the most recent MAX_PROVISIONAL_ANSWERS entries
    for i in range(MAX_PROVISIONAL_ANSWERS + 10):
        env._provisional({"i": i})
    kept = env.get_provisional_answers()
    assert len(kept) == MAX_PROVISIONAL_ANSWERS
    assert json.loads(kept[-1]["raw"]) == {"i": MAX_PROVISIONAL_ANSWERS + 9}

    # Checkpoint / restore round-trip
    cp = env.checkpoint()
    env2 = REPLEnvironment(context="ctx")
    env2.restore(cp)
    assert len(env2.get_provisional_answers()) == MAX_PROVISIONAL_ANSWERS
    assert json.loads(env2.get_provisional_answers()[-1]["raw"]) == {"i": MAX_PROVISIONAL_ANSWERS + 9}

    # Reset clears provisional state
    env2.reset()
    assert env2.get_provisional_answers() == []


def test_task_state_langgraph_round_trip_preserves_provisional_answers():
    src = TaskState(
        task_id="t",
        provisional_answers=[{"turn": 1, "seq": 1, "raw": '{"a": 1}', "raw_type": "dict", "is_json": True}],
    )
    dst = TaskState(task_id="t")
    lg_to_task_state(task_state_to_lg(src), dst)
    assert dst.provisional_answers == src.provisional_answers


# ── 4. Selection helper & schema validation ───────────────────────────────


def test_select_provisional_last_complete_skips_trailing_invalid():
    candidates = [
        {"turn": 1, "seq": 1, "raw": '{"answer": "first", "score": 1}', "is_json": True},
        {"turn": 2, "seq": 2, "raw": '{"answer": "second", "score": 2}', "is_json": True},
        {"turn": 3, "seq": 3, "raw": '{"answer": "missing_score"}', "is_json": True},
        {"turn": 4, "seq": 4, "raw": "{not valid json", "is_json": False},
    ]
    sel = select_provisional_answer(candidates, output_schema=_SCHEMA)
    assert sel["provisional_rescued"] is True
    assert sel["provisional_count"] == 4
    assert sel["provisional_rejected_count"] == 2
    assert json.loads(sel["answer"]) == {"answer": "second", "score": 2}


def test_select_provisional_accepts_dict_and_pydantic_schema():
    candidates = [
        {"answer": "dict_ok", "score": 10},
        {"answer": "wrong_extra", "score": 11, "extra": True},
    ]
    sel = select_provisional_answer(candidates, output_schema=_SCHEMA)
    assert sel["provisional_rescued"] is True
    assert sel["provisional_rejected_count"] == 1
    assert json.loads(sel["answer"]) == {"answer": "dict_ok", "score": 10}

    sel_pyd = select_provisional_answer(
        ['{"answer": "from_str", "score": "bad"}', '{"answer": "ok_pyd", "score": 5}'],
        output_schema=_AnswerModel,
    )
    assert sel_pyd["provisional_rescued"] is True
    assert json.loads(sel_pyd["answer"]) == {"answer": "ok_pyd", "score": 5}


def test_select_provisional_fail_closed_when_all_invalid_or_empty():
    sel_bad = select_provisional_answer(
        ["plain prose", '{"answer": "no_score"}', '{"answer": 123, "score": "str"}'],
        output_schema=_SCHEMA,
    )
    assert sel_bad["provisional_rescued"] is False
    assert sel_bad["answer"] is None
    assert sel_bad["provisional_count"] == 3
    assert sel_bad["provisional_rejected_count"] == 3

    sel_empty = select_provisional_answer([], output_schema=_SCHEMA)
    assert sel_empty["provisional_rescued"] is False
    assert sel_empty["answer"] is None
    assert sel_empty["provisional_count"] == 0
    assert sel_empty["provisional_rejected_count"] == 0


def test_select_provisional_when_output_schema_is_none():
    candidates = [
        {"turn": 1, "seq": 1, "raw": "first_non_empty", "is_json": False},
        {"turn": 2, "seq": 2, "raw": '{"k": 1}', "is_json": True},
        {"turn": 3, "seq": 3, "raw": "   ", "is_json": False},
        {"turn": 4, "seq": 4, "raw": "null", "is_json": True},
    ]
    sel = select_provisional_answer(candidates, output_schema=None)
    assert sel["provisional_rescued"] is True
    assert sel["provisional_count"] == 4
    assert sel["provisional_rejected_count"] == 2
    assert json.loads(sel["answer"]) == {"k": 1}

    # Falsy-looking JSON values like 0 or False are still non-empty
    sel_zero = select_provisional_answer([0], output_schema=None)
    assert sel_zero["provisional_rescued"] is True
    assert sel_zero["answer"] == "0"


# ── 5. _execute_repl & full run_task integration ──────────────────────────


def test_execute_repl_rescues_last_valid_provisional_at_max_turns():
    _enable_provisional(final_schema_validation=True)
    request = ChatRequest(
        prompt="Return structured answer",
        context="",
        real_mode=True,
        mock_mode=False,
        max_turns=3,
        output_schema=_SCHEMA,
    )
    prims = _make_primitives([
        '```python\nPROVISIONAL({"answer": "early", "score": 1})\nprint("t1")\n```',
        '```python\nPROVISIONAL(\'{"answer": "last_valid", "score": 42}\')\nprint("t2")\n```',
        '```python\nPROVISIONAL("broken json {")\nprint("Answer: ZZZ")\n```',
    ])

    resp = asyncio.run(
        _execute_repl(
            request=request,
            routing=_make_routing(),
            primitives=prims,
            state=_make_state(),
            start_time=time.perf_counter(),
            initial_role=Role.FRONTDOOR,
        )
    )
    assert json.loads(resp.answer) == {"answer": "last_valid", "score": 42}
    assert resp.error_code is None
    assert resp.provisional_telemetry == {
        "provisional_count": 3,
        "provisional_rescued": True,
        "provisional_rejected_count": 1,
    }
    # Zero extra repair LLM calls: only the 3 turn calls occurred
    assert prims.llm_call.call_count == 3


def test_execute_repl_final_wins_over_provisional():
    _enable_provisional(final_schema_validation=True)
    request = ChatRequest(
        prompt="Return structured answer",
        context="",
        real_mode=True,
        mock_mode=False,
        max_turns=4,
        output_schema=_SCHEMA,
    )
    prims = _make_primitives([
        '```python\nPROVISIONAL({"answer": "draft", "score": 1})\nprint("t1")\n```',
        '```python\nFINAL(\'{"answer": "final_wins", "score": 100}\')\n```',
    ])

    resp = asyncio.run(
        _execute_repl(
            request=request,
            routing=_make_routing(),
            primitives=prims,
            state=_make_state(),
            start_time=time.perf_counter(),
            initial_role=Role.FRONTDOOR,
        )
    )
    assert json.loads(resp.answer) == {"answer": "final_wins", "score": 100}
    assert resp.error_code is None
    assert resp.provisional_telemetry == {
        "provisional_count": 1,
        "provisional_rescued": False,
        "provisional_rejected_count": 0,
    }


def test_execute_repl_fail_closed_when_all_provisionals_invalid():
    _enable_provisional(final_schema_validation=True)
    request = ChatRequest(
        prompt="Return structured answer",
        context="",
        real_mode=True,
        mock_mode=False,
        max_turns=2,
        output_schema=_SCHEMA,
    )
    prims = _make_primitives([
        '```python\nPROVISIONAL({"wrong": 1})\nprint("t1")\n```',
        '```python\nPROVISIONAL("not json")\nprint("t2")\n```',
    ])

    resp = asyncio.run(
        _execute_repl(
            request=request,
            routing=_make_routing(),
            primitives=prims,
            state=_make_state(),
            start_time=time.perf_counter(),
            initial_role=Role.FRONTDOOR,
        )
    )
    assert resp.answer.startswith("[Max turns (2) reached]")
    assert resp.provisional_telemetry == {
        "provisional_count": 2,
        "provisional_rescued": False,
        "provisional_rejected_count": 2,
    }
    # Fail-closed without wasting repair/retry calls on the [Max turns] banner
    assert prims.llm_call.call_count == 2
