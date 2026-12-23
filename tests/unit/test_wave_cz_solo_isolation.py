"""Regression coverage for request-local solo serving and its eval runner."""

import asyncio
import json
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from src.api.models.requests import ChatRequest
from src.api.routes import worker_fast_routing as fast
from src.api.routes.chat_pipeline import repl_executor, routing
from src.exceptions import ContextOverflowError
from src.llm_primitives import LLMPrimitives
from src.repl_environment import REPLEnvironment
from src.solo_isolation import get_strict_solo_role, is_strict_solo_forced, strict_solo_scope

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import eval_tower  # noqa: E402
import run_solo_model_battery as battery  # noqa: E402

CHAT = import_module("src.api.routes.chat")
REQUEST_MODES = [
    pytest.param("frontdoor", False, True, id="strict"),
    pytest.param(None, False, False, id="unforced"),
    pytest.param("frontdoor", None, False, id="implicit-delegation"),
]


@pytest.mark.parametrize(
    ("role", "delegation", "strict"),
    [
        *REQUEST_MODES,
        ("frontdoor", True, False),
        ("frontdoor", 0, False),
        ("", False, False),
    ],
)
def test_strict_predicate(role, delegation, strict):
    assert (
        is_strict_solo_forced(SimpleNamespace(force_role=role, allow_delegation=delegation))
        is strict
    )
    assert not is_strict_solo_forced(object())


def test_nested_scope_resets_after_exception():
    assert get_strict_solo_role() is None
    with strict_solo_scope("frontdoor"):
        with pytest.raises(RuntimeError), strict_solo_scope("worker_general"):
            assert get_strict_solo_role() == "worker_general"
            raise RuntimeError("cancelled")
        assert get_strict_solo_role() == "frontdoor"
    assert get_strict_solo_role() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("role", "delegation", "strict"), REQUEST_MODES)
async def test_chat_scope_propagates_into_sync_worker_and_cleans_up(
    monkeypatch, role, delegation, strict
):
    expected = role if strict else None

    async def handle(*args, **kwargs):
        assert get_strict_solo_role() == expected
        assert await asyncio.to_thread(get_strict_solo_role) == expected
        raise RuntimeError("request failed")

    monkeypatch.setattr(CHAT, "_handle_chat", handle)
    state = Mock()
    request = ChatRequest(prompt="hello", force_role=role, allow_delegation=delegation)
    with pytest.raises(RuntimeError, match="request failed"):
        await CHAT.chat(request, None, state)
    assert get_strict_solo_role() is None


@pytest.mark.parametrize(("role", "delegation", "strict"), REQUEST_MODES)
def test_preprocess_and_plan_review_guards(monkeypatch, role, delegation, strict):
    request = ChatRequest(
        prompt="hello", real_mode=True, force_role=role, allow_delegation=delegation
    )
    result = routing.RoutingResult(
        task_id="task",
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy="forced",
        timeout_s=10,
    )
    monkeypatch.setattr(
        routing,
        "features",
        lambda: SimpleNamespace(
            input_formalizer=True,
            plan_review=True,
            typed_decisions_shadow=True,
            typed_decisions_cpu_sidecar=False,
        ),
    )
    formalizer = Mock(return_value=SimpleNamespace(success=False))
    shadow = Mock()
    review = Mock(return_value=None)
    monkeypatch.setattr("src.formalizer.should_formalize_input", lambda text: (True, "hint"))
    monkeypatch.setattr("src.formalizer.formalize_prompt", formalizer)
    monkeypatch.setattr("src.typed_decisions.shadow.submit_route_shadow", shadow)
    monkeypatch.setattr(routing, "_needs_plan_review", lambda *args, **kwargs: True)
    monkeypatch.setattr(routing, "_architect_plan_review", review)
    with strict_solo_scope(role if strict else None):
        routing._preprocess(request, Mock(), result)
        routing._plan_review_gate(request, result, Mock(), Mock())
    for call in (formalizer, shadow, review):
        assert call.call_count == int(not strict)


@pytest.mark.asyncio
@pytest.mark.parametrize(("role", "delegation", "strict"), REQUEST_MODES)
async def test_repl_two_stage_guard(monkeypatch, role, delegation, strict):
    request = ChatRequest(
        prompt="hello", real_mode=True, force_role=role, allow_delegation=delegation
    )
    monkeypatch.setattr(
        repl_executor, "_build_repl_context", lambda *a: (None, "", "", None, None, None)
    )
    monkeypatch.setattr(repl_executor, "_restore_session_globals", lambda *a: (None,) * 6)
    two_stage = AsyncMock(return_value="two-stage result")
    graph = AsyncMock(side_effect=RuntimeError("graph entered"))
    monkeypatch.setattr(repl_executor, "_maybe_two_stage", two_stage)
    monkeypatch.setattr(repl_executor, "_run_graph_with_schema_validation", graph)
    with strict_solo_scope(role if strict else None):
        if strict:
            with pytest.raises(RuntimeError, match="graph entered"):
                await repl_executor._execute_repl_body(
                    request, None, None, None, 0, "frontdoor", None
                )
        else:
            assert (
                await repl_executor._execute_repl_body(
                    request, None, None, None, 0, "frontdoor", None
                )
                == "two-stage result"
            )
    assert two_stage.await_count == int(not strict)


def test_fast_worker_and_repl_helpers(monkeypatch):
    from src.features import features

    flags = features()
    monkeypatch.setattr(flags, "worker_fast_routing", True)
    healthy = Mock(return_value=True)
    monkeypatch.setattr(fast, "is_worker_fast_healthy", healthy)
    primitives = Mock()
    primitives.llm_call.side_effect = lambda *a, **k: k.get("role") or a[2]
    primitives.llm_batch.side_effect = lambda prompts, role, **kw: [role] * len(prompts)
    repl = REPLEnvironment(context="Example context", llm_primitives=primitives)
    with strict_solo_scope("frontdoor"):
        assert not fast.is_fast_worker_feature_ready()
        assert fast.resolve_fast_worker_role("worker_general") == "worker_general"
        assert not healthy.called
        assert repl._delegate("help") == "[Solo mode: delegation disabled]"
        assert repl._escalate("help") == "[Solo mode: escalation disabled]"
        assert not primitives.llm_call.called
        assert repl._tracked_llm_call("help", "", "architect_general") == "frontdoor"
        assert repl._tracked_llm_call("help", role="worker_general") == "frontdoor"
        assert repl._tracked_llm_batch(["help"], "worker_fast") == ["frontdoor"]
        assert repl._summarize_chunks(role="worker_general")[0]["summary"] == "frontdoor"
        assert fast.llm_call_with_fast_worker_fallback(primitives, "compact") == "frontdoor"
    assert fast.is_fast_worker_feature_ready()
    assert fast.resolve_fast_worker_role() == "worker_fast"
    assert repl._tracked_llm_call("help", "", "worker_general") == "worker_general"
    assert repl._tracked_llm_batch(["help"], "worker_fast") == ["worker_fast"]


@pytest.mark.asyncio
async def test_batch_threads_keep_the_pin(monkeypatch):
    primitives = LLMPrimitives(mock_mode=True)
    primitives.mock_mode = False
    monkeypatch.setitem(primitives._backends, "frontdoor", object())
    monkeypatch.setattr(primitives, "_get_role_limit", lambda role: 4)

    def serve(prompt, role):
        assert get_strict_solo_role() == role == "frontdoor"
        return prompt

    monkeypatch.setattr(primitives, "_real_call", serve)
    with strict_solo_scope("frontdoor"):
        assert primitives.llm_batch(["a", "b"], role="worker_general") == ["a", "b"]
        assert await primitives.llm_batch_async(["a", "b"], role="worker_general") == ["a", "b"]
    assert get_strict_solo_role() is None


@pytest.mark.parametrize("overflow", [False, True])
def test_inference_stays_on_requested_role(monkeypatch, overflow):
    primitives = LLMPrimitives(mock_mode=True)
    flags = SimpleNamespace(model_fallback=True)
    monkeypatch.setattr("src.features.features", lambda: flags)
    prefix_enabled = Mock(return_value=False)
    monkeypatch.setattr("src.backends.prefix_len_router.prefix_len_router_enabled", prefix_enabled)
    alternate_roles = Mock(return_value=["worker_general"])
    monkeypatch.setattr("src.roles.get_fallback_roles", alternate_roles)
    context_roles = Mock(return_value=["worker_general"])
    monkeypatch.setattr("src.backends.context_limits.context_overflow_roles", context_roles)
    recover = Mock(return_value="recovered")
    monkeypatch.setattr("src.llm_primitives.context_recovery.recover_context_overflow", recover)
    error = (
        ContextOverflowError("too long", kind="request_too_large")
        if overflow
        else RuntimeError("down")
    )

    def serve(prompt, role, *args, **kwargs):
        if role == "frontdoor":
            raise error
        return "fallback"

    single = Mock(side_effect=serve)
    monkeypatch.setattr(primitives, "_real_call_single", single)
    with strict_solo_scope("frontdoor"), pytest.raises(type(error)):
        primitives._real_call_impl("hello", "frontdoor")
    assert [call.args[1] for call in single.call_args_list] == ["frontdoor"]
    assert not prefix_enabled.called
    assert not alternate_roles.called
    assert not context_roles.called
    assert not recover.called
    assert primitives._real_call_impl("hello", "frontdoor") == (
        "recovered" if overflow else "fallback"
    )
    assert prefix_enabled.called
    assert (context_roles if overflow else alternate_roles).called


@pytest.fixture
def eval_draws(monkeypatch):
    question = {"id": "q1", "suite": "unit", "prompt": "hello", "expected": "yes"}
    monkeypatch.delenv("AUTOPILOT_T1_CORE_ID", raising=False)
    monkeypatch.delenv("AUTOPILOT_T1_CORE_PATH", raising=False)
    monkeypatch.delenv("AUTOPILOT_W6_AUDIT_BLOCK", raising=False)
    tower_class = eval_tower.EvalTower
    monkeypatch.setattr(tower_class, "_load_pool", lambda self: {"unit": [question]})
    monkeypatch.setattr(tower_class, "_load_tool_sentinels", lambda self: [])
    monkeypatch.setattr(tower_class, "_t1_core_exclusion_qids", lambda *a, **kw: (set(), {}))
    monkeypatch.setattr(
        eval_tower, "_sample_tier_stratified_eval_questions", lambda *a, **kw: ([question], {})
    )
    monkeypatch.setattr(eval_tower, "_sample_scoreable_eval_questions", lambda *a, **kw: [question])
    monkeypatch.setattr(
        eval_tower, "_sample_scoreable_eval_questions_for_pool_tier", lambda *a, **kw: [question]
    )
    monkeypatch.setattr(
        eval_tower._import_t4_eval(), "load_t4_questions", lambda *a, **kw: ([question], {})
    )
    return question


@pytest.mark.parametrize("tier", [1, 2, 3, 4])
@pytest.mark.parametrize("delegation", [None, False])
def test_tier_stamps_role_and_sends_payload(monkeypatch, eval_draws, tier, delegation):
    tower = eval_tower.EvalTower(timeout=300)

    def serve(request):
        assert request.url.path == "/chat"
        payload = json.loads(request.content)
        assert payload["force_role"] == "frontdoor"
        if delegation is None:
            assert "allow_delegation" not in payload
        else:
            assert payload["allow_delegation"] is False
        return httpx.Response(
            200,
            json={
                "answer": "yes",
                "routed_to": "frontdoor",
                "role_history": ["frontdoor", "worker_fast"],
            },
        )

    class StopAtBatch(Exception):
        pass

    def batch(questions, client, **kwargs):
        assert len(questions) == 1
        assert questions[0]["force_role"] == "frontdoor"
        assert questions[0].get("allow_delegation") is delegation
        with httpx.Client(transport=httpx.MockTransport(serve)) as mock_client:
            result = tower._eval_question(questions[0], mock_client)
        assert result.correct, result.error
        assert eval_tower._compact_question_result(result)["details"]["role_history"] == [
            "frontdoor",
            "worker_fast",
        ]
        raise StopAtBatch

    monkeypatch.setattr(tower, "_eval_batch", batch)
    with pytest.raises(StopAtBatch):
        tower.evaluate(tier, force_role="frontdoor", allow_delegation=delegation)
    assert "force_role" not in eval_draws


def test_battery_dry_run_uses_recorded_rotation_and_never_dispatches(
    monkeypatch, eval_draws, tmp_path, capsys
):
    journal = tmp_path / "autopilot_journal.jsonl"
    journal.write_text(
        '{"tier":1,"trial_id":120,"eval_details":{"tier_mix_provenance":{"core_rotation_index":7}}}\n'
        '{"tier":2,"trial_id":121}\n'
    )
    monkeypatch.setenv("AUTOPILOT_JOURNAL_PATH", str(journal))
    monkeypatch.setattr(
        eval_tower.EvalTower, "_eval_batch", Mock(side_effect=AssertionError("network"))
    )
    output, sidecars = tmp_path / "result.json", tmp_path / "sidecars"
    assert (
        battery.main(
            [
                "--dry-run",
                "--match-active-t1-cohort",
                "--output",
                str(output),
                "--sidecar-dir",
                str(sidecars),
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["meta"]["t1_trial_id"] == 120
    assert receipt["meta"]["t1_rotation"] == 7
    assert {key: value["n_questions"] for key, value in receipt["tiers"].items()} == dict.fromkeys(
        "1234", 1
    )
    assert not output.exists()
    assert not sidecars.exists()


def test_battery_counts_one_leak_per_question():
    assert battery.route_leaks(
        [
            {"qid": "a", "route": "frontdoor", "role_history": ["frontdoor", "worker_fast"]},
            {
                "qid": "b",
                "route": "architect_general",
                "details": {"role_history": ["coder_escalation"]},
            },
            {"qid": "c", "route": "frontdoor"},
            {"qid": "d"},
        ],
        "frontdoor",
    ) == {
        "route_counts": {"architect_general": 1, "frontdoor": 2, "unknown": 1},
        "leak_count": 2,
        "leaked_qids": ["a", "b"],
    }


@pytest.mark.asyncio
async def test_stream_scope_resets_between_events_and_during_close():
    from src.solo_isolation import strict_solo_stream

    async def events():
        try:
            yield await asyncio.to_thread(get_strict_solo_role)
        finally:
            assert get_strict_solo_role() == "frontdoor"

    stream = strict_solo_stream(events(), "frontdoor")
    assert await asyncio.create_task(anext(stream)) == "frontdoor"
    assert get_strict_solo_role() is None
    await asyncio.create_task(stream.aclose())
    assert get_strict_solo_role() is None


def test_battery_writes_receipt_and_reports_historical_leak(monkeypatch, tmp_path):
    class StubTower:
        def __init__(self, *, url):
            self.url = url

        def set_trial_context(self, trial_id):
            assert trial_id is None

        def set_question_artifact_dir(self, directory):
            self.directory = directory

        def evaluate(self, tier, *, force_role, allow_delegation, **kwargs):
            assert tier == 4
            assert force_role == "frontdoor"
            assert allow_delegation is False
            self.directory.mkdir(parents=True)
            sidecar = self.directory / "question_results.T4_all.jsonl"
            sidecar.write_text('{"row_type":"question_result","answer":"yes"}\n')
            return eval_tower.EvalResult(
                tier=4,
                quality=3.0,
                speed=1.0,
                cost=0.0,
                reliability=1.0,
                n_questions=1,
                eval_wall_s=1.0,
                auroc=None,
                question_results=[{"qid": "q1", "role_history": ["worker_fast", "frontdoor"]}],
                details={
                    "correct": 1,
                    "task_rate_qph": 3600,
                    "goodput_qph": 3600,
                    "t4_policy": {"split": "all"},
                    "question_sidecar_persistence": {"archive_complete": True},
                },
            )

    monkeypatch.setattr(battery, "EvalTower", StubTower)
    output, sidecars = tmp_path / "receipt.json", tmp_path / "sidecars"
    assert (
        battery.main(["--tiers", "4", "--output", str(output), "--sidecar-dir", str(sidecars)]) == 1
    )
    receipt = json.loads(output.read_text())
    tier = receipt["tiers"]["4"]
    assert tier["pass_rate"] == 1.0
    assert tier["route_counts"] == {"frontdoor": 1}
    assert tier["leak_count"] == 1
    assert tier["leaked_qids"] == ["q1"]
    assert Path(tier["sidecars"][0]).is_file()
