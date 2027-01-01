"""Regression coverage for the isolated fast worker and its receipts."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock, Mock

import httpx
import pytest

from src.api.models import ChatRequest
from src.api.routes import dashboard_autopilot
from src.api.routes.chat_pipeline import routing, routing_decision
from src.api.state import AppState
from src.backends.llama_server import LlamaServerBackend
from src.llm_primitives import LLMPrimitives
from src.model_server import InferenceResult
from src.roles import Role
from src.solo_isolation import resolve_strict_solo_role, strict_solo_scope

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import eval_tower  # noqa: E402
import run_solo_model_battery as battery  # noqa: E402

CHAT = import_module("src.api.routes.chat")


@pytest.mark.parametrize("delegation", [None, True, False])
def test_literal_role_is_strict_solo_only(delegation):
    request = ChatRequest(prompt="hello", force_role="worker_fast", allow_delegation=delegation)
    strict = delegation is False
    expected = "worker_fast" if strict else Role.WORKER_GENERAL
    assert resolve_strict_solo_role(" worker_fast ") == "worker_fast"
    assert resolve_strict_solo_role("worker_general") == str(Role.WORKER_GENERAL)
    assert routing_decision.normalize_ingress_role("worker_fast") is Role.WORKER_GENERAL
    assert CHAT._request_solo_role(request) == (expected if strict else None)
    with strict_solo_scope(CHAT._request_solo_role(request)):
        roles, strategy, *_ = routing_decision.select_initial_route(request, None, {}, False, {})
        assert roles == [expected]
        assert strategy == "forced"
        if strict:
            assert routing_decision.fence_nonserving_route([" worker_fast "], "forced") == (
                ["worker_fast"],
                "forced",
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "repl"])
async def test_chat_dispatches_and_reports_only_worker_fast(monkeypatch, mode):
    monkeypatch.setattr(routing, "ensure_memrl_initialized", Mock())
    monkeypatch.setenv("ORCHESTRATOR_FLEET_LAYER", "0")
    calls = []

    def serve(backend, role_config, request, on_chunk=None):
        calls.append((backend.config.base_url, request.role, role_config.name))
        output = "Hello from the isolated worker."
        if mode == "repl":
            output = '```python\nFINAL("Hello from the isolated worker.")\n```'
        return InferenceResult(
            role=request.role,
            output=output,
            tokens_generated=12,
            generation_speed=100.0,
            elapsed_time=0.12,
            success=True,
        )

    monkeypatch.setattr(LlamaServerBackend, "infer", serve)
    monkeypatch.setattr(LlamaServerBackend, "infer_stream_text", serve)
    state = MagicMock(spec=AppState)
    state.progress_logger = None
    state._real_primitives = None
    state.backend_pool = {}
    state.session_store = None
    state.registry = None
    state.hybrid_router = None
    state.health_tracker = None
    state.admission = None
    request = ChatRequest(
        prompt="Say hello",
        real_mode=True,
        force_mode=mode,
        force_role="worker_fast",
        allow_delegation=False,
        max_turns=1,
    )
    response = await CHAT.chat(request, None, state)
    assert response.answer == "Hello from the isolated worker."
    assert response.routed_to == "worker_fast"
    assert response.role_history == ["worker_fast"]
    assert calls == [("http://localhost:8102", "worker_fast", "worker_fast")]


def test_solo_slots_and_depth_override(monkeypatch):
    primitives = LLMPrimitives(mock_mode=True)
    monkeypatch.setattr(primitives, "_depth_model_overrides_enabled", True)
    monkeypatch.setattr(primitives, "_depth_role_overrides", {1: "worker_general"})
    monkeypatch.setattr(primitives, "server_urls", {"worker_general": "http://localhost:8070"})
    barrier = Barrier(4, timeout=5)

    def serve():
        with strict_solo_scope("worker_fast"), primitives._acquire_role("worker_fast"):
            barrier.wait()
            token = primitives._recursion_depth_ctx.set(2)
            try:
                assert primitives._resolve_depth_override_role("worker_fast") == "worker_fast"
            finally:
                primitives._recursion_depth_ctx.reset(token)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: serve(), range(4)))


@pytest.mark.parametrize(("override", "capacity"), [(None, 4), ("", 4), ("99", 8), ("0", 1)])
def test_eval_lane(monkeypatch, override, capacity):
    if override is None:
        monkeypatch.delenv("AUTOPILOT_WORKER_FAST_EVAL_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("AUTOPILOT_WORKER_FAST_EVAL_CONCURRENCY", override)
    lane = eval_tower._eval_resource_lane({"force_role": "worker_fast"})
    assert (lane.key, lane.role, lane.capacity, lane.units, lane.device) == (
        "http://localhost:8102",
        "worker_fast",
        capacity,
        1,
        "worker-fast-isolated",
    )


@pytest.mark.parametrize("reachable", [True, False])
def test_drain_includes_isolated_backend(monkeypatch, reachable):
    monkeypatch.setattr(
        eval_tower, "_configured_eval_backend_urls", lambda: ["http://localhost:8070"]
    )
    monkeypatch.setattr(
        eval_tower, "_wait_for_eval_api_lifecycle_drain", lambda **kw: {"success": True}
    )
    active_by_url = {"http://localhost:8102": 0} if reachable else {}
    drain = Mock(return_value={"success": True, "last_active": active_by_url})
    monkeypatch.setattr(eval_tower, "_wait_for_eval_backend_drain", drain)
    report = eval_tower._wait_for_eval_quiescence(
        api_url="http://localhost:8000",
        batch_id="batch",
        timeout_s=10,
        extra_backend_urls=["http://localhost:8102"],
    )
    assert report["success"] is reachable
    assert drain.call_args.kwargs["urls"] == ["http://localhost:8070", "http://localhost:8102"]


@pytest.mark.parametrize("reported_role", ["worker_fast", None])
def test_eval_records_wire_route_without_model_fallback(reported_role):
    question = {
        "id": "q1",
        "prompt": "Say yes",
        "expected": "yes",
        "force_role": "worker_fast",
        "allow_delegation": False,
    }

    def serve(request):
        payload = json.loads(request.content)
        assert payload["force_role"] == "worker_fast"
        assert payload["allow_delegation"] is False
        return httpx.Response(
            200,
            json={
                "answer": "yes",
                "model": "worker_fast",
                "routed_to": reported_role,
                "role_history": ["worker_fast"],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        result = eval_tower.EvalTower(timeout=300)._eval_question(question, client)
    assert result.correct, result.error
    row = eval_tower._compact_question_result(result)
    assert battery.route_leaks([row], "worker_fast")["leak_count"] == int(reported_role is None)


@pytest.mark.parametrize(
    "role", ["frontdoor", "worker_general", "coder_escalation", "architect_general"]
)
def test_worker_fast_battery_rejects_final_and_historical_leaks(role):
    result = battery.route_leaks(
        [
            {"qid": "clean", "route": "worker_fast", "role_history": ["worker_fast"]},
            {"qid": "final", "route": role, "role_history": ["worker_fast"]},
            {
                "qid": "history",
                "route": "worker_fast",
                "details": {"role_history": [role, "worker_fast"]},
            },
            {"qid": "unverified", "route": "worker_fast"},
        ],
        "worker_fast",
    )
    assert result["leak_count"] == 3
    assert result["leaked_qids"] == ["final", "history", "unverified"]


def test_battery_cli_preserves_worker_fast(monkeypatch, capsys):
    tower = Mock()

    def evaluate(tier, *, force_role, allow_delegation, **kwargs):
        assert force_role == "worker_fast"
        assert allow_delegation is False
        raise battery._DryRunDraw([])

    tower.evaluate.side_effect = evaluate
    monkeypatch.setattr(battery, "_DryRunTower", lambda **kwargs: tower)
    assert battery.main(["--dry-run", "--role", "worker_fast", "--tiers", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["meta"]["role"] == "worker_fast"


@pytest.mark.parametrize("overlay", [False, True])
def test_dashboard_solo_refs(monkeypatch, tmp_path, overlay):
    monkeypatch.setattr(dashboard_autopilot, "_T4_BASELINE_DIRS", [tmp_path])
    monkeypatch.delenv("ORCHESTRATOR_SOLO_MODEL_REFS_PATH", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_LFM25_SOLO_REFS_PATH", raising=False)
    anchor = tmp_path / "qwen4_solo_t1_t4_baseline_anchor.json"
    anchor_row = {"quality": 2.0, "task_rate_qph": 100}
    anchor.write_text(
        json.dumps({"meta": {"code_sha": "anchor"}, "tiers": dict.fromkeys("12", anchor_row)})
    )
    receipt = tmp_path / "lfm25_solo_t1_t4_baseline_measured.json"
    if overlay:
        receipt.write_text(
            json.dumps(
                {
                    "meta": {"code_sha": "fast"},
                    "tiers": {
                        "1": {
                            "quality": 1.23456,
                            "task_rate_qph": 456.78,
                            "n_questions": 10,
                            "leak_count": 0,
                            "pass_rate": 0.6,
                        },
                        "2": {"quality": 1, "task_rate_qph": float("inf")},
                        "3": {"quality": 1, "task_rate_qph": 100},
                    },
                }
            )
        )
    refs = dashboard_autopilot._load_solo_model_refs()
    assert refs["artifact_path"] == str(anchor)
    assert refs["code_sha"] == "anchor"
    assert set(refs["by_tier"]) == {"1", "2"}
    first, second = (
        next(ref for ref in refs["by_tier"][tier] if ref["id"] == "lfm25") for tier in "12"
    )
    assert not second["measured"]
    assert first["measured"] is overlay
    assert first["expandX"] is False
    if overlay:
        assert refs["lfm25_artifact_path"] == str(receipt)
        assert refs["lfm25_code_sha"] == "fast"
        assert (
            first["q"],
            first["qph"],
            first["n_questions"],
            first["leak_count"],
            first["pass_rate"],
        ) == (1.235, 456.8, 10, 0, 0.6)
        assert (
            first["basis"]
            == "measured solo worker_fast (:8102, allow_delegation=False, 4x eval concurrency)"
        )
    else:
        assert "lfm25_artifact_path" not in refs
        assert "lfm25_code_sha" not in refs


@pytest.mark.parametrize(
    ("unavailable", "malformed"),
    [(None, False), ("q38fn", False), ("q38fn", True), ("ds41f", False), ("ds41f", True)],
)
def test_dashboard_solo_refs_all_production_models(monkeypatch, tmp_path, unavailable, malformed):
    monkeypatch.setattr(dashboard_autopilot, "_T4_BASELINE_DIRS", [tmp_path])
    models = {
        "qwen4": ("qwen4", "ORCHESTRATOR_SOLO_MODEL_REFS_PATH"),
        "lfm25": ("lfm25", "ORCHESTRATOR_LFM25_SOLO_REFS_PATH"),
        "q38fn": ("qwen38_27b", "ORCHESTRATOR_QWEN38_27B_SOLO_REFS_PATH"),
        "ds41f": ("ds41f", "ORCHESTRATOR_DS41F_SOLO_REFS_PATH"),
    }
    bases = {
        "q38fn": (
            "measured solo coder_escalation (:8083, "
            "orcarouter_Qwen3.8-27B-Uncensored-Q8_0 + DFlash2-Q8_0, "
            "allow_delegation=False, 4x eval concurrency)"
        ),
        "ds41f": (
            "measured solo architect_general (:8074, DS41F-1214-AD-MXFP4, "
            "allow_delegation=False, 4x eval concurrency)"
        ),
    }
    receipts = {}
    anchor_rows = {}
    for index, (model, (stem, env)) in enumerate(models.items(), start=1):
        monkeypatch.delenv(env, raising=False)
        path = tmp_path / f"{stem}_solo_t1_t4_baseline_measured.json"
        tiers = {
            str(tier): {
                "quality": 1 + index / 10 + tier / 100,
                "task_rate_qph": 100 * index + tier,
                "n_questions": 10 * tier,
                "leak_count": index - 1,
                "pass_rate": (index + tier) / 10,
            }
            for tier in range(1, 5)
        }
        if model == "qwen4":
            anchor_rows = tiers
        if model == unavailable:
            if malformed:
                path.write_text('{"meta":')
            continue
        path.write_text(json.dumps({"meta": {"code_sha": model}, "tiers": tiers}))
        receipts[model] = (path, tiers)

    result = dashboard_autopilot._load_solo_model_refs()
    assert set(result["by_tier"]) == set("1234")
    for tier, refs in result["by_tier"].items():
        assert {ref["id"] for ref in refs} == models.keys()
        for ref in refs:
            model = ref["id"]
            prefix = "" if model == "qwen4" else f"{model}_"
            if model == unavailable:
                fallback = next(
                    baseline
                    for baseline in dashboard_autopilot._solo_tier_refs(tier, anchor_rows[tier])
                    if baseline["id"] == model
                )
                layout = ("shortLabel", "xLabel", "xRow", "xRowCount")
                assert {k: v for k, v in ref.items() if k not in layout} == fallback
                assert f"{prefix}artifact_path" not in result
                assert f"{prefix}code_sha" not in result
                continue
            path, tiers = receipts[model]
            row = tiers[tier]
            assert ref["measured"] is True
            assert ref["expandX"] is (model != "lfm25")
            assert (ref["q"], ref["qph"]) == (round(row["quality"], 3), row["task_rate_qph"])
            for field in ("n_questions", "leak_count", "pass_rate"):
                assert ref[field] == row[field]
            if model in bases:
                assert ref["basis"] == bases[model]
            assert result[f"{prefix}artifact_path"] == str(path)
            assert result[f"{prefix}code_sha"] == model
