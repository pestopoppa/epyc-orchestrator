"""Regression coverage for Pareto payload caching and chat worker offload."""

import asyncio
import os
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes import chat, dashboard
from src.api.routes.chat_utils import RoutingResult
from src.api.routes.dashboard_autopilot import (
    build_pareto_response,
    clear_pareto_response_cache,
)


@pytest.fixture
def pareto_inputs(tmp_path, monkeypatch):
    paths = {
        "journal": tmp_path / "journal.jsonl",
        "shard": tmp_path / "journal_1.jsonl",
        "state": tmp_path / "state.json",
        "anchor": tmp_path / "anchor.json",
        "overlay": tmp_path / "overlay.json",
        "q38fn": tmp_path / "q38fn.json",
        "ds41f": tmp_path / "ds41f.json",
        "sealed": tmp_path / "sealed.json",
    }
    for path in paths.values():
        path.write_text("{}")
    monkeypatch.setattr(dashboard, "_AUTOPILOT_JOURNAL_PATH", paths["journal"])
    monkeypatch.setattr(dashboard, "_AUTOPILOT_STATE_PATH", paths["state"])
    monkeypatch.setenv("ORCHESTRATOR_SOLO_MODEL_REFS_PATH", str(paths["anchor"]))
    monkeypatch.setenv("ORCHESTRATOR_LFM25_SOLO_REFS_PATH", str(paths["overlay"]))
    monkeypatch.setenv("ORCHESTRATOR_QWEN38_27B_SOLO_REFS_PATH", str(paths["q38fn"]))
    monkeypatch.setenv("ORCHESTRATOR_DS41F_SOLO_REFS_PATH", str(paths["ds41f"]))
    monkeypatch.setenv("ORCHESTRATOR_T4_SEALED_BASELINE_PATH", str(paths["sealed"]))
    monkeypatch.setattr(dashboard, "_read_autopilot_journal_rows", Mock(return_value=[]))
    replay = Mock(return_value={"journal_max_trial_id": 1})
    monkeypatch.setattr(dashboard, "_pareto_from_journal", replay)
    clear_pareto_response_cache()
    yield paths, replay
    clear_pareto_response_cache()


async def test_pareto_cache_hit_and_clear(pareto_inputs):
    _, replay = pareto_inputs
    first = await build_pareto_response(dashboard)
    second = await build_pareto_response(dashboard, scope=" CURRENT ")
    assert second.body == first.body
    assert second.headers == first.headers
    replay.assert_called_once()

    clear_pareto_response_cache()
    await build_pareto_response(dashboard)
    assert replay.call_count == 2


@pytest.mark.parametrize(
    ("target", "change"),
    [
        ("journal", "mtime"),
        ("shard", "size"),
        ("state", "mtime"),
        ("state", "size"),
        ("anchor", "mtime"),
        ("overlay", "size"),
        ("sealed", "mtime"),
        ("q38fn", "mtime"),
        ("ds41f", "size"),
    ],
)
async def test_pareto_cache_invalidates_on_file_stat_change(pareto_inputs, target, change):
    paths, replay = pareto_inputs
    await build_pareto_response(dashboard)
    path = paths[target]
    stat = path.stat()
    if change == "size":
        path.write_text("{}\n")
    mtime_ns = stat.st_mtime_ns + (1_000_000_000 if change == "mtime" else 0)
    os.utime(path, ns=(stat.st_atime_ns, mtime_ns))

    updated = await build_pareto_response(dashboard)
    assert replay.call_count == 2
    assert (await build_pareto_response(dashboard)).body == updated.body
    assert replay.call_count == 2


@pytest.mark.parametrize("target", ["state", "overlay", "journals"])
async def test_pareto_bypasses_cache_when_inputs_are_missing(pareto_inputs, target):
    paths, replay = pareto_inputs
    if target == "journals":
        paths["journal"].unlink()
        paths["shard"].unlink()
    else:
        paths[target].unlink()
    await build_pareto_response(dashboard)
    await build_pareto_response(dashboard)
    assert replay.call_count == 2


async def test_pareto_cache_invalidates_on_replay_replacement(pareto_inputs, monkeypatch):
    _, replay = pareto_inputs
    await build_pareto_response(dashboard)
    replacement = Mock(return_value={"journal_max_trial_id": 2})
    monkeypatch.setattr(dashboard, "_pareto_from_journal", replacement)
    await build_pareto_response(dashboard)
    replay.assert_called_once()
    replacement.assert_called_once()


async def test_chat_preprocess_and_plan_review_leave_event_loop_responsive(monkeypatch):
    loop = asyncio.get_running_loop()
    event_loop_thread = threading.get_ident()
    request = ChatRequest(prompt="Review this plan", real_mode=True)
    state = object()
    routing = RoutingResult(
        task_id="test", task_ir={}, use_mock=False, routing_decision=["frontdoor"]
    )
    primitives = Mock(request_context=Mock(return_value=nullcontext()))
    stages = []

    class ReviewReached(Exception):
        pass

    def check_offload(stage):
        assert threading.get_ident() != event_loop_thread
        loop_callback_ran = threading.Event()
        loop.call_soon_threadsafe(loop_callback_ran.set)
        assert loop_callback_ran.wait(timeout=2)
        stages.append(stage)

    def preprocess(*args):
        assert args == (request, state, routing)
        check_offload("preprocess")

    def plan_review(*args):
        assert args == (request, routing, primitives, state)
        check_offload("plan_review")
        raise ReviewReached

    monkeypatch.setattr(
        chat,
        "features",
        lambda: SimpleNamespace(script_interception=False, predispatch_risk_classifier=False),
    )
    monkeypatch.setattr(chat, "_route_request_async", AsyncMock(return_value=routing))
    monkeypatch.setattr(chat, "_preprocess", preprocess)
    monkeypatch.setattr(chat, "_init_primitives", Mock(return_value=primitives))
    monkeypatch.setattr(chat, "_plan_review_gate", plan_review)

    with pytest.raises(ReviewReached):
        await chat._handle_chat(request, state)
    assert stages == ["preprocess", "plan_review"]
