"""Unit tests for HS-TD-2: observe-only per-turn self-check (noul)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.api.state import get_state, reset_state
from src.features import get_features, reset_features
from src.typed_decisions import (
    QuestionKind,
    SelfCheckInput,
    SelfCheckTelemetry,
    SelfCheckVerdict,
    build_primitives_self_check_checker,
    build_self_check_question,
    load_self_check_jsonl,
    offline_heuristic_self_check,
    per_turn_self_check_enabled,
    run_turn_self_check,
    run_turn_self_check_async,
    summarize_self_check_disagreements,
)


@pytest.fixture(autouse=True)
def _clean_env_and_state(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
        str(tmp_path / "missing_runtime_flags.json"),
    )
    monkeypatch.delenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_PER_TURN_SELF_CHECK_NOUL", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SELF_CHECK_LOG", raising=False)
    reset_features()
    reset_state()
    yield
    reset_features()
    reset_state()


class TestFlagDefaultsAndOffInvariance:
    def test_flag_defaults_false_in_test_and_prod(self):
        assert get_features(production=False).per_turn_self_check_noul is False
        assert get_features(production=True).per_turn_self_check_noul is False
        assert per_turn_self_check_enabled() is False

    @pytest.mark.parametrize(
        "env_name",
        [
            "ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL",
            "ORCHESTRATOR_FEATURE_PER_TURN_SELF_CHECK_NOUL",
        ],
    )
    def test_env_vars_enable_flag(self, monkeypatch, env_name):
        monkeypatch.setenv(env_name, "1")
        reset_features()
        assert per_turn_self_check_enabled() is True

    def test_flag_off_makes_zero_checker_calls_and_writes_no_log(self, tmp_path):
        calls = 0

        def _checker(_inp: SelfCheckInput) -> bool:
            nonlocal calls
            calls += 1
            return True

        log_path = tmp_path / "self_check.jsonl"
        inp = SelfCheckInput(prompt="Summarize A", response_text="A is summarized.")
        sync_res = run_turn_self_check(inp, checker=_checker, log_path=log_path)
        async_res = asyncio.run(run_turn_self_check_async(inp, checker=_checker, log_path=log_path))

        assert sync_res is None
        assert async_res is None
        assert calls == 0
        assert not log_path.exists()

    def test_v1_route_flag_off_byte_identical_no_self_check_metadata(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
        reset_features()
        with TestClient(app, raise_server_exceptions=False) as client:
            state = get_state()
            state.registry = MagicMock()
            primitives = MagicMock()
            primitives.llm_call.return_value = "Direct answer"
            primitives.total_tokens_generated = 5
            import src.llm_primitives as llm_primitives_module

            monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "hi"}],
                    "x_disable_repl": True,
                    "x_show_routing": True,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["choices"][0]["message"]["content"] == "Direct answer"
            assert "self_check" not in body["x_orchestrator_metadata"]

    def test_chat_route_flag_off_omits_self_check_field(self):
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/chat", json={"prompt": "Hello", "mock_mode": True})
            assert resp.status_code == 200
            data = resp.json()
            assert "self_check" not in data


class TestObserveOnlyAndFailOpenContract:
    def test_gating_disabled_invariant_enforced(self):
        with pytest.raises(ValueError, match="gating_disabled must be True"):
            SelfCheckTelemetry(
                satisfied=True,
                confidence=0.9,
                disagreement_flag=False,
                latency_ms=1.0,
                tokens_used=0,
                gating_disabled=False,  # type: ignore[arg-type]
            )

    def test_question_is_noul(self):
        q = build_self_check_question()
        assert q.kind is QuestionKind.NOUL
        assert q.id == "turn_satisfied_task"

    def test_offline_heuristic_distinguishes_outcomes(self):
        ok = offline_heuristic_self_check(
            SelfCheckInput(
                prompt="Explain binary search",
                response_text="Binary search repeatedly halves a sorted array in O(log n).",
                finish_reason="stop",
            )
        )
        assert ok.satisfied is True
        assert 0.7 <= ok.confidence <= 0.95
        assert ok.tokens_used == 0

        empty = offline_heuristic_self_check(
            SelfCheckInput(prompt="Explain binary search", response_text="   ", finish_reason="stop")
        )
        assert empty.satisfied is False
        assert empty.confidence >= 0.9

        tool_turn = offline_heuristic_self_check(
            SelfCheckInput(
                prompt="Open foo.py",
                response_text="",
                finish_reason="tool_calls",
                tool_calls_count=1,
            )
        )
        assert tool_turn.satisfied is True

        trunc = offline_heuristic_self_check(
            SelfCheckInput(prompt="Write poem", response_text="Roses are", finish_reason="length")
        )
        assert trunc.satisfied is False

        err = offline_heuristic_self_check(
            SelfCheckInput(prompt="Test", response_text="[ERROR: backend down]", error_code=502)
        )
        assert err.satisfied is False

    def test_flag_on_unsatisfied_never_mutates_or_blocks_v1_response(self, monkeypatch, tmp_path):
        log_path = tmp_path / "v1_self_check.jsonl"
        monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
        monkeypatch.setenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", "1")
        monkeypatch.setenv("ORCHESTRATOR_SELF_CHECK_LOG", str(log_path))
        reset_features()

        with TestClient(app, raise_server_exceptions=False) as client:
            state = get_state()
            state.registry = MagicMock()

            async def _negative_checker(_inp: SelfCheckInput) -> SelfCheckVerdict:
                return SelfCheckVerdict(
                    satisfied=False,
                    confidence=0.91,
                    tokens_used=19,
                    checker_source="stub_worker",
                )

            state.self_check_checker = _negative_checker
            primitives = MagicMock()
            primitives.llm_call.return_value = "Original unmodified reply"
            primitives.total_tokens_generated = 11
            import src.llm_primitives as llm_primitives_module

            monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Answer concisely"}],
                    "x_disable_repl": True,
                    "x_show_routing": True,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["choices"][0]["message"]["content"] == "Original unmodified reply"
            assert body["choices"][0]["finish_reason"] == "stop"

            sc = body["x_orchestrator_metadata"]["self_check"]
            assert sc["satisfied"] is False
            assert sc["confidence"] == pytest.approx(0.91)
            assert sc["tokens_used"] == 19
            assert sc["gating_disabled"] is True
            assert sc["fallback_reason"] is None

        rows = load_self_check_jsonl(log_path)
        assert len(rows) == 1
        assert rows[0]["satisfied"] is False
        assert rows[0]["gating_disabled"] is True

    def test_flag_on_raising_checker_fails_open_on_v1_and_chat(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
        monkeypatch.setenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", "1")
        reset_features()

        def _exploding_checker(_inp: SelfCheckInput) -> bool:
            raise RuntimeError("worker sidecar down")

        with TestClient(app, raise_server_exceptions=False) as client:
            state = get_state()
            state.registry = MagicMock()
            state.self_check_checker = _exploding_checker
            primitives = MagicMock()
            primitives.llm_call.return_value = "Preserved despite checker crash"
            primitives.total_tokens_generated = 8
            import src.llm_primitives as llm_primitives_module

            monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Say hi"}],
                    "x_disable_repl": True,
                    "x_show_routing": True,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["choices"][0]["message"]["content"] == "Preserved despite checker crash"
            sc = body["x_orchestrator_metadata"]["self_check"]
            assert sc["gating_disabled"] is True
            assert sc["fallback_reason"] == "checker_error:RuntimeError"
            assert sc["confidence"] == 0.0

        # Also verify /chat mock mode fails open cleanly when checker raises
        monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "true")
        reset_features()
        with TestClient(app, raise_server_exceptions=False) as client:
            state = get_state()
            state.self_check_checker = _exploding_checker
            chat_resp = client.post("/chat", json={"prompt": "Hello", "mock_mode": True})
            assert chat_resp.status_code == 200
            data = chat_resp.json()
            assert "[MOCK]" in data["answer"]
            assert data["self_check"]["gating_disabled"] is True
            assert data["self_check"]["fallback_reason"] == "checker_error:RuntimeError"

    def test_async_timeout_fails_open(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", "1")
        reset_features()

        async def _slow_checker(_inp: SelfCheckInput) -> bool:
            await asyncio.sleep(0.2)
            return True

        telemetry = asyncio.run(
            run_turn_self_check_async(
                SelfCheckInput(prompt="q", response_text="a"),
                checker=_slow_checker,
                timeout_s=0.01,
            )
        )
        assert telemetry is not None
        assert telemetry.gating_disabled is True
        assert telemetry.fallback_reason == "timeout"
        assert telemetry.satisfied is False
        assert telemetry.confidence == 0.0

    def test_invalid_checker_return_type_fails_open(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", "1")
        reset_features()

        telemetry = run_turn_self_check(
            SelfCheckInput(prompt="q", response_text="a"),
            checker=lambda _inp: "not-a-valid-verdict",  # type: ignore[arg-type, return-value]
        )
        assert telemetry is not None
        assert telemetry.gating_disabled is True
        assert telemetry.fallback_reason == "checker_error:ValueError"

    def test_primitives_typed_decision_checker_bridge(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", "1")
        reset_features()

        class _FakePrimitives:
            def __init__(self) -> None:
                self.total_tokens_generated = 100

            def llm_call(self, prompt: str, **kwargs):
                assert "turn_satisfied_task" in prompt
                assert kwargs.get("role") == "worker_general"
                self.total_tokens_generated += 27
                return json.dumps(
                    {
                        "answers": {
                            "turn_satisfied_task": {
                                "noul": False,
                                "probabilities": {"true": 0.15, "false": 0.85},
                                "confidence": 0.85,
                            }
                        }
                    }
                )

        checker = build_primitives_self_check_checker(_FakePrimitives(), role="worker_general")
        telemetry = run_turn_self_check(
            SelfCheckInput(
                prompt="Fix bug",
                response_text="Could not locate file",
                role="frontdoor",
                turn=2,
                downstream_satisfied=True,
            ),
            checker=checker,
        )
        assert telemetry is not None
        assert telemetry.satisfied is False
        assert telemetry.confidence == pytest.approx(0.70)
        assert telemetry.tokens_used == 27
        assert telemetry.disagreement_flag is True
        assert telemetry.gating_disabled is True
        assert telemetry.fallback_reason is None


class TestDisagreementSamplingAndCostTelemetry:
    def test_summarize_disagreements_and_per_turn_overhead(self, tmp_path):
        records = [
            SelfCheckTelemetry(
                satisfied=True,
                confidence=0.90,
                disagreement_flag=False,
                latency_ms=10.0,
                tokens_used=20,
                gating_disabled=True,
                role="worker_general",
                turn=1,
                mode="repl",
                downstream_satisfied=True,
                record_id="r1",
            ),
            SelfCheckTelemetry(
                satisfied=True,
                confidence=0.80,
                disagreement_flag=True,
                latency_ms=20.0,
                tokens_used=30,
                gating_disabled=True,
                role="worker_general",
                turn=2,
                mode="repl",
                downstream_satisfied=False,
                record_id="r2",
            ),
            SelfCheckTelemetry(
                satisfied=False,
                confidence=0.70,
                disagreement_flag=True,
                latency_ms=30.0,
                tokens_used=40,
                gating_disabled=True,
                role="worker_general",
                turn=3,
                mode="repl",
                downstream_satisfied=True,
                record_id="r3",
            ),
            SelfCheckTelemetry(
                satisfied=False,
                confidence=0.60,
                disagreement_flag=False,
                latency_ms=40.0,
                tokens_used=50,
                gating_disabled=True,
                role="worker_general",
                turn=4,
                mode="repl",
                downstream_satisfied=False,
                record_id="r4",
            ),
            SelfCheckTelemetry(
                satisfied=False,
                confidence=0.0,
                disagreement_flag=False,
                latency_ms=50.0,
                tokens_used=0,
                gating_disabled=True,
                fallback_reason="timeout",
                role="worker_general",
                turn=5,
                mode="repl",
                downstream_satisfied=None,
                record_id="r5",
            ),
        ]

        summary_a = summarize_self_check_disagreements(records, sample_size=1, seed=42)
        summary_b = summarize_self_check_disagreements(records, sample_size=1, seed=42)
        assert summary_a == summary_b

        assert summary_a["total_turns"] == 5
        assert summary_a["scored_turns"] == 4
        assert summary_a["fallback_turns"] == 1
        assert summary_a["satisfied_count"] == 2
        assert summary_a["unsatisfied_count"] == 3
        assert summary_a["agreement_count"] == 2
        assert summary_a["disagreement_count"] == 2
        assert summary_a["disagreement_rate"] == pytest.approx(0.5)
        assert summary_a["false_positive_count"] == 1
        assert summary_a["false_negative_count"] == 1
        assert summary_a["latency_ms_p50"] == pytest.approx(30.0)
        assert summary_a["latency_ms_p95"] == pytest.approx(48.0)
        assert summary_a["tokens_used_total"] == 140
        assert summary_a["tokens_used_mean"] == pytest.approx(28.0)
        assert summary_a["tokens_used_p50"] == pytest.approx(30.0)
        assert summary_a["mean_confidence_agreed"] == pytest.approx(0.75)
        assert summary_a["mean_confidence_disagreed"] == pytest.approx(0.75)
        assert len(summary_a["sampled_disagreements"]) == 1
        assert summary_a["sampled_disagreements"][0]["disagreement_type"] in {
            "false_positive",
            "false_negative",
        }

        # Also check JSONL round-trip with external downstream_outcomes mapping
        log_file = tmp_path / "sc_summary.jsonl"
        log_file.write_text(
            "\n".join(json.dumps(r.to_dict()) for r in records) + "\n",
            encoding="utf-8",
        )
        loaded = load_self_check_jsonl(log_file)
        summary_from_jsonl = summarize_self_check_disagreements(
            loaded,
            downstream_outcomes={"r5": True},
            sample_size=5,
        )
        assert summary_from_jsonl["scored_turns"] == 5
        assert summary_from_jsonl["disagreement_count"] == 3
        assert len(summary_from_jsonl["sampled_disagreements"]) == 3

    def test_v1_streaming_flag_on_records_self_check_without_mutating_chunks(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
        monkeypatch.setenv("ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL", "1")
        reset_features()

        with TestClient(app, raise_server_exceptions=False) as client:
            state = get_state()
            state.registry = MagicMock()
            state.self_check_checker = lambda _inp: {"satisfied": True, "confidence": 0.88, "tokens_used": 12}

            primitives = MagicMock()
            primitives.llm_call.return_value = "Streamed content intact"
            primitives.total_tokens_generated = 9
            import src.llm_primitives as llm_primitives_module

            monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Stream test"}],
                    "x_disable_repl": True,
                    "x_show_routing": True,
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert "Streamed content intact" in resp.text
            data_lines = [
                json.loads(ln[6:])
                for ln in resp.text.splitlines()
                if ln.startswith("data: ") and ln != "data: [DONE]"
            ]
            meta_chunks = [c for c in data_lines if "x_orchestrator_metadata" in c]
            assert len(meta_chunks) == 1
            sc = meta_chunks[0]["x_orchestrator_metadata"]["self_check"]
            assert sc["satisfied"] is True
            assert sc["confidence"] == pytest.approx(0.88)
            assert sc["tokens_used"] == 12
            assert sc["gating_disabled"] is True
