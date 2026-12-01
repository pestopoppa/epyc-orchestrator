"""Unit and replay-compatibility tests for RTG-ASK-TELEMETRY (routing-program.md:56-59)."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from orchestration.repl_memory.progress_logger import (
    EventType,
    ProgressEntry,
    ProgressLogger,
    ProgressReader,
)
from src.api.routes.chat_pipeline import stages
from src.backends.llama_server import LlamaServerBackend
from src.features import Features, get_features, reset_features, set_features
from src.generation_monitor import GenerationMonitor, MonitorConfig
from src.inference.model_server import InferenceRequest
from src.llm_primitives import LLMPrimitives
from src.orchestration import ask_telemetry as at
from src.orchestration import consultation
from src.repl_environment import REPLEnvironment


_REPLAY_SCRIPT = Path("/workspace/scripts/analysis/rtg_ask1_log_replay.py")


@pytest.fixture(autouse=True)
def _reset_flag_singleton():
    reset_features()
    yield
    reset_features()


def _enable_ask_telemetry(enabled: bool = True, **extra) -> None:
    set_features(Features(rtg_ask_telemetry=enabled, **extra))


def _make_logger(tmp_path: Path) -> ProgressLogger:
    return ProgressLogger(log_dir=tmp_path, buffer_size=1)


def _read_jsonl(tmp_path: Path) -> list[dict]:
    rows = []
    for path in sorted(tmp_path.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# 1. Feature flag & spec posture
# ---------------------------------------------------------------------------


class TestFlagPosture:
    def test_default_off_in_dataclass_test_and_prod(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing.json"))
        monkeypatch.delenv("ORCHESTRATOR_RTG_ASK_TELEMETRY", raising=False)
        monkeypatch.delenv("ORCHESTRATOR_FEATURE_RTG_ASK_TELEMETRY", raising=False)
        assert Features().rtg_ask_telemetry is False
        assert get_features(production=False).rtg_ask_telemetry is False
        assert get_features(production=True).rtg_ask_telemetry is False

    @pytest.mark.parametrize(
        "env_key",
        ["ORCHESTRATOR_RTG_ASK_TELEMETRY", "ORCHESTRATOR_FEATURE_RTG_ASK_TELEMETRY"],
    )
    def test_env_vars_enable_flag(self, monkeypatch, tmp_path, env_key):
        monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing.json"))
        monkeypatch.delenv("ORCHESTRATOR_RTG_ASK_TELEMETRY", raising=False)
        monkeypatch.delenv("ORCHESTRATOR_FEATURE_RTG_ASK_TELEMETRY", raising=False)
        monkeypatch.setenv(env_key, "1")
        assert get_features(production=False).rtg_ask_telemetry is True
        assert get_features(production=True).rtg_ask_telemetry is True


# ---------------------------------------------------------------------------
# 2. Flag-OFF zero-overhead / no-op parity
# ---------------------------------------------------------------------------


class TestFlagOffNoOp:
    def test_emitters_short_circuit_without_touching_inputs(self):
        _enable_ask_telemetry(False)

        class _Boom:
            def __getattr__(self, name):
                raise AssertionError(f"flag-off must not access {name}")

        boom = _Boom()
        assert at.emit_ask_entropy(progress_logger=boom, task_id="t1", monitor=boom) is False
        assert at.emit_escalate_handoff(progress_logger=boom, task_id="t1", primitives=boom) is False
        assert (
            at.emit_consult_event(
                progress_logger=boom,
                task_id="t1",
                skill="review_before_commit",
                consultant_role="architect_critic",
                requester_role="frontdoor",
                primitives=boom,
            )
            is False
        )

    def test_flag_off_monitored_call_escalate_consult_and_payload_unchanged(self, tmp_path):
        _enable_ask_telemetry(False)
        pl = _make_logger(tmp_path)

        # Monitored call logs nothing and does not populate snapshot ContextVar
        prim = LLMPrimitives(mock_mode=True)
        mon = GenerationMonitor(mock_mode=True)
        res = prim.llm_call_monitored(
            "solve x", role="frontdoor", monitor=mon, progress_logger=pl, task_id="t-off-1"
        )
        assert res.tokens_generated > 0
        assert prim.get_last_entropy_snapshot() is None

        # REPL _escalate logs nothing and does not add _escalation_handoff_logged
        repl = REPLEnvironment(
            context="ctx",
            llm_primitives=prim,
            role="frontdoor",
            progress_logger=pl,
            task_id="t-off-1",
        )
        ack = repl._escalate("too complex", target_role="architect_general")
        assert "ESCALATION REQUESTED" in ack
        assert "_escalation_handoff_logged" not in repl.artifacts

        # ProgressLogger.log_consult writes ONLY legacy DELEGATION_DECISION
        pl.log_consult(
            task_id="t-off-1",
            skill="review_before_commit",
            consultant_role="architect_critic",
            requester_role="frontdoor",
            confidence=0.8,
        )
        rows = _read_jsonl(tmp_path)
        assert [r["event_type"] for r in rows] == ["delegation_decision"]

        # LlamaServerBackend._build_payload does not inject n_probs when flag is OFF
        backend = LlamaServerBackend()
        role_cfg = NS(name="frontdoor", acceleration=NS(temperature=0.0), generation_defaults=None)
        req = InferenceRequest(role="frontdoor", prompt="hello", n_tokens=64)
        payload = backend._build_payload(role_cfg, req)
        assert "n_probs" not in payload


# ---------------------------------------------------------------------------
# 3. Entropy math + GenerationMonitor + completion_probabilities extraction
# ---------------------------------------------------------------------------


class TestEntropyExtraction:
    def test_completion_probabilities_matches_generation_monitor_entropy(self):
        logits = [2.0, 1.0, 0.5, -0.5]
        mon = GenerationMonitor()
        expected = mon._compute_entropy(logits)

        # Convert logits to exact logprobs: lp_i = logit_i - logsumexp(logits)
        m = max(logits)
        lse = m + math.log(sum(math.exp(x - m) for x in logits))
        logprobs = [x - lse for x in logits]
        probs = [math.exp(lp) for lp in logprobs]

        # OpenAI /v1/chat/completions shape
        rows_oai = [{"top_logprobs": [{"token": f"t{i}", "logprob": lp} for i, lp in enumerate(logprobs)]}]
        snap_oai = at.entropy_from_completion_probabilities(rows_oai)
        assert snap_oai is not None
        assert snap_oai.source == "completion_probabilities"
        assert snap_oai.tokens_generated == 1
        assert snap_oai.avg_token_entropy == pytest.approx(expected, rel=1e-6)
        assert snap_oai.current_entropy == pytest.approx(expected, rel=1e-6)

        # llama.cpp /completion shape
        rows_llama = [
            {"probs": [{"tok_str": f"t{i}", "prob": p} for i, p in enumerate(probs)]},
            {"probs": [{"tok_str": "a", "prob": 0.5}, {"tok_str": "b", "prob": 0.5}]},
        ]
        snap_llama = at.entropy_from_completion_probabilities(rows_llama)
        assert snap_llama is not None
        ln2 = math.log(2.0)
        assert snap_llama.tokens_generated == 2
        assert snap_llama.current_entropy == pytest.approx(ln2, rel=1e-6)
        assert snap_llama.avg_token_entropy == pytest.approx((expected + ln2) / 2.0, rel=1e-6)

    def test_single_token_logprob_surprisal_fallback(self):
        rows = [{"token": "x", "logprob": -0.5}, {"token": "y", "logprob": -1.5}]
        snap = at.entropy_from_completion_probabilities(rows)
        assert snap is not None
        assert snap.source == "completion_probabilities_surprisal"
        assert snap.avg_token_entropy == pytest.approx(1.0)
        assert snap.current_entropy == pytest.approx(1.5)
        assert snap.max_entropy_spike == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Flag-ON emission across all three event types
# ---------------------------------------------------------------------------


class TestFlagOnTelemetryEmission:
    def test_monitored_call_logs_ask_entropy_normal_and_abort(self, tmp_path):
        _enable_ask_telemetry(True)
        pl = _make_logger(tmp_path)
        prim = LLMPrimitives(mock_mode=True)

        # Normal scenario
        mon_ok = GenerationMonitor(mock_mode=True)
        mon_ok.set_mock_scenario("normal")
        res_ok = prim.llm_call_monitored(
            "compute 2+2", role="frontdoor", monitor=mon_ok, progress_logger=pl, task_id="ep-ok"
        )
        assert res_ok.aborted is False
        assert res_ok.avg_token_entropy == pytest.approx(mon_ok.get_health().avg_token_entropy)
        assert res_ok.current_entropy == pytest.approx(mon_ok.get_health().current_entropy)

        # High-entropy abort scenario
        cfg = MonitorConfig(min_tokens_before_abort=10, entropy_sustained_count=5)
        mon_hi = GenerationMonitor(mock_mode=True, config=cfg)
        mon_hi.set_mock_scenario("high_entropy")
        res_hi = prim.llm_call_monitored(
            "hard task", role="frontdoor", monitor=mon_hi, progress_logger=pl, task_id="ep-hi"
        )
        assert res_hi.aborted is True
        assert res_hi.avg_token_entropy is not None and res_hi.current_entropy is not None

        rows = _read_jsonl(tmp_path)
        assert len(rows) == 2
        assert all(r["event_type"] == EventType.ASK_ENTROPY.value for r in rows)
        r_ok, r_hi = rows
        assert r_ok["task_id"] == "ep-ok"
        assert r_ok["data"]["ask_point"] == "monitored_generation"
        assert r_ok["data"]["source"] == "generation_monitor"
        assert r_ok["data"]["avg_token_entropy"] == pytest.approx(res_ok.avg_token_entropy, abs=1e-5)
        assert r_ok["data"]["current_entropy"] == pytest.approx(res_ok.current_entropy, abs=1e-5)
        assert r_ok["data"]["aborted"] is False

        assert r_hi["task_id"] == "ep-hi"
        assert r_hi["data"]["aborted"] is True
        assert r_hi["data"]["abort_reason"] == "high_entropy"
        assert r_hi["data"]["avg_token_entropy"] > r_ok["data"]["avg_token_entropy"]

    def test_quality_escalate_logs_ask_entropy_for_non_escalated_and_escalated(
        self, tmp_path, monkeypatch
    ):
        _enable_ask_telemetry(True, generation_monitor=True)
        pl = _make_logger(tmp_path)
        from src.trace import approval_live as live

        monkeypatch.setattr(live, "DEFAULT_DB_PATH", tmp_path / "trace.sqlite")
        monkeypatch.setattr(stages, "_detect_output_quality_issue", lambda ans: "repetition" if "bad" in ans else None)

        probs_low = [{"probs": [{"tok_str": "a", "prob": 0.95}, {"tok_str": "b", "prob": 0.05}]}]
        probs_high = [{"probs": [{"tok_str": "a", "prob": 0.5}, {"tok_str": "b", "prob": 0.5}]}]

        p = NS(
            llm_call=MagicMock(return_value="escalated answer"),
            get_last_inference_meta=lambda: {"completion_probabilities": probs_low},
            registry=None,
        )
        # Non-escalated episode still logs ask-point entropy
        out, role = stages._quality_escalate(
            "good answer here with plenty of words",
            "prompt",
            p,
            "frontdoor",
            progress_logger=pl,
            task_id="ep-noesc",
        )
        assert role == "frontdoor"
        p.llm_call.assert_not_called()

        # Escalated episode also logs ask-point entropy before re-answering
        p.get_last_inference_meta = lambda: {"completion_probabilities": probs_high}
        out2, role2 = stages._quality_escalate(
            "bad answer here with plenty of words",
            "prompt",
            p,
            "frontdoor",
            progress_logger=pl,
            task_id="ep-esc",
        )
        assert out2 == "escalated answer"
        assert str(role2) == "coder_escalation"

        rows = _read_jsonl(tmp_path)
        assert [r["event_type"] for r in rows] == ["ask_entropy", "ask_entropy"]
        assert [r["task_id"] for r in rows] == ["ep-noesc", "ep-esc"]
        assert rows[0]["data"]["ask_point"] == "quality_check"
        assert rows[1]["data"]["avg_token_entropy"] > rows[0]["data"]["avg_token_entropy"]

    def test_repl_escalate_logs_escalate_handoff_and_graph_deduplicates(self, tmp_path):
        _enable_ask_telemetry(True)
        pl = _make_logger(tmp_path)
        prim = LLMPrimitives(mock_mode=True)
        mon = GenerationMonitor(mock_mode=True)
        mon.set_mock_scenario("high_entropy")
        # Seed request-local entropy snapshot via monitored call (no logger passed here)
        prim.llm_call_monitored("prompt", role="coder_escalation", monitor=mon)

        repl = REPLEnvironment(
            context="ctx",
            llm_primitives=prim,
            role="coder_escalation",
            progress_logger=pl,
            task_id="ep-handoff",
        )
        ack = repl._escalate("need architecture review", target_role="reviewer_agent")
        assert "architect_critic" in ack
        assert repl.artifacts["_escalation_handoff_logged"] is True

        rows = _read_jsonl(tmp_path)
        assert len(rows) == 1
        ev = rows[0]
        assert ev["event_type"] == EventType.ESCALATE_HANDOFF.value
        assert ev["task_id"] == "ep-handoff"
        assert ev["data"]["from_role"] == "coder_escalation"
        assert ev["data"]["target_role"] == "architect_critic"
        assert ev["data"]["reason"] == "need architecture review"
        assert ev["data"]["source"] == "repl_escalate_tool"
        assert ev["data"]["avg_token_entropy"] is not None
        assert ev["data"]["current_entropy"] is not None

        # Verify ProgressReader round-trips the new EventType cleanly
        entries = ProgressReader(tmp_path).read_recent(days=2)
        assert any(e.event_type == EventType.ESCALATE_HANDOFF for e in entries)

    def test_graph_coder_node_deduplicates_when_repl_logged_and_emits_otherwise(
        self, tmp_path, monkeypatch
    ):
        _enable_ask_telemetry(True)
        pl = _make_logger(tmp_path)
        from src.graph import nodes as graph_nodes
        from src.trace import approval_live as live

        monkeypatch.setattr(live, "DEFAULT_DB_PATH", tmp_path / "trace.sqlite")

        # Case 1: _escalation_handoff_logged=True -> CoderNode must NOT emit a duplicate
        async def fake_turn_logged(ctx, role):
            return (
                "",
                None,
                False,
                {
                    "_escalation_requested": True,
                    "_escalation_reason": "already logged by repl",
                    "_escalation_handoff_logged": True,
                },
            )

        monkeypatch.setattr(graph_nodes, "_execute_turn", fake_turn_logged)
        state1 = NS(
            task_id="g-dedup",
            prompt="p",
            turns=1,
            max_turns=5,
            last_output="",
            artifacts={},
            escalation_count=0,
            consecutive_failures=0,
            current_role="coder_escalation",
            role_history=["coder_escalation"],
            record_role=lambda r: None,
        )
        ctx1 = NS(state=state1, deps=NS(progress_logger=pl, primitives=None))
        nxt = asyncio.run(graph_nodes.CoderNode().run(ctx1))
        assert isinstance(nxt, graph_nodes.ArchitectNode)

        # Case 2: synthetic _escalation_requested without _escalation_handoff_logged -> emits 1
        async def fake_turn_unlogged(ctx, role):
            return (
                "",
                None,
                False,
                {
                    "_escalation_requested": True,
                    "_escalation_reason": "synthetic escalation",
                },
            )

        monkeypatch.setattr(graph_nodes, "_execute_turn", fake_turn_unlogged)
        state2 = NS(
            task_id="g-synth",
            prompt="p",
            turns=1,
            max_turns=5,
            last_output="",
            artifacts={},
            escalation_count=0,
            consecutive_failures=0,
            current_role="coder_escalation",
            role_history=["coder_escalation"],
            record_role=lambda r: None,
        )
        ctx2 = NS(state=state2, deps=NS(progress_logger=pl, primitives=None))
        asyncio.run(graph_nodes.CoderNode().run(ctx2))

        rows = _read_jsonl(tmp_path)
        handoffs = [r for r in rows if r["event_type"] == EventType.ESCALATE_HANDOFF.value]
        assert len(handoffs) == 1
        assert handoffs[0]["task_id"] == "g-synth"
        assert handoffs[0]["data"]["source"] == "graph_handoff"

    def test_consult_events_emitted_as_own_event_type(self, tmp_path, monkeypatch):
        _enable_ask_telemetry(True)
        pl = _make_logger(tmp_path)

        # 1. ProgressLogger.log_consult emits both DELEGATION_DECISION and CONSULT_EVENT
        pl.log_consult(
            task_id="c-1",
            skill="review_before_commit",
            consultant_role="architect_critic",
            requester_role="coder_escalation",
            confidence=0.9,
            outcome="advisory",
            reason="ok",
        )

        # 2. consultation.consult() success & denial
        skills_yaml = tmp_path / "skills.yaml"
        skills_yaml.write_text(
            "interaction_skills:\n"
            "  architect_critic:\n"
            "    review_before_commit:\n"
            "      kind: consult\n"
            "      max_output_tokens: 128\n"
            "      output_schema:\n"
            "        type: object\n"
            "        required: [verdict]\n"
            "        properties:\n"
            "          verdict: {type: string}\n",
            encoding="utf-8",
        )
        fake_prim = NS(
            llm_call=MagicMock(return_value='{"verdict": "ok"}'),
            get_last_inference_meta=dict,
        )
        advisory, _stats = consultation.consult(
            consultant_role="architect_critic",
            requester_role="frontdoor",
            skill="review_before_commit",
            context="diff body",
            primitives=fake_prim,
            skills_path=skills_yaml,
            progress_logger=pl,
            task_id="c-2",
        )
        assert advisory["verdict"] == "ok"

        with pytest.raises(consultation.ConsultationDenied):
            consultation.consult(
                consultant_role="architect_critic",
                requester_role="frontdoor",
                skill="missing_skill",
                context="diff body",
                primitives=fake_prim,
                skills_path=skills_yaml,
                progress_logger=pl,
                task_id="c-3",
            )

        # 3. v1_escalation forced consultant
        from src.api.routes import v1_escalation as v1
        from src.trace import approval_live as live

        monkeypatch.setattr(live, "DEFAULT_DB_PATH", tmp_path / "trace.sqlite")
        p_v1 = NS(
            llm_call=MagicMock(return_value="architect answer"),
            registry=None,
            total_calls=0,
            total_tokens_generated=10,
            total_prompt_eval_ms=1.0,
            total_generation_ms=1.0,
            total_http_overhead_ms=0.0,
            get_last_inference_meta=dict,
        )
        plan = v1.plan_v1_escalation(
            flag_on=True,
            requested="force_architect_general",
            role="frontdoor",
            role_override=False,
            image_input=False,
        )
        ans = v1.escalate_answer(
            plan,
            stage="direct",
            answer="initial answer",
            question="q",
            direct_prompt="q",
            primitives=p_v1,
            state=NS(progress_logger=pl),
            chat_id="c-4",
        )
        assert ans == "architect answer"

        rows = _read_jsonl(tmp_path)
        consult_rows = [r for r in rows if r["event_type"] == EventType.CONSULT_EVENT.value]
        assert [(r["task_id"], r["data"]["skill"], r["data"]["outcome"]) for r in consult_rows] == [
            ("c-1", "review_before_commit", "advisory"),
            ("c-2", "review_before_commit", "advisory"),
            ("c-3", "missing_skill", "denied"),
            ("c-4", "v1_forced_consultant", "forced"),
        ]

    def test_llama_server_payload_n_probs_injection_for_non_architect_only(self, monkeypatch):
        _enable_ask_telemetry(True)
        monkeypatch.setenv("ORCHESTRATOR_RTG_ASK_TELEMETRY_N_PROBS", "16")
        backend = LlamaServerBackend()

        frontdoor_cfg = NS(
            name="frontdoor", acceleration=NS(temperature=0.0), generation_defaults=None
        )
        req = InferenceRequest(role="frontdoor", prompt="hi", n_tokens=64)
        payload = backend._build_payload(frontdoor_cfg, req)
        assert payload["n_probs"] == 16

        # Explicit caller n_probs wins
        req_explicit = InferenceRequest(role="frontdoor", prompt="hi", n_tokens=64, n_probs=5)
        assert backend._build_payload(frontdoor_cfg, req_explicit)["n_probs"] == 5

        # Architect roles are not escalation-eligible and do not inject n_probs
        arch_cfg = NS(
            name="architect_general", acceleration=NS(temperature=0.0), generation_defaults=None
        )
        req_arch = InferenceRequest(role="architect_general", prompt="hi", n_tokens=64)
        assert "n_probs" not in backend._build_payload(arch_cfg, req_arch)

    def test_episode_ask_telemetry_scope_binds_ambient_logger(self, tmp_path):
        _enable_ask_telemetry(True)
        pl = _make_logger(tmp_path)
        prim = LLMPrimitives(mock_mode=True)
        mon = GenerationMonitor(mock_mode=True)
        mon.set_mock_scenario("normal")
        with at.episode_ask_telemetry_scope(pl, "ep-scoped"):
            prim.llm_call_monitored("prompt", role="frontdoor", monitor=mon)
        # Outside scope, contextvar is cleanly reset
        assert at.get_episode_ask_telemetry_context() == (None, None)
        rows = _read_jsonl(tmp_path)
        assert len(rows) == 1
        assert rows[0]["event_type"] == EventType.ASK_ENTROPY.value
        assert rows[0]["task_id"] == "ep-scoped"

    def test_repl_turn_logs_ask_entropy_from_turn_call_meta(self, tmp_path, monkeypatch):
        _enable_ask_telemetry(True)
        pl = _make_logger(tmp_path)
        from src.graph import helpers as graph_helpers
        from src.graph.state import TaskDeps, TaskState

        probs = [
            {"top_logprobs": [{"token": "a", "logprob": math.log(0.7)}, {"token": "b", "logprob": math.log(0.3)}]},
            {"top_logprobs": [{"token": "c", "logprob": math.log(0.5)}, {"token": "d", "logprob": math.log(0.5)}]},
        ]

        async def fake_call_llm(fn, primitives, prompt, **kwargs):
            return 'FINAL("42")', {"completion_probabilities": probs}

        monkeypatch.setattr(graph_helpers, "_call_llm_capturing_meta", fake_call_llm)
        repl = REPLEnvironment(context="compute 42", role="frontdoor", progress_logger=pl, task_id="ep-turn")
        state = TaskState(task_id="ep-turn", prompt="compute 42", context="compute 42")
        deps = TaskDeps(primitives=LLMPrimitives(mock_mode=True), repl=repl, progress_logger=pl)
        ctx = NS(state=state, deps=deps)

        out, err, is_final, _arts = asyncio.run(graph_helpers._execute_turn(ctx, "frontdoor"))
        assert is_final is True
        assert out == "42"
        assert err is None
        rows = _read_jsonl(tmp_path)
        ent_rows = [r for r in rows if r["event_type"] == EventType.ASK_ENTROPY.value]
        assert len(ent_rows) == 1
        assert ent_rows[0]["task_id"] == "ep-turn"
        assert ent_rows[0]["data"]["ask_point"] == "repl_turn"
        assert ent_rows[0]["data"]["turn"] == 1
        assert ent_rows[0]["data"]["source"] == "completion_probabilities"
        assert ent_rows[0]["data"]["current_entropy"] == pytest.approx(math.log(2.0), abs=1e-5)

    def test_broken_progress_logger_never_disrupts_serving(self):
        _enable_ask_telemetry(True)

        class _BrokenLogger:
            def log_ask_entropy(self, **kwargs):
                raise RuntimeError("disk full")

            def log_escalate_handoff(self, **kwargs):
                raise RuntimeError("disk full")

            def log_consult_event(self, **kwargs):
                raise RuntimeError("disk full")

        broken = _BrokenLogger()
        mon = GenerationMonitor(mock_mode=True)
        mon.update(1)
        assert at.emit_ask_entropy(progress_logger=broken, task_id="t1", monitor=mon) is False
        assert at.emit_escalate_handoff(progress_logger=broken, task_id="t1") is False
        assert (
            at.emit_consult_event(
                progress_logger=broken,
                task_id="t1",
                skill="s",
                consultant_role="architect_critic",
                requester_role="frontdoor",
            )
            is False
        )
        repl = REPLEnvironment(context="ctx", role="frontdoor", progress_logger=broken, task_id="t1")
        assert "ESCALATION REQUESTED" in repl._escalate("stuck")


# ---------------------------------------------------------------------------
# 5. End-to-end compatibility with scripts/analysis/rtg_ask1_log_replay.py
# ---------------------------------------------------------------------------


def _emit_synthetic_episode_corpus(
    log_dir: Path,
    *,
    n_episodes: int,
    with_telemetry: bool,
    probe_beats_entropy: bool,
) -> dict[str, int]:
    """Emit a deterministic corpus via real ProgressLogger and return ground-truth counts."""
    _enable_ask_telemetry(with_telemetry)
    pl = ProgressLogger(log_dir=log_dir, buffer_size=50)
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    counts = {"handoffs": 0, "consults": 0, "entropy_episodes": 0}

    for i in range(n_episodes):
        tid = f"ep-{i:04d}"
        ts = t0 + timedelta(seconds=i * 10)
        role = ["frontdoor", "coder_escalation", "worker_general"][i % 3]
        failed = (i % 5) == 0  # 20% failure rate across both train and holdout

        if probe_beats_entropy:
            risk = 0.9 if failed else 0.1
            diff = 0.85 if failed else 0.15
            avg_ent = 2.0 + (i % 7) * 0.05  # uninformative entropy
            cur_ent = 2.1 + (i % 5) * 0.05
        else:
            risk = 0.2 + (i % 5) * 0.1  # uninformative prompt features
            diff = 0.3 + (i % 4) * 0.1
            avg_ent = (4.5 if failed else 1.2) + (i % 3) * 0.05  # strongly predictive entropy
            cur_ent = (4.8 if failed else 1.1) + (i % 3) * 0.05

        pl.log(
            ProgressEntry(
                event_type=EventType.TASK_STARTED,
                task_id=tid,
                timestamp=ts,
                data={"objective": "x" * (40 + (i % 20))},
            )
        )
        pl.log(
            ProgressEntry(
                event_type=EventType.ROUTING_DECISION,
                task_id=tid,
                timestamp=ts + timedelta(seconds=1),
                data={
                    "routing": [role],
                    "factual_risk_score": risk,
                    "factual_risk_band": "high" if risk >= 0.5 else "low",
                    "difficulty_score": diff,
                },
            )
        )

        if with_telemetry:
            pl.log_ask_entropy(
                task_id=tid,
                role=role,
                ask_point="quality_check",
                avg_token_entropy=avg_ent,
                current_entropy=cur_ent,
                tokens_generated=64,
                source="generation_monitor",
            )
            counts["entropy_episodes"] += 1

            # 12 episodes with model-initiated escalate() hand-offs (excluded from probe pool)
            if i < 12:
                pl.log_escalate_handoff(
                    task_id=tid,
                    from_role=role,
                    target_role="architect_general",
                    reason="model uncertainty handoff",
                    source="repl_escalate_tool",
                    avg_token_entropy=avg_ent,
                    current_entropy=cur_ent,
                )
                counts["handoffs"] += 1

            # 18 episodes with consult events
            if i % 15 == 0:
                pl.log_consult_event(
                    task_id=tid,
                    skill="review_before_commit",
                    consultant_role="architect_critic",
                    requester_role=role,
                    outcome="advisory",
                    reason="",
                )
                counts["consults"] += 1

        pl.log(
            ProgressEntry(
                event_type=EventType.TASK_FAILED if failed else EventType.TASK_COMPLETED,
                task_id=tid,
                timestamp=ts + timedelta(seconds=5),
                outcome="failure" if failed else "success",
                data={
                    "tokens_generated": 50,
                    "generation_ms": 250.0,
                    "answer_chars": 120,
                    "producer_role": role,
                    "work": {"answer": "ok answer"},
                },
            )
        )

    pl.flush()
    return counts


class TestReplayScriptCompatibility:
    @pytest.mark.skipif(not _REPLAY_SCRIPT.exists(), reason="replay script absent")
    def test_replay_evaluates_entropy_baseline_handoffs_consults_and_m4(self, tmp_path):
        # Case 1: entropy dominates prompt features -> M4 does NOT fire
        dir1 = tmp_path / "logs_entropy_strong"
        out1 = tmp_path / "out1.json"
        c1 = _emit_synthetic_episode_corpus(
            dir1, n_episodes=250, with_telemetry=True, probe_beats_entropy=False
        )
        proc1 = subprocess.run(
            [sys.executable, str(_REPLAY_SCRIPT), str(dir1), str(out1)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc1.returncode == 0
        res1 = json.loads(out1.read_text(encoding="utf-8"))
        assert res1["eligible_episodes"] == 250
        assert res1["a_counts"]["escalate_handoff_events"] == c1["handoffs"]
        assert res1["a_counts"]["model_initiated_escalate_calls"] == c1["handoffs"]
        assert res1["a_counts"]["consult_events_total"] == c1["consults"]
        assert res1["a_counts"]["episodes_with_logged_entropy"] == c1["entropy_episodes"]
        eb1 = res1["entropy_only_baseline"]
        assert eb1["status"] == "EVALUATED"
        assert eb1["n_episodes_with_logged_entropy"] == 250
        assert eb1["holdout_auroc"] > 0.90
        assert eb1["current_entropy_holdout_auroc"] > 0.90
        assert len(eb1["bootstrap95"]) == 2
        assert res1["m4_fired"] is False

        # Case 2: prompt probe beats uninformative entropy by >= 0.05 -> M4 FIRES
        dir2 = tmp_path / "logs_probe_strong"
        out2 = tmp_path / "out2.json"
        _emit_synthetic_episode_corpus(
            dir2, n_episodes=250, with_telemetry=True, probe_beats_entropy=True
        )
        subprocess.run(
            [sys.executable, str(_REPLAY_SCRIPT), str(dir2), str(out2)],
            check=True,
            capture_output=True,
            text=True,
        )
        res2 = json.loads(out2.read_text(encoding="utf-8"))
        eb2 = res2["entropy_only_baseline"]
        assert eb2["status"] == "EVALUATED"
        assert eb2["probe_matched_holdout_auroc"] > 0.90
        assert eb2["probe_minus_entropy_margin"] >= 0.05
        assert res2["m4_fired"] is True

    @pytest.mark.skipif(not _REPLAY_SCRIPT.exists(), reason="replay script absent")
    def test_replay_stays_backwards_compatible_on_legacy_zero_entropy_logs(self, tmp_path):
        dir0 = tmp_path / "logs_legacy"
        out0 = tmp_path / "out0.json"
        _emit_synthetic_episode_corpus(
            dir0, n_episodes=220, with_telemetry=False, probe_beats_entropy=False
        )
        subprocess.run(
            [sys.executable, str(_REPLAY_SCRIPT), str(dir0), str(out0)],
            check=True,
            capture_output=True,
            text=True,
        )
        res0 = json.loads(out0.read_text(encoding="utf-8"))
        assert res0["eligible_episodes"] == 220
        assert res0["a_counts"]["escalate_handoff_events"] == 0
        assert res0["a_counts"]["consult_events_total"] == 0
        assert res0["entropy_only_baseline"]["n_episodes_with_logged_entropy"] == 0
        assert res0["entropy_only_baseline"]["status"].startswith("UNAVAILABLE")
        assert res0["m4_fired"] is False
