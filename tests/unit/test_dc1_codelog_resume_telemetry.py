"""Unit tests for D-c1 code_log persistence transport, paired preamble sizing,
and post-resume re-derivation attribution telemetry.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.repl_executor import _execute_repl
from src.api.routes.chat_utils import RoutingResult
from src.features import Features, get_features, reset_features, set_features
from src.graph.state import TaskResult
from src.llm_primitives import LLMPrimitives
from src.repl_environment import REPLEnvironment
from src.repl_environment.types import ExplorationEvent, REPLConfig
from src.roles import Role
from src.session import (
    DC1_TELEMETRY_SCHEMA,
    DECISION_CLOSE_NEGLIGIBLE,
    DECISION_DESIGN_CODE_LOG,
    Checkpoint,
    ResumeContext,
    Session,
    SessionDocument,
    SessionPersister,
    SQLiteSessionStore,
    attribute_post_resume_rederivation,
    compute_paired_preamble_sizing,
    emit_dc1_telemetry_record,
    record_post_resume_attribution,
    record_resume_preamble_event,
    render_code_log_preamble,
    summarize_dc1_telemetry,
)
from src.session.dc1_resume_telemetry import (
    DC1_TELEMETRY_PATH_ENV,
    split_post_resume_code_log,
)
from src.session.protocol import normalize_checkpoint_for_repl_restore


@pytest.fixture(autouse=True)
def _reset_flag_singleton():
    reset_features()
    yield
    reset_features()


def _make_repl(context: str = "alpha beta gamma") -> REPLEnvironment:
    return REPLEnvironment(context, config=REPLConfig(), task_id="dc1-test-task")


def _make_store(tmp_path) -> SQLiteSessionStore:
    return SQLiteSessionStore(
        db_path=tmp_path / "sessions.db",
        embeddings_path=tmp_path / "embeddings.npy",
    )


class TestCheckpointCodeLogTransport:
    """Verify Checkpoint, SQLiteSessionStore, protocol normalization, and both constructors."""

    def test_checkpoint_model_roundtrip_and_legacy_compat(self):
        sample_log = [
            {"step": 1, "ok": True, "code": "x = read_file('src/a.py')", "chars": 26},
            {"step": 2, "ok": False, "code": "bad syntax", "chars": 18},
        ]
        sample_metrics = {
            "steps": 2,
            "steps_ok": 1,
            "steps_failed": 1,
            "steps_elided": 3,
            "raw_chars": 44,
            "rendered_chars": 60,
            "rendered_tokens_est": 15,
        }
        cp = Checkpoint(
            id="cp-1",
            session_id="sess-1",
            created_at=datetime.now(timezone.utc),
            context_hash="sha256:abc",
            artifacts={"a": 1},
            execution_count=2,
            exploration_calls=1,
            message_count=2,
            trigger="explicit",
            code_log=sample_log,
            code_log_metrics=sample_metrics,
        )
        restored = Checkpoint.from_dict(cp.to_dict())
        assert restored.code_log == sample_log
        assert restored.code_log_metrics == sample_metrics

        legacy_dict = {
            "id": "cp-legacy",
            "session_id": "sess-1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "context_hash": "sha256:legacy",
            "artifacts": {},
            "execution_count": 1,
            "exploration_calls": 0,
            "message_count": 1,
            "trigger": "turns",
        }
        legacy_cp = Checkpoint.from_dict(legacy_dict)
        assert legacy_cp.code_log == []
        assert legacy_cp.code_log_metrics == {}

        normalized_legacy, _ = normalize_checkpoint_for_repl_restore(legacy_dict)
        assert normalized_legacy["code_log"] == []
        assert normalized_legacy["code_log_metrics"] == {}

        forward_payload = {
            **cp.to_dict(),
            "protocol_version": 99,
            "unknown_future_field": "drop_me",
        }
        normalized_fwd, diag = normalize_checkpoint_for_repl_restore(forward_payload)
        assert normalized_fwd["code_log"] == sample_log
        assert normalized_fwd["code_log_metrics"] == sample_metrics
        assert "unknown_future_field" in diag["dropped_fields"]

    def test_sqlite_legacy_schema_migrates_and_reads_empty_defaults(self, tmp_path):
        db_path = tmp_path / "legacy.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                name TEXT,
                project TEXT,
                status TEXT DEFAULT 'active',
                created_at TEXT NOT NULL,
                last_active TEXT NOT NULL,
                last_checkpoint_at TEXT,
                message_count INTEGER DEFAULT 0,
                working_directory TEXT,
                task_id TEXT,
                resume_count INTEGER DEFAULT 0,
                lineage TEXT,
                embedding_id INTEGER,
                summary TEXT,
                last_topic TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE checkpoints (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                context_hash TEXT NOT NULL,
                artifacts TEXT NOT NULL,
                execution_count INTEGER DEFAULT 0,
                exploration_calls INTEGER DEFAULT 0,
                message_count INTEGER DEFAULT 0,
                trigger TEXT NOT NULL
            )
            """
        )
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO sessions (id, created_at, last_active) VALUES (?, ?, ?)",
            ("s-leg", now, now),
        )
        conn.execute(
            "INSERT INTO checkpoints (id, session_id, created_at, context_hash, artifacts, trigger) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("cp-leg", "s-leg", now, "h", "{}", "turns"),
        )
        conn.commit()
        conn.close()

        store = SQLiteSessionStore(db_path=db_path, embeddings_path=tmp_path / "emb.npy")
        cp = store.get_latest_checkpoint("s-leg")
        assert cp is not None
        assert cp.code_log == []
        assert cp.code_log_metrics == {}

    def test_persister_constructor_full_save_load_restore_roundtrip(self, tmp_path):
        store = _make_store(tmp_path)
        session = Session.create(name="persister-roundtrip")
        store.create_session(session)

        repl = _make_repl()
        repl.execute("alpha = 42")
        repl._record_code_log("bad_call(", ok=False)
        repl._code_log_elided = 4  # verify elided counter survives roundtrip too

        persister = SessionPersister(store, session.id)
        saved = persister.save_checkpoint(repl, trigger="explicit")
        assert len(saved.code_log) == 2
        assert saved.code_log_metrics["steps"] == 2
        assert saved.code_log_metrics["steps_elided"] == 4

        loaded = store.get_latest_checkpoint(session.id)
        assert loaded is not None
        assert loaded.code_log == saved.code_log
        assert loaded.code_log_metrics == saved.code_log_metrics

        all_cps = store.get_checkpoints(session.id)
        assert len(all_cps) == 1
        assert all_cps[0].code_log == saved.code_log

        normalized, _ = normalize_checkpoint_for_repl_restore(loaded.to_dict())
        fresh = _make_repl()
        fresh.restore(normalized)
        assert fresh.get_code_log() == saved.code_log
        assert fresh.code_log_metrics()["steps_elided"] == 4
        assert fresh.code_log_metrics()["steps"] == 2

    def test_repl_executor_constructor_full_save_load_restore_roundtrip(self, tmp_path):
        store = _make_store(tmp_path)
        session = Session.create(name="executor-roundtrip")
        store.create_session(session)

        primitives = MagicMock(spec=LLMPrimitives)
        primitives.mock_mode = False
        primitives.total_tokens_generated = 10
        primitives.total_prompt_eval_ms = 5.0
        primitives.total_generation_ms = 20.0
        primitives.total_http_overhead_ms = 1.0
        primitives._last_predicted_tps = 20.0
        primitives._backends = {}

        state = MagicMock()
        state.session_store = store
        state.tool_registry = None
        state.script_registry = None
        state.progress_logger = None
        state.failure_graph = None
        state.hypothesis_graph = None
        state.increment_request = MagicMock()

        request = ChatRequest(
            prompt="Inspect module",
            context="ctx",
            real_mode=True,
            mock_mode=False,
            max_turns=3,
            session_id=session.id,
        )
        routing = RoutingResult(
            task_id="dc1-exec-1",
            task_ir={},
            use_mock=False,
            routing_strategy="direct",
            formalization_applied=False,
            document_result=None,
        )

        async def fake_run(task_state, task_deps, start_role=None):
            task_deps.repl.execute("res_val = 99")
            task_deps.repl._record_code_log("grep('Checkpoint', file_path='src/session/models.py')", ok=True)
            return TaskResult(answer="done", success=True, turns=1, role_history=["frontdoor"])

        with (
            patch("src.api.routes.chat_pipeline.repl_executor.run_task", side_effect=fake_run),
            patch(
                "src.api.routes.chat_pipeline.repl_executor._should_use_two_stage",
                return_value=False,
            ),
        ):
            resp = asyncio.run(
                _execute_repl(
                    request, routing, primitives, state, time.perf_counter(), Role.FRONTDOOR
                )
            )

        assert resp.session_persistence["checkpoint_saved"] is True
        loaded = store.get_latest_checkpoint(session.id)
        assert loaded is not None
        assert len(loaded.code_log) == 2
        assert loaded.code_log[0]["code"] == "res_val = 99"
        assert loaded.code_log[1]["code"] == "grep('Checkpoint', file_path='src/session/models.py')"
        assert loaded.code_log_metrics["steps"] == 2
        assert loaded.code_log_metrics["steps_ok"] == 2

        normalized, _ = normalize_checkpoint_for_repl_restore(loaded.to_dict())
        fresh = _make_repl()
        fresh.restore(normalized)
        assert fresh.get_code_log() == loaded.code_log
        assert fresh.code_log_metrics() == loaded.code_log_metrics


class TestPairedPreambleSizing:
    """Verify paired prose vs code_log rendered preamble sizing."""

    def test_paired_sizing_computes_chars_tokens_delta_and_ratio(self):
        prose = "# Session Resumed: demo\nLast active: 2026-12-01 12:00 (4 messages)\n"
        code_log = [
            {"step": 1, "ok": True, "code": "x = read_file('src/session/models.py')\nprint(len(x))", "chars": 52},
            {"step": 2, "ok": False, "code": "invalid_func()", "chars": 24},
        ]
        metrics = {
            "steps": 2,
            "steps_ok": 1,
            "steps_failed": 1,
            "steps_elided": 2,
            "raw_chars": 76,
            "rendered_chars": 90,
            "rendered_tokens_est": 22,
        }
        rendered = render_code_log_preamble(code_log, code_log_metrics=metrics)
        assert "2 earlier steps elided" in rendered
        assert "x = read_file('src/session/models.py')" in rendered
        assert "# [failed step 2] invalid_func()" in rendered

        sizing = compute_paired_preamble_sizing(prose, code_log, code_log_metrics=metrics)
        assert sizing.prose_chars == len(prose)
        assert sizing.prose_tokens_est == len(prose) // 4
        assert sizing.code_log_chars == len(rendered)
        assert sizing.code_log_tokens_est == len(rendered) // 4
        assert sizing.delta_chars == sizing.code_log_chars - sizing.prose_chars
        assert sizing.delta_tokens == sizing.code_log_tokens_est - sizing.prose_tokens_est
        assert sizing.ratio == round(sizing.code_log_tokens_est / sizing.prose_tokens_est, 4)
        assert sizing.code_log_steps_elided == 2

    def test_paired_sizing_handles_empty_inputs(self):
        sizing_both_empty = compute_paired_preamble_sizing("", [])
        assert sizing_both_empty.prose_chars == 0
        assert sizing_both_empty.code_log_chars == 0
        assert sizing_both_empty.delta_tokens == 0
        assert sizing_both_empty.ratio == 1.0

        sizing_prose_empty = compute_paired_preamble_sizing(
            "", [{"step": 1, "ok": True, "code": "a = '12345678'", "chars": 14}]
        )
        assert sizing_prose_empty.prose_tokens_est == 0
        assert sizing_prose_empty.code_log_tokens_est > 0
        assert sizing_prose_empty.ratio is None


class TestReDerivationAttribution:
    """Verify post-resume re-derivation detection and non-misattribution."""

    def test_dropped_state_re_read_caught_and_new_reads_not_misattributed(self):
        session = Session.create(name="rederiv")
        # 14 user globals -> first 12 shown in prose, v12/v13 dropped by MAX_RESUME_VARIABLES=12
        user_globals = {f"v{i:02d}": i for i in range(14)}
        cp = Checkpoint(
            id="cp-r",
            session_id=session.id,
            created_at=datetime.now(timezone.utc),
            context_hash="sha256:r",
            artifacts={},
            execution_count=4,
            exploration_calls=2,
            message_count=4,
            trigger="explicit",
            user_globals=user_globals,
        )
        # Document visible in prose
        visible_doc = SessionDocument(
            id="d1",
            session_id=session.id,
            file_path="src/visible_doc.py",
            file_hash="sha256:vis",
            processed_at=datetime.now(timezone.utc),
        )
        prose = ResumeContext(
            session=session,
            documents=[visible_doc],
            findings=[],
            document_changes=[],
            warnings=[],
            context_summary="",
            checkpoint=cp,
        ).format_for_injection()
        assert "src/visible_doc.py" in prose
        assert "`v13`" not in prose

        pre_code_log = [
            {"step": 1, "ok": True, "code": "data = read_file('src/dropped_file.py')", "chars": 39},
            {"step": 2, "ok": True, "code": "hits = grep('Checkpoint', file_path='src/dropped_file.py')", "chars": 57},
            {"step": 3, "ok": True, "code": "v13 = 13", "chars": 8},
            {"step": 4, "ok": True, "code": "vis = read_file('src/visible_doc.py')", "chars": 37},
        ]
        post_code_log = [
            # Dropped file re-read -> MUST be attributed to dropped_by_prose
            {"step": 5, "ok": True, "code": "read_file('src/dropped_file.py')", "chars": 32},
            # Dropped grep pattern/symbol -> MUST be attributed to dropped_by_prose
            {"step": 6, "ok": True, "code": "grep('Checkpoint', file_path='src/dropped_file.py')", "chars": 50},
            # Elided symbol inspection -> MUST be attributed to dropped_by_prose
            {"step": 7, "ok": True, "code": "dir(v13)", "chars": 8},
            # Genuinely new file read -> MUST NOT be misattributed
            {"step": 8, "ok": True, "code": "read_file('src/brand_new_module.py')", "chars": 36},
            # Genuinely new grep -> MUST NOT be misattributed
            {"step": 9, "ok": True, "code": "code_search('BrandNewHelper')", "chars": 29},
            # Repeat read of file still visible in prose -> present_in_prose_still_rechecked
            {"step": 10, "ok": True, "code": "peek(200, file_path='src/visible_doc.py')", "chars": 40},
        ]
        post_events = [
            ExplorationEvent(
                function="read_file",
                args={"file_path": "src/dropped_file.py"},
                result_size=800,
                timestamp=1.0,
                token_estimate=200,
            ),
        ]

        attr = attribute_post_resume_rederivation(
            prose, pre_code_log, post_code_log, post_exploration_events=post_events
        )
        assert attr.post_steps_count == 6
        assert attr.post_inspection_actions_count == 6
        assert attr.re_derivation_actions_count == 3
        assert attr.re_derivation_visible_repeat_count == 1
        assert attr.re_derivation_new_actions_count == 2
        assert attr.re_derivation_result_tokens_est == 200
        assert attr.re_derivation_tokens_est == attr.re_derivation_code_tokens_est + 200

        by_step = {item["step"]: item for item in attr.attributions}
        assert by_step[5]["attribution"] == "dropped_by_prose"
        assert by_step[5]["is_rederivation"] is True
        assert by_step[6]["attribution"] == "dropped_by_prose"
        assert by_step[7]["attribution"] == "dropped_by_prose"
        assert by_step[8]["attribution"] == "new_work"
        assert by_step[8]["is_rederivation"] is False
        assert by_step[9]["attribution"] == "new_work"
        assert by_step[9]["is_rederivation"] is False
        assert by_step[10]["attribution"] == "present_in_prose_still_rechecked"

    def test_split_post_resume_handles_elision_and_regex_fallback(self):
        pre = [{"step": i, "ok": True, "code": f"x{i} = {i}"} for i in range(1, 11)]
        # Simulate FIFO elision: steps 1..2 evicted, 11..12 appended
        cur = [{"step": i, "ok": True, "code": f"x{i} = {i}"} for i in range(3, 13)]
        post = split_post_resume_code_log(pre, cur)
        assert [e["step"] for e in post] == [11, 12]

        # SyntaxError snippet still caught via regex fallback
        attr = attribute_post_resume_rederivation(
            "",
            [{"step": 1, "ok": True, "code": "read_file('src/x.py')"}],
            [{"step": 2, "ok": False, "code": "read_file('src/x.py'"}],
        )
        assert attr.re_derivation_actions_count == 1


class TestFlagGateAndEvaluator:
    """Verify default-False flag invariance, live telemetry emission, and D-c1 evaluator."""

    def test_feature_flag_defaults_false_and_env_toggles(self, monkeypatch):
        assert get_features(production=False).dc1_resume_preamble_telemetry is False
        assert get_features(production=True).dc1_resume_preamble_telemetry is False
        monkeypatch.setenv("ORCHESTRATOR_DC1_RESUME_PREAMBLE_TELEMETRY", "1")
        assert get_features(production=False).dc1_resume_preamble_telemetry is True
        assert get_features(production=True).dc1_resume_preamble_telemetry is True

    def test_flag_off_zero_write_invariance(self, tmp_path, monkeypatch):
        telemetry_path = tmp_path / "dc1_telemetry.jsonl"
        monkeypatch.setenv(DC1_TELEMETRY_PATH_ENV, str(telemetry_path))
        set_features(Features(dc1_resume_preamble_telemetry=False))

        store = _make_store(tmp_path)
        session = Session.create(name="flag-off-invariance")
        store.create_session(session)
        repl = _make_repl()
        repl.execute("a = 1")
        persister = SessionPersister(store, session.id)
        persister.save_checkpoint(repl, trigger="explicit")

        ctx = store.build_resume_context(session.id)
        assert ctx is not None
        expected_summary = ctx.format_for_injection()
        assert ctx.context_summary == expected_summary

        assert emit_dc1_telemetry_record({"event_type": "test"}, jsonl_path=telemetry_path) is False
        assert record_resume_preamble_event(ctx, jsonl_path=telemetry_path) is None
        assert (
            record_post_resume_attribution(
                session_id=session.id,
                prose_preamble=ctx.context_summary,
                pre_code_log=[],
                post_code_log=[],
                jsonl_path=telemetry_path,
            )
            is None
        )
        assert not telemetry_path.exists()

    def test_flag_on_emits_durable_jsonl_across_resume_and_executor(self, tmp_path, monkeypatch):
        telemetry_path = tmp_path / "dc1_telemetry.jsonl"
        monkeypatch.setenv(DC1_TELEMETRY_PATH_ENV, str(telemetry_path))
        set_features(Features(dc1_resume_preamble_telemetry=True))

        store = _make_store(tmp_path)
        session = Session.create(name="flag-on-e2e")
        store.create_session(session)

        # Turn 1: create pre-resume checkpoint via SessionPersister
        repl1 = _make_repl()
        repl1._record_code_log("read_file('src/session/persister.py')", ok=True)
        repl1._record_code_log("grep('save_checkpoint', file_path='src/session/persister.py')", ok=True)
        SessionPersister(store, session.id).save_checkpoint(repl1, trigger="explicit")

        # Resume endpoint path: build_resume_context emits resume_preamble without mutating summary
        ctx = store.build_resume_context(session.id)
        assert ctx is not None
        assert ctx.context_summary == ctx.format_for_injection()

        # Turn 2: _execute_repl resumes from checkpoint and re-reads dropped state
        primitives = MagicMock(spec=LLMPrimitives)
        primitives.mock_mode = False
        primitives.total_tokens_generated = 20
        primitives.total_prompt_eval_ms = 5.0
        primitives.total_generation_ms = 10.0
        primitives.total_http_overhead_ms = 1.0
        primitives._last_predicted_tps = 20.0
        primitives._backends = {}

        state = MagicMock()
        state.session_store = store
        state.tool_registry = None
        state.script_registry = None
        state.progress_logger = None
        state.failure_graph = None
        state.hypothesis_graph = None
        state.increment_request = MagicMock()

        request = ChatRequest(
            prompt="Continue",
            context="ctx",
            real_mode=True,
            mock_mode=False,
            max_turns=3,
            session_id=session.id,
        )
        routing = RoutingResult(
            task_id="dc1-exec-2",
            task_ir={},
            use_mock=False,
            routing_strategy="direct",
            formalization_applied=False,
            document_result=None,
        )

        async def fake_run(task_state, task_deps, start_role=None):
            task_deps.repl._record_code_log("read_file('src/session/persister.py')", ok=True)
            task_deps.repl._record_code_log("read_file('src/brand_new.py')", ok=True)
            return TaskResult(answer="resumed", success=True, turns=1, role_history=["frontdoor"])

        with (
            patch("src.api.routes.chat_pipeline.repl_executor.run_task", side_effect=fake_run),
            patch(
                "src.api.routes.chat_pipeline.repl_executor._should_use_two_stage",
                return_value=False,
            ),
        ):
            asyncio.run(
                _execute_repl(
                    request, routing, primitives, state, time.perf_counter(), Role.FRONTDOOR
                )
            )

        assert telemetry_path.exists()
        lines = [json.loads(line) for line in telemetry_path.read_text().splitlines() if line.strip()]
        assert len(lines) == 2
        assert all(row["schema"] == DC1_TELEMETRY_SCHEMA for row in lines)
        assert lines[0]["event_type"] == "resume_preamble"
        assert lines[1]["event_type"] == "post_resume_attribution"
        assert lines[1]["re_derivation_actions_count"] == 1
        assert lines[1]["re_derivation_new_actions_count"] == 1

    def test_summarize_dc1_telemetry_decision_rule(self, tmp_path):
        # Empty log -> CLOSE_DC_NEGLIGIBLE
        empty_summary = summarize_dc1_telemetry(tmp_path / "missing.jsonl")
        assert empty_summary["decision"] == DECISION_CLOSE_NEGLIGIBLE
        assert empty_summary["has_attribution_samples"] is False

        # Re-derivation cost > code_log preamble cost -> DESIGN_DC_CODE_LOG_RESUME
        design_path = tmp_path / "design.jsonl"
        design_path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "schema": DC1_TELEMETRY_SCHEMA,
                            "event_type": "post_resume_attribution",
                            "prose_tokens_est": 40,
                            "code_log_tokens_est": 120,
                            "delta_tokens": 80,
                            "ratio": 3.0,
                            "re_derivation_tokens_est": 250,
                            "re_derivation_actions_count": 2,
                            "re_derivation_new_actions_count": 1,
                        }
                    ),
                ]
            )
            + "\n"
        )
        design_summary = summarize_dc1_telemetry(design_path)
        assert design_summary["decision"] == DECISION_DESIGN_CODE_LOG
        assert design_summary["re_derivation_cost"] == 250
        assert design_summary["code_log_preamble_cost"] == 120
        assert design_summary["net_savings_if_code_log_tokens"] == 130

        # Re-derivation cost <= code_log preamble cost -> CLOSE_DC_NEGLIGIBLE
        close_path = tmp_path / "close.jsonl"
        close_path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "schema": DC1_TELEMETRY_SCHEMA,
                            "event_type": "post_resume_attribution",
                            "prose_tokens_est": 40,
                            "code_log_tokens_est": 200,
                            "delta_tokens": 160,
                            "ratio": 5.0,
                            "re_derivation_tokens_est": 50,
                            "re_derivation_actions_count": 1,
                            "re_derivation_new_actions_count": 3,
                        }
                    ),
                ]
            )
            + "\n"
        )
        close_summary = summarize_dc1_telemetry(close_path)
        assert close_summary["decision"] == DECISION_CLOSE_NEGLIGIBLE
        assert close_summary["re_derivation_cost"] == 50
        assert close_summary["code_log_preamble_cost"] == 200
