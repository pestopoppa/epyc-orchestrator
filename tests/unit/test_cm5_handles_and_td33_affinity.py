"""Unit tests for CM-5 SQLite branch-checkpoint handle persistence & TD-33 cache affinity."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from orchestration.repl_memory.episodic_store import MemoryEntry
from orchestration.repl_memory.hybrid_router import HybridRouter
from orchestration.repl_memory.retrieval_config import RetrievalConfig
from orchestration.repl_memory.retriever import (
    GraphEnhancedRetriever,
    RuleBasedRouter,
    TwoPhaseRetriever,
)
from scripts.benchmark.codemode_ab.eval_cm5_handles import (
    evaluate_handle_vs_peek_savings,
    run_cm5_offline_eval,
)
from src.api.models.responses import ChatResponse
from src.config import get_config, reset_config
from src.features import Features, features, reset_features
from src.graph.state import TaskState
from src.repl_environment.codemode_tools import (
    ENV_HANDLES,
    MAX_TOTAL_BYTES,
    MAX_VALUE_BYTES,
    HandleStore,
)
from src.repl_environment.environment import REPLEnvironment
from src.routing.cache_affinity import (
    PrefixSlotRegistry,
    ServerSlotKey,
    SessionStickinessState,
    evaluate_session_stickiness,
    load_kv_slot_retention_policy,
    resolve_server_slot,
    score_server_slot_affinity,
)
from src.session.models import Checkpoint, Session
from src.session.persister import SessionPersister
from src.session.protocol import normalize_checkpoint_for_repl_restore
from src.session.sqlite_store import SQLiteSessionStore


@pytest.fixture(autouse=True)
def _reset_env(monkeypatch):
    reset_features()
    reset_config()
    monkeypatch.delenv(ENV_HANDLES, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_REPLAY_RECORDING", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_CACHE_AFFINITY_SESSION_STICKINESS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_CACHE_AFFINITY_SESSION_STICKINESS", raising=False)
    yield
    reset_features()
    reset_config()


# =============================================================================
# CM-5: Handle Store SQLite Branch-Checkpoint Persistence & Handle-vs-Peek Eval
# =============================================================================


class TestCM5HandlePersistenceAndEval:
    def test_checkpoint_model_and_protocol_handle_store_roundtrip(self):
        now = datetime.now(timezone.utc)
        plain = Checkpoint(
            id="cp_plain",
            session_id="sess1",
            created_at=now,
            context_hash="sha256:0",
            artifacts={},
            execution_count=1,
            exploration_calls=0,
            message_count=1,
            trigger="explicit",
        )
        plain_dict = plain.to_dict()
        assert "handle_store" not in plain_dict
        norm_plain, _ = normalize_checkpoint_for_repl_restore(plain_dict)
        assert "handle_store" not in norm_plain
        assert Checkpoint.from_dict(plain_dict).handle_store is None

        # Explicit None in raw payload is stripped during normalization (zero overhead).
        norm_none, _ = normalize_checkpoint_for_repl_restore({**plain_dict, "handle_store": None})
        assert "handle_store" not in norm_none

        # Populated handle store round-trips cleanly.
        with_hs = Checkpoint(
            id="cp_hs",
            session_id="sess1",
            created_at=now,
            context_hash="sha256:1",
            artifacts={},
            execution_count=2,
            exploration_calls=1,
            message_count=2,
            trigger="explicit",
            handle_store={"chunk": json.dumps({"n": 7})},
        )
        d = with_hs.to_dict()
        assert d["handle_store"] == {"chunk": '{"n": 7}'}
        assert Checkpoint.from_dict(d).handle_store == {"chunk": '{"n": 7}'}
        norm_hs, _ = normalize_checkpoint_for_repl_restore(d)
        assert norm_hs["handle_store"] == {"chunk": '{"n": 7}'}

    def test_sqlite_schema_migration_tolerates_legacy_db_without_handle_store(self, tmp_path):
        db_path = tmp_path / "legacy.db"
        emb_path = tmp_path / "legacy_emb.npy"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY, name TEXT, project TEXT, status TEXT DEFAULT 'active',
                    created_at TEXT NOT NULL, last_active TEXT NOT NULL,
                    last_checkpoint_at TEXT, message_count INTEGER DEFAULT 0,
                    working_directory TEXT, task_id TEXT, resume_count INTEGER DEFAULT 0,
                    lineage TEXT, embedding_id INTEGER, summary TEXT, last_topic TEXT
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
            conn.execute(
                "INSERT INTO sessions (id, created_at, last_active) VALUES (?, ?, ?)",
                ("legacy_s", datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("legacy_cp", "legacy_s", datetime.now(timezone.utc).isoformat(), "h", "{}", 1, 0, 1, "turns"),
            )
            conn.commit()

        store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
        cp = store.get_latest_checkpoint("legacy_s")
        assert cp is not None
        assert cp.handle_store is None
        store.close()

    def test_sqlite_branch_checkpoint_roundtrip_caps_and_zero_overhead_when_off(self, tmp_path, monkeypatch):
        db_path = tmp_path / "sessions.db"
        emb_path = tmp_path / "session_embeddings.npy"

        # 1) Handles OFF: zero overhead, handle_store stays None in SQLite and REPL.
        store_off = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
        sess_off = Session.create(name="off-session")
        store_off.create_session(sess_off)
        persister_off = SessionPersister(store_off, sess_off.id)
        repl_off = REPLEnvironment(context="plain context")
        repl_off.execute("x = 123")
        cp_off = persister_off.save_checkpoint(repl_off, trigger="explicit")
        assert cp_off.handle_store is None
        reloaded_off = store_off.get_latest_checkpoint(sess_off.id)
        assert reloaded_off is not None and reloaded_off.handle_store is None
        norm_off, _ = normalize_checkpoint_for_repl_restore(reloaded_off.to_dict())
        repl_off_restored = REPLEnvironment(context="plain context")
        repl_off_restored.restore(norm_off)
        assert getattr(repl_off_restored, "_handle_store", None) is None
        store_off.close()

        # 2) Handles ON: real SQLite round-trip + branch fork + failed-cell rollback + caps.
        monkeypatch.setenv(ENV_HANDLES, "1")
        monkeypatch.setenv("ORCHESTRATOR_REPLAY_RECORDING", "0")
        reset_features()

        store1 = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
        sess = Session.create(name="handles-session")
        store1.create_session(sess)
        persister = SessionPersister(store1, sess.id)

        repl = REPLEnvironment(context="handles context")
        ok = repl.execute("h = store('alpha', {'items': [1, 2, 3]})\nstore('beta', 'ok')")
        assert not ok.error
        # Failed cell must not mutate persisted handle store.
        bad = repl.execute("store('corrupt', {'bad': True})\nraise ValueError('fail cell')")
        assert bad.error is not None
        assert "corrupt" not in repl._handle_store.handles()

        # Value cap (256 KiB) and total cap (1 MiB) enforcement on store() and restore().
        hs_cap = HandleStore()
        assert hs_cap.max_value == 256 * 1024
        assert hs_cap.max_total == 1024 * 1024
        with pytest.raises(ValueError, match="per-value cap"):
            hs_cap.store("too_big", "a" * MAX_VALUE_BYTES)
        hs_cap.begin_cell()
        for i in range(4):
            hs_cap.store(f"chunk_{i}", "b" * (240 * 1024))
        with pytest.raises(ValueError, match="total cap"):
            hs_cap.store("overflow", "c" * (128 * 1024))
        hs_cap.rollback()

        with pytest.raises(ValueError, match="per-value cap"):
            hs_cap.restore({"oversized": json.dumps("z" * MAX_VALUE_BYTES)})
        with pytest.raises(ValueError, match="total cap"):
            hs_cap.restore(
                {
                    f"p_{i}": json.dumps("x" * (240 * 1024))
                    for i in range(5)
                }
            )

        cp = persister.save_checkpoint(repl, trigger="explicit")
        assert cp.handle_store is not None
        assert set(cp.handle_store) == {"alpha", "beta"}
        store1.close()

        # Re-open fresh SQLiteSessionStore and restore onto two forked branches.
        store2 = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
        resume = store2.build_resume_context(sess.id)
        assert resume is not None and resume.checkpoint is not None
        fork_id = resume.session.fork_task_id()
        store2.update_session(resume.session)
        payload, _ = normalize_checkpoint_for_repl_restore(resume.checkpoint.to_dict())

        branch1 = REPLEnvironment(context="handles context", task_id=fork_id)
        branch1.restore(payload)
        branch2 = REPLEnvironment(context="handles context", task_id=f"{sess.id}__b2")
        branch2.restore(payload)

        assert branch1.execute("print(load('handle:alpha')['items'])").output.strip() == "[1, 2, 3]"
        branch1.execute("store('beta', 'branch1_only')")
        assert branch2._handle_store.load("beta") == "ok"
        assert json.loads(store2.get_latest_checkpoint(sess.id).handle_store["beta"]) == "ok"

        # Restoring a handle-less checkpoint onto a handles-enabled branch clears its store.
        branch1.restore(norm_off)
        assert branch1._handle_store.handles() == {}
        store2.close()

    def test_cm5_offline_eval_handle_vs_peek_savings(self):
        report = run_cm5_offline_eval()
        assert report["roundtrip"]["sqlite_roundtrip_ok"] is True
        assert report["roundtrip"]["branch_fork_isolation_ok"] is True
        assert report["roundtrip"]["failed_cell_rollback_ok"] is True

        hvp = report["handle_vs_peek"]
        assert hvp["max_value_bytes"] == MAX_VALUE_BYTES == 256 * 1024
        assert hvp["max_total_bytes"] == MAX_TOTAL_BYTES == 1024 * 1024
        assert hvp["scenario_count"] == 5
        assert hvp["total_handle_chars"] < hvp["total_peek_chars"]
        assert hvp["total_handle_est_tokens"] < hvp["total_peek_est_tokens"]
        assert hvp["token_savings_pct"] > 95.0

        # Deterministic check on repeated invocation.
        assert evaluate_handle_vs_peek_savings() == hvp


# =============================================================================
# TD-33: Server/Slot Cache-Affinity Bonus & Session-Stickiness Hysteresis
# =============================================================================


def _make_mock_store_and_embedder(entries: list[MemoryEntry]):
    store = MagicMock()
    store.retrieve_by_similarity.return_value = entries
    embedder = MagicMock()
    embedder.embed_task_ir.return_value = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return store, embedder


def _make_entry(eid: str, role: str, q_value: float, sim: float = 0.9, context: dict | None = None) -> MemoryEntry:
    ctx = {"role": role, "elapsed_seconds": 2.0}
    if context:
        ctx.update(context)
    return MemoryEntry(
        id=eid,
        action=f"{role}:repl",
        action_type="routing",
        context=ctx,
        outcome="success",
        q_value=q_value,
        embedding=np.array([sim, (1.0 - sim**2) ** 0.5, 0.0, 0.0], dtype=np.float32),
        update_count=5,
        similarity_score=sim,
    )


class TestTD33CacheAffinityAndStickiness:
    def test_flag_and_weights_default_to_off_and_zero(self):
        f = Features()
        assert f.cache_affinity_session_stickiness is False
        assert features().cache_affinity_session_stickiness is False

        cfg = RetrievalConfig()
        assert cfg.cache_affinity_weight == 0.0
        assert cfg.cold_reprefill_penalty_weight == 0.0
        assert cfg.stickiness_escalation_threshold == 0.15

        app_cfg = get_config().memrl_retrieval
        assert app_cfg.cache_affinity_weight == 0.0
        assert app_cfg.cold_reprefill_penalty_weight == 0.0

        assert TaskState().cache_affinity_bonus == 0.0
        assert (
            ChatResponse(
                answer="ok", turns=1, elapsed_seconds=0.1, mock_mode=True
            ).cache_affinity_bonus
            == 0.0
        )

    def test_kv_slot_retention_policy_loads_cleanly(self):
        policy = load_kv_slot_retention_policy()
        assert policy["version"] == 1
        assert policy["unlink_on_terminal"] is True

    def test_flag_off_and_weight_zero_invariance(self, monkeypatch):
        entries = [
            _make_entry("e1", "frontdoor", q_value=0.82, context={"prompt_tokens": 4096}),
            _make_entry("e2", "coder_escalation", q_value=0.80, context={"prompt_tokens": 4096}),
        ]
        store, embedder = _make_mock_store_and_embedder(entries)

        # Baseline: flag OFF.
        retr_off = TwoPhaseRetriever(store, embedder, RetrievalConfig(cache_affinity_weight=0.15))
        retr_off._server_urls = {
            "frontdoor": "http://localhost:8080",
            "coder_escalation": "http://localhost:8083",
        }
        retr_off.update_last_role("frontdoor")
        res_off = retr_off.retrieve_for_routing({"objective": "write python"})
        assert all(r.cache_affinity == 0.0 for r in res_off)
        assert all(r.cold_reprefill_tokens == 0 for r in res_off)

        # Stickiness helper is a pure pass-through when flag is OFF.
        st_off = SessionStickinessState(session_id="s1", current_role="frontdoor", server_url="http://localhost:8080")
        dec_off = evaluate_session_stickiness(
            st_off,
            "coder_escalation",
            quality_gap=0.01,
            prompt_tokens=4096,
            server_urls=retr_off._server_urls,
            cache_affinity_weight=0.15,
            cold_reprefill_penalty_weight=0.10,
        )
        assert dec_off.selected_role == "coder_escalation"
        assert dec_off.cache_affinity_bonus == 0.0
        assert dec_off.cold_reprefill_penalty == 0.0
        assert dec_off.reason == "flag_off"

        # Flag ON, but weights == 0.0 (instrument_eras.yaml invariance): selection_score unchanged!
        monkeypatch.setenv("ORCHESTRATOR_CACHE_AFFINITY_SESSION_STICKINESS", "1")
        reset_features()
        retr_w0 = TwoPhaseRetriever(
            store,
            embedder,
            RetrievalConfig(cache_affinity_weight=0.0, cold_reprefill_penalty_weight=0.0),
        )
        retr_w0._server_urls = retr_off._server_urls
        retr_w0.update_last_role("frontdoor", prefix_tokens=4096)
        res_w0 = retr_w0.retrieve_for_routing({"objective": "write python"})
        assert [round(r.selection_score, 8) for r in res_w0] == [
            round(r.selection_score, 8) for r in res_off
        ]
        assert all(r.cache_affinity == 0.0 for r in res_w0)

        # HybridRouter metadata remains unchanged when flag OFF.
        monkeypatch.delenv("ORCHESTRATOR_CACHE_AFFINITY_SESSION_STICKINESS")
        reset_features()
        hr_off = HybridRouter(retr_off, RuleBasedRouter([]))
        hr_off.route({"objective": "write python"})
        assert "cache_affinity_bonus" not in hr_off.last_decision_meta

    def test_physical_server_slot_affinity_shares_warm_hit_across_co_hosted_roles(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_CACHE_AFFINITY_SESSION_STICKINESS", "1")
        reset_features()

        # 4-model lineup: frontdoor & worker_general share :8080; architect_general is on :8084.
        server_urls = {
            "frontdoor": "http://localhost:8080/",
            "worker_general": "http://localhost:8080",
            "architect_general": "http://localhost:8084",
        }
        k_fd = resolve_server_slot("frontdoor", server_urls=server_urls, slot_id=0)
        k_worker = resolve_server_slot("worker_general", server_urls=server_urls, slot_id=0)
        k_worker_slot1 = resolve_server_slot("worker_general", server_urls=server_urls, slot_id=1)
        k_arch = resolve_server_slot("architect_general", server_urls=server_urls, slot_id=0)

        assert k_fd == k_worker == ServerSlotKey("http://localhost:8080", 0)
        assert k_fd != k_worker_slot1
        assert k_fd != k_arch

        est_same_server = score_server_slot_affinity(
            k_worker,
            warm_key=k_fd,
            prompt_tokens=4096,
            cache_affinity_weight=0.12,
            cold_reprefill_penalty_weight=0.10,
        )
        assert est_same_server.warm_hit is True
        assert est_same_server.cold_reprefill_tokens == 0
        assert est_same_server.cache_affinity_bonus == pytest.approx(0.12)
        assert est_same_server.cold_reprefill_penalty == 0.0

        est_other_slot = score_server_slot_affinity(
            k_worker_slot1,
            warm_key=k_fd,
            prompt_tokens=4096,
            cache_affinity_weight=0.12,
            cold_reprefill_penalty_weight=0.10,
            reference_tokens=8192,
        )
        assert est_other_slot.warm_hit is False
        assert est_other_slot.cold_reprefill_tokens == 4096
        assert est_other_slot.cache_affinity_bonus == 0.0
        assert est_other_slot.cold_reprefill_penalty == pytest.approx(0.05)

        # Verify TwoPhaseRetriever, GraphEnhancedRetriever, and HybridRouter metadata.
        entries = [
            _make_entry("m_arch1", "architect_general", q_value=0.84, context={"prompt_tokens": 4096}),
            _make_entry("m_worker1", "worker_general", q_value=0.80, context={"prompt_tokens": 4096}),
            _make_entry("m_worker2", "worker_general", q_value=0.79, context={"prompt_tokens": 4096}),
        ]
        store, embedder = _make_mock_store_and_embedder(entries)
        cfg = RetrievalConfig(
            cache_affinity_weight=0.15,
            cold_reprefill_penalty_weight=0.10,
            cold_reprefill_reference_tokens=8192,
        )
        retr = TwoPhaseRetriever(store, embedder, cfg)
        retr._server_urls = server_urls
        retr.update_last_role("frontdoor", prefix_tokens=4096)
        ranked = retr.retrieve_for_routing({"objective": "implement cache affinity"})
        assert ranked[0].memory.action == "worker_general:repl"
        assert ranked[0].cache_affinity == pytest.approx(0.15)
        assert ranked[0].cold_reprefill_tokens == 0
        assert ranked[0].p_warm == cfg.warm_probability_hit
        assert ranked[2].memory.action == "architect_general:repl"
        assert ranked[2].cache_affinity == 0.0
        assert ranked[2].cold_reprefill_tokens == 4096
        assert ranked[2].p_warm == cfg.warm_probability_miss

        graph_retr = GraphEnhancedRetriever(store, embedder, config=cfg)
        graph_retr._server_urls = server_urls
        graph_retr.update_last_role("frontdoor", prefix_tokens=4096)
        g_ranked = graph_retr.retrieve_for_routing({"objective": "implement cache affinity"})
        assert g_ranked[0].cache_affinity == pytest.approx(0.15)
        assert g_ranked[0].cold_reprefill_tokens == 0

        hr = HybridRouter(retr, RuleBasedRouter([]))
        chosen, strategy = hr.route({"objective": "implement cache affinity"})
        assert chosen == ["worker_general"]
        assert strategy == "learned"
        assert hr.last_decision_meta["cache_affinity_bonus"] == pytest.approx(0.15)
        assert hr.last_decision_meta["cold_reprefill_tokens"] == 0
        assert hr.last_decision_meta["cache_affinity_server_key"] == "http://localhost:8080#0"

    def test_session_stickiness_hysteresis_prevents_flapping_and_accounts_reprefill(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_CACHE_AFFINITY_SESSION_STICKINESS", "1")
        reset_features()

        server_urls = {
            "frontdoor": "http://localhost:8080",
            "coder_escalation": "http://localhost:8083",
            "architect_general": "http://localhost:8084",
        }
        retr = TwoPhaseRetriever(
            MagicMock(),
            MagicMock(),
            RetrievalConfig(
                cache_affinity_weight=0.10,
                cold_reprefill_penalty_weight=0.10,
                stickiness_escalation_threshold=0.15,
                cold_reprefill_reference_tokens=8192,
            ),
        )
        retr._server_urls = server_urls
        hr = HybridRouter(retr, RuleBasedRouter([]))

        state = SessionStickinessState(session_id="conv-42")
        # Turn 1: starts on frontdoor.
        d1 = hr.apply_session_stickiness(state, "frontdoor", prompt_tokens=4096)
        assert d1.selected_role == "frontdoor"
        assert d1.cold_reprefill_tokens == 0

        # Turn 2: candidate wants coder_escalation, quality_gap=0.18 <= 0.15 + 0.05 (0.20) -> HELD!
        d2 = hr.apply_session_stickiness(state, "coder_escalation", quality_gap=0.18, prompt_tokens=4096)
        assert d2.selected_role == "frontdoor"
        assert d2.kept_sticky is True
        assert d2.switched is False
        assert d2.effective_threshold == pytest.approx(0.20)
        assert d2.cold_reprefill_tokens == 0
        assert d2.cold_reprefill_tokens_saved == 4096

        # Turn 3: another marginal flap toward architect_general (gap=0.19 <= 0.20) -> HELD!
        d3 = hr.apply_session_stickiness(state, "architect_general", quality_gap=0.19, prompt_tokens=4096)
        assert d3.selected_role == "frontdoor"
        assert state.flaps_prevented == 2
        assert state.cold_reprefill_tokens_saved == 8192
        assert state.cumulative_cold_reprefill_tokens == 0

        # Turn 4: strong quality_gap=0.28 > 0.20 -> ESCALATE / SWITCH!
        d4 = hr.apply_session_stickiness(state, "coder_escalation", quality_gap=0.28, prompt_tokens=4096)
        assert d4.selected_role == "coder_escalation"
        assert d4.switched is True
        assert d4.kept_sticky is False
        assert d4.cold_reprefill_tokens == 4096
        assert state.switches == 1
        assert state.cumulative_cold_reprefill_tokens == 4096
        assert state.server_url == "http://localhost:8083"

        # PrefixSlotRegistry tracks bounded slot entries.
        reg = PrefixSlotRegistry(max_entries=2)
        k1 = resolve_server_slot("frontdoor", server_urls=server_urls, slot_id=0)
        k2 = resolve_server_slot("coder_escalation", server_urls=server_urls, slot_id=0)
        k3 = resolve_server_slot("architect_general", server_urls=server_urls, slot_id=0)
        reg.record(session_id="s1", server_key=k1, prefix_hash="aaa", prefix_tokens=1000, role="frontdoor")
        reg.record(session_id="s1", server_key=k2, prefix_hash="bbb", prefix_tokens=2000, role="coder_escalation")
        reg.record(session_id="s1", server_key=k3, prefix_hash="ccc", prefix_tokens=3000, role="architect_general")
        assert reg.match(session_id="s1", server_key=k1, prefix_hash="aaa") == (False, 0)
        assert reg.match(session_id="s1", server_key=k3, prefix_hash="ccc", prompt_tokens=2500) == (True, 2500)
