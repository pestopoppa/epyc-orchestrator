"""Deterministic offline evaluation for CM-5 handle persistence and handle-vs-peek savings.

Proves without inference:
1. Handles survive a real ``SQLiteSessionStore`` checkpoint save -> reload -> branch fork ->
   ``REPLEnvironment.restore()`` cycle (with 256 KiB per-value / 1 MiB total caps and
   failed-cell rollback isolation).
2. Token/character savings of handle-reference (``store`` / ``load`` / ``handles``) vs
   repeated ``peek`` re-reads across representative multi-turn large-output payloads.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.features import reset_features
from src.repl_environment.codemode_tools import (
    ENV_HANDLES,
    MAX_TOTAL_BYTES,
    MAX_VALUE_BYTES,
    HandleStore,
)
from src.repl_environment.environment import REPLEnvironment
from src.session.models import Session
from src.session.persister import SessionPersister
from src.session.protocol import normalize_checkpoint_for_repl_restore
from src.session.sqlite_store import SQLiteSessionStore


@dataclass(frozen=True)
class PayloadEvalRow:
    name: str
    payload_bytes: int
    reread_turns: int
    peek_chars: int
    handle_chars: int
    chars_saved: int
    char_savings_pct: float
    peek_est_tokens: int
    handle_est_tokens: int
    tokens_saved: int
    token_savings_pct: float


def _est_tokens(chars: int) -> int:
    # Standard 4-chars-per-token deterministic estimator matching rough prompt accounting.
    return max(1, int(math.ceil(max(0, chars) / 4.0)))


def evaluate_handle_vs_peek_savings(
    payload_specs: list[tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    """Compare prompt-injected character/token cost of ``peek`` re-reads vs ``store``/``load`` handles.

    Args:
        payload_specs: Optional list of ``(name, payload_bytes, reread_turns)`` tuples.
            All payloads stay within the CM-5 per-value cap (256 KiB).
    """
    specs = payload_specs or [
        ("grep_scan_4k", 4 * 1024, 3),
        ("ast_index_16k", 16 * 1024, 4),
        ("log_bundle_48k", 48 * 1024, 4),
        ("trace_dump_96k", 96 * 1024, 5),
        ("corpus_slice_180k", 180 * 1024, 5),
    ]

    hs = HandleStore()
    rows: list[PayloadEvalRow] = []
    for name, target_bytes, reread_turns in specs:
        hs.begin_cell()
        # Construct deterministic JSON object slightly under target_bytes.
        pad_len = max(64, target_bytes - 64)
        payload = {"name": name, "items": ["x" * pad_len]}
        handle_ref = hs.store(name, payload)
        hs.commit()

        raw_json = hs.snapshot()[name]
        payload_chars = len(raw_json)
        assert len(raw_json.encode("utf-8")) <= MAX_VALUE_BYTES

        # Baseline (peek re-read): each turn re-reading the chunk surfaces payload_chars
        # in the REPL observation fed back into the model prompt.
        peek_call_overhead = len(f"print(peek(0, {payload_chars}))")
        peek_chars = reread_turns * (payload_chars + peek_call_overhead)

        # Handle reference: turn 1 prints the compact handle reference + handle catalog size;
        # subsequent turns pass the handle name / load() inside code without echoing payload bytes.
        catalog_line = json.dumps({name: len(raw_json.encode("utf-8"))})
        per_ref_chars = len(handle_ref) + len(f"load({handle_ref!r})")
        handle_chars = len(handle_ref) + len(catalog_line) + max(0, reread_turns - 1) * per_ref_chars

        chars_saved = max(0, peek_chars - handle_chars)
        peek_toks = _est_tokens(peek_chars)
        handle_toks = _est_tokens(handle_chars)
        toks_saved = max(0, peek_toks - handle_toks)

        rows.append(
            PayloadEvalRow(
                name=name,
                payload_bytes=len(raw_json.encode("utf-8")),
                reread_turns=reread_turns,
                peek_chars=peek_chars,
                handle_chars=handle_chars,
                chars_saved=chars_saved,
                char_savings_pct=round(100.0 * chars_saved / max(1, peek_chars), 6),
                peek_est_tokens=peek_toks,
                handle_est_tokens=handle_toks,
                tokens_saved=toks_saved,
                token_savings_pct=round(100.0 * toks_saved / max(1, peek_toks), 6),
            )
        )

    total_peek_chars = sum(r.peek_chars for r in rows)
    total_handle_chars = sum(r.handle_chars for r in rows)
    total_chars_saved = sum(r.chars_saved for r in rows)
    total_peek_tokens = sum(r.peek_est_tokens for r in rows)
    total_handle_tokens = sum(r.handle_est_tokens for r in rows)
    total_tokens_saved = sum(r.tokens_saved for r in rows)

    return {
        "max_value_bytes": MAX_VALUE_BYTES,
        "max_total_bytes": MAX_TOTAL_BYTES,
        "scenario_count": len(rows),
        "total_peek_chars": total_peek_chars,
        "total_handle_chars": total_handle_chars,
        "total_chars_saved": total_chars_saved,
        "char_savings_pct": round(100.0 * total_chars_saved / max(1, total_peek_chars), 6),
        "total_peek_est_tokens": total_peek_tokens,
        "total_handle_est_tokens": total_handle_tokens,
        "total_tokens_saved": total_tokens_saved,
        "token_savings_pct": round(100.0 * total_tokens_saved / max(1, total_peek_tokens), 6),
        "rows": [asdict(r) for r in rows],
    }


def verify_sqlite_branch_checkpoint_roundtrip(work_dir: Path | None = None) -> dict[str, Any]:
    """Exercise real SQLiteSessionStore save -> reload -> branch fork -> REPL restore."""
    import os

    prev_handles = os.environ.get(ENV_HANDLES)
    prev_replay = os.environ.get("ORCHESTRATOR_REPLAY_RECORDING")
    os.environ[ENV_HANDLES] = "1"
    os.environ["ORCHESTRATOR_REPLAY_RECORDING"] = "0"
    reset_features()
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    try:
        db_path = root / "sessions.db"
        emb_path = root / "session_embeddings.npy"
        store1 = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
        session = Session.create(name="cm5-branch-eval", project="eval")
        store1.create_session(session)
        persister = SessionPersister(store1, session.id)

        repl = REPLEnvironment(context="cm5 evaluation context")
        r1 = repl.execute(
            "h1 = store('scan_a', {'rows': list(range(500)), 'tag': 'v1'})\n"
            "h2 = store('scan_b', {'summary': 'ok', 'n': 42})"
        )
        assert not r1.error, f"unexpected cell error: {r1.error}"
        # Failing cell must roll back its handle mutation.
        r2 = repl.execute("store('rolled_back', {'bad': True})\nraise RuntimeError('boom')")
        assert r2.error is not None
        assert "rolled_back" not in repl._handle_store.handles()

        cp = persister.save_checkpoint(repl, trigger="explicit")
        assert cp.handle_store is not None
        assert set(cp.handle_store) == {"scan_a", "scan_b"}
        store1.close()

        # Re-open a fresh SQLiteSessionStore and branch via fork_task_id + build_resume_context.
        store2 = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
        resume_ctx = store2.build_resume_context(session.id)
        assert resume_ctx is not None and resume_ctx.checkpoint is not None
        forked_task_id = resume_ctx.session.fork_task_id()
        store2.update_session(resume_ctx.session)

        payload, diag = normalize_checkpoint_for_repl_restore(resume_ctx.checkpoint.to_dict())
        assert "handle_store" in payload

        branch_a = REPLEnvironment(context="cm5 evaluation context", task_id=forked_task_id)
        branch_a.restore(payload)
        branch_b = REPLEnvironment(context="cm5 evaluation context", task_id=f"{session.id}__b2")
        branch_b.restore(payload)

        out_a = branch_a.execute("print(len(load('handle:scan_a')['rows']), load('scan_b')['n'])")
        assert not out_a.error and out_a.output.strip() == "500 42"

        # Mutate branch_a and fail a cell in branch_a; verify branch_b and SQLite stay clean.
        branch_a.execute("store('scan_b', {'summary': 'branch_a_only', 'n': 99})")
        branch_a.execute("store('failed_branch_write', 1)\n1/0")
        assert branch_b._handle_store.load("scan_b") == {"summary": "ok", "n": 42}
        assert "failed_branch_write" not in branch_a._handle_store.handles()

        reloaded_cp = store2.get_latest_checkpoint(session.id)
        assert reloaded_cp is not None and reloaded_cp.handle_store is not None
        assert json.loads(reloaded_cp.handle_store["scan_b"]) == {"summary": "ok", "n": 42}
        store2.close()

        return {
            "sqlite_roundtrip_ok": True,
            "branch_fork_isolation_ok": True,
            "failed_cell_rollback_ok": True,
            "restored_handle_keys": sorted(payload["handle_store"].keys()),
            "protocol_compat_mode": diag["compat_mode"],
            "forked_task_id": forked_task_id,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        if prev_handles is None:
            os.environ.pop(ENV_HANDLES, None)
        else:
            os.environ[ENV_HANDLES] = prev_handles
        if prev_replay is None:
            os.environ.pop("ORCHESTRATOR_REPLAY_RECORDING", None)
        else:
            os.environ["ORCHESTRATOR_REPLAY_RECORDING"] = prev_replay
        reset_features()


def run_cm5_offline_eval() -> dict[str, Any]:
    """Run both SQLite branch-checkpoint round-trip and handle-vs-peek savings eval."""
    roundtrip = verify_sqlite_branch_checkpoint_roundtrip()
    savings = evaluate_handle_vs_peek_savings()
    return {
        "roundtrip": roundtrip,
        "handle_vs_peek": savings,
    }


if __name__ == "__main__":
    print(json.dumps(run_cm5_offline_eval(), indent=2, sort_keys=True))
