#!/usr/bin/env python3
"""Re-embed episodic memories that lack FAISS embeddings.

Launches multiple temporary llama-server instances with BGE-large in parallel,
embeds all live indexed memories using concurrent requests,
and saves the result as a numpy array keyed by memory ID.

One-time operation to recover embeddings lost when the FAISS index was rebuilt.
The output is consumed by extract_training_data.py.

Usage:
    python3 scripts/graph_router/reembed_episodic_store.py [--servers 8] [--batch-size 128]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("reembed")

DEFAULT_DB = PROJECT_ROOT / "orchestration/repl_memory/sessions/episodic.db"
DEFAULT_MODEL = Path("/mnt/raid0/llm/models/bge-large-en-v1.5-f16.gguf")
DEFAULT_OUTPUT = PROJECT_ROOT / "orchestration/repl_memory/sessions/reembedded.npz"

from scripts.graph_router.extract_training_data import normalize_action
from scripts.server.stack_env import compose_ld_library_path
from src.registry import kernel_paths
from orchestration.repl_memory.indexed_memory_policy import indexed_memory_predicate
from orchestration.repl_memory.memory_record import (
    _epd3_canonical_embedding_text_on,
    canonical_embedding_text,
    record_from_legacy_context,
)

TEXT_FIELDS = (
    "objective",
    "task_description",
    "prompt",
    "question",
    "query",
    "input",
    "description",
    "title",
)


def _text_value(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple)):
        parts = [_text_value(item) for item in value]
        return " ".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        # Keep the fallback deterministic and compact; most semantic signal is
        # already in the explicit text fields handled before this branch.
        try:
            return json.dumps(value, sort_keys=True, ensure_ascii=False)[:900].strip()
        except TypeError:
            return str(value).strip()
    return str(value).strip()


def memory_embedding_text(
    *,
    action: str,
    action_type: str,
    context: dict,
    outcome: object,
    limit: int = 450,
    canonical: bool | None = None,
) -> str:
    """Return stable semantic text for rebuilding a memory embedding.

    When ``epd3_canonical_embedding_text`` is OFF (default until EG2 re-embed),
    preserves the legacy raw-field BGE repair text byte-for-byte. When ON (or
    ``canonical=True``), normalizes through ``canonical_embedding_text(...)``
    so repair paths never re-introduce raw unprefixed or ``priority:`` drift.
    """
    use_canonical = _epd3_canonical_embedding_text_on() if canonical is None else bool(canonical)
    if use_canonical:
        rec = record_from_legacy_context(context if isinstance(context, dict) else {})
        if rec.is_task_memory():
            return canonical_embedding_text(
                objective=rec.objective,
                task_type=rec.task_type,
            )
        task_type = context.get("task_type") if isinstance(context, dict) else None
        for field in TEXT_FIELDS:
            text = _text_value(context.get(field) if isinstance(context, dict) else None)
            if text:
                return canonical_embedding_text(objective=text, task_type=task_type)
        fallback_parts = [
            f"action_type={action_type}",
            f"action={action}",
        ]
        for field in ("task_type", "source", "question_id", "suite", "tier"):
            text = _text_value(context.get(field) if isinstance(context, dict) else None)
            if text:
                fallback_parts.append(f"{field}={text}")
        outcome_text = _text_value(outcome)
        if outcome_text:
            fallback_parts.append(f"outcome={outcome_text[:160]}")
        return canonical_embedding_text(
            objective=" | ".join(fallback_parts),
            task_type=task_type,
        )

    for field in TEXT_FIELDS:
        text = _text_value(context.get(field))
        if text:
            return text[:limit]

    fallback_parts = [
        f"action_type={action_type}",
        f"action={action}",
    ]
    for field in ("task_type", "source", "question_id", "suite", "tier"):
        text = _text_value(context.get(field))
        if text:
            fallback_parts.append(f"{field}={text}")
    outcome_text = _text_value(outcome)
    if outcome_text:
        fallback_parts.append(f"outcome={outcome_text[:160]}")
    return " | ".join(fallback_parts)[:limit]


def rows_for_embedding(
    rows: list[tuple[str, str, str, str | None, object, float]],
    *,
    canonical: bool | None = None,
) -> tuple[list[tuple[str, str, dict, str, float]], dict[str, int]]:
    """Normalize SQLite memory rows into re-embedding rows and skip counts."""
    valid_rows: list[tuple[str, str, dict, str, float]] = []
    skipped = {"bad_json": 0, "empty_text": 0}
    for row in rows:
        mem_id, action, action_type, ctx_json, outcome, q_value = row
        try:
            ctx = json.loads(ctx_json) if ctx_json else {}
        except (TypeError, json.JSONDecodeError):
            skipped["bad_json"] += 1
            ctx = {}
        if not isinstance(ctx, dict):
            skipped["bad_json"] += 1
            ctx = {}

        text = memory_embedding_text(
            action=action,
            action_type=action_type,
            context=ctx,
            outcome=outcome,
            canonical=canonical,
        )
        if not text:
            skipped["empty_text"] += 1
            continue

        canonical = normalize_action(action) or action
        valid_rows.append((mem_id, canonical, ctx, text, q_value))
    return valid_rows, skipped


def load_only_ids(path: Path | None) -> set[str] | None:
    """Load an optional newline-delimited ID allowlist."""
    if path is None:
        return None
    ids = {line.strip() for line in path.read_text().splitlines() if line.strip()}
    if not ids:
        raise SystemExit(f"--only-ids-file {path} did not contain any IDs")
    return ids


def probe_existing_server(port: int, timeout: float = 1.0) -> bool:
    """Return True if a healthy embedding server is already running on `port`.

    Used to skip-and-reuse stack-owned embedders rather than colliding with them.
    """
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def start_embedding_server(model_path: Path, port: int, threads: int) -> subprocess.Popen:
    """Launch temporary llama-server for embedding from the kernel store."""
    cmd = [
        str(kernel_paths.server_binary("cpu")),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-np", "4",
        "-t", str(threads),
        "-c", "512",
        "--embeddings",
        "--pooling", "cls",
        "--flash-attn", "on",
    ]
    env = os.environ.copy()
    ld_paths = kernel_paths.backend_ld_library_path("cpu")
    if ld_paths:
        env["LD_LIBRARY_PATH"] = compose_ld_library_path(ld_paths, env.get("LD_LIBRARY_PATH", ""))
    log_dir = Path(os.environ.get("ORCHESTRATOR_PATHS_LOG_DIR", str(PROJECT_ROOT / "logs")))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"reembed_{port}.log"
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=os.setsid,
        )

    url = f"http://127.0.0.1:{port}/health"
    for i in range(60):
        if proc.poll() is not None:
            raise RuntimeError(f"BGE server on port {port} exited rc={proc.returncode}; see {log_path}")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                logger.info("BGE server ready on port %d (took %ds)", port, i)
                return proc
        except requests.ConnectionError:
            pass
        time.sleep(1)

    proc.kill()
    raise RuntimeError(f"BGE server on port {port} failed to start within 60s; see {log_path}")


def embed_batch(texts: list[str], port: int) -> np.ndarray:
    """Embed a batch of texts via llama-server /embedding endpoint."""
    url = f"http://127.0.0.1:{port}/embedding"
    resp = requests.post(url, json={"content": texts}, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    embeddings = []
    for item in data:
        if isinstance(item, dict) and "embedding" in item:
            embeddings.append(item["embedding"])
        elif isinstance(item, list):
            embeddings.append(item)
        else:
            raise ValueError(f"Unexpected embedding format: {type(item)}")

    return np.array(embeddings, dtype=np.float32)


def retry_port_order(primary_port: int, ports: list[int]) -> list[int]:
    """Return primary port, then the rest of the pool in round-robin order."""
    try:
        start_idx = ports.index(primary_port)
    except ValueError:
        return [primary_port] + ports
    return [ports[(start_idx + offset) % len(ports)] for offset in range(len(ports))]


def embed_batch_indexed(batch_idx: int, texts: list[str], port: int, ports: list[int]):
    """Embed a batch and return (batch_idx, embeddings) for ordered reassembly."""
    retry_ports = retry_port_order(port, ports)
    last_error: Exception | None = None
    for attempt, candidate_port in enumerate(retry_ports, start=1):
        try:
            embs = embed_batch(texts, candidate_port)
            if attempt > 1:
                logger.info(
                    "Batch %d recovered on port %d after %d attempt(s)",
                    batch_idx, candidate_port, attempt,
                )
            return batch_idx, embs
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Batch %d failed on port %d attempt %d/%d: %s",
                batch_idx, candidate_port, attempt, len(retry_ports), exc,
            )
    raise RuntimeError(f"batch {batch_idx} failed on all embedding ports") from last_error


def main():
    parser = argparse.ArgumentParser(description="Re-embed episodic memories (parallel)")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB))
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--base-port", type=int, default=8090)
    parser.add_argument("--servers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads-per-server", type=int, default=4)
    parser.add_argument(
        "--only-ids-file",
        type=str,
        default=None,
        help="Optional newline-delimited memory IDs to re-embed instead of all rows.",
    )
    parser.add_argument(
        "--canonical-epd3",
        action="store_true",
        help="Use EPD-3 canonical priority-free embedding text (post-EG2 only).",
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    output_path = Path(args.output)
    ports = list(range(args.base_port, args.base_port + args.servers))
    only_ids = load_only_ids(Path(args.only_ids_file) if args.only_ids_file else None)

    # ── Extract memories from SQLite ──
    logger.info("Reading memories from %s", db_path)
    conn = sqlite3.connect(db_path)
    rows = conn.execute(f"""
        SELECT id, action, action_type, context, outcome, q_value
        FROM memories
        WHERE {indexed_memory_predicate()}
        ORDER BY created_at
    """).fetchall()
    conn.close()
    if only_ids is not None:
        before = len(rows)
        rows = [row for row in rows if row[0] in only_ids]
        logger.info("Filtered to %d / %d requested memory IDs", len(rows), before)
        missing = only_ids - {row[0] for row in rows}
        if missing:
            raise SystemExit(
                f"{len(missing)} requested ID(s) were not found in the episodic DB; "
                f"first missing: {sorted(missing)[:5]}"
            )
    logger.info("Loaded %d memories", len(rows))

    valid_rows, skipped = rows_for_embedding(
        rows, canonical=True if args.canonical_epd3 else None
    )

    total = len(valid_rows)
    logger.info(
        "Valid for embedding: %d / %d (skipped: bad_json=%d, empty_text=%d)",
        total, len(rows), skipped["bad_json"], skipped["empty_text"],
    )
    if not valid_rows:
        logger.error("No valid rows to embed")
        sys.exit(1)

    # ── Probe existing servers; launch only the missing ones ──
    # Stack-owned embedders (orchestrator_stack.py runs 6 on 8090-8095) are
    # reused in place. We only own & later kill the ones we spawned ourselves.
    reused_ports: list[int] = []
    spawned_ports: list[int] = []
    server_procs: list[subprocess.Popen] = []
    for port in ports:
        if probe_existing_server(port):
            reused_ports.append(port)
            logger.info("Reusing existing healthy embedding server on port %d", port)
            continue
        spawned_ports.append(port)
    if reused_ports:
        logger.info("Reusing %d stack-owned server(s): %s", len(reused_ports), reused_ports)
    try:
        if spawned_ports:
            logger.info("Launching %d new BGE server(s) on ports %s", len(spawned_ports), spawned_ports)
            # Launch sequentially to avoid concurrent mlock; inside try so a failed
            # launch still stops the servers already spawned.
            for port in spawned_ports:
                server_procs.append(start_embedding_server(Path(args.model), port, args.threads_per_server))

        # ── Build batches ──
        batches = []
        for start in range(0, total, args.batch_size):
            end = min(start + args.batch_size, total)
            texts = [valid_rows[i][3] for i in range(start, end)]
            batches.append((start, end, texts))

        logger.info(
            "Processing %d batches of size %d across %d servers",
            len(batches), args.batch_size, args.servers,
        )

        # ── Embed in parallel with ThreadPoolExecutor ──
        results_map: dict[int, np.ndarray] = {}
        completed = 0
        t0 = time.time()

        with ThreadPoolExecutor(max_workers=args.servers) as executor:
            futures = {}
            for batch_idx, (start, end, texts) in enumerate(batches):
                port = ports[batch_idx % args.servers]
                fut = executor.submit(embed_batch_indexed, batch_idx, texts, port, ports)
                futures[fut] = (batch_idx, start, end)

            for fut in as_completed(futures):
                batch_idx, start, end = futures[fut]
                try:
                    idx, embs = fut.result()
                    results_map[idx] = embs
                    completed += end - start
                    elapsed = time.time() - t0
                    rate = completed / elapsed if elapsed > 0 else 0
                    if len(results_map) % 50 == 0 or completed == total:
                        eta = (total - completed) / rate if rate > 0 else 0
                        logger.info(
                            "Progress: %d / %d (%.1f%%) — %.0f emb/s — ETA %.0fs",
                            completed, total, 100.0 * completed / total, rate, eta,
                        )
                except Exception as e:
                    logger.error("Batch %d-%d failed: %s", start, end, e)
                    raise

        # ── Reassemble in original order ──
        if len(results_map) != len(batches):
            missing = sorted(set(range(len(batches))) - set(results_map))
            raise RuntimeError(
                f"Missing embeddings for {len(missing)} batch(es); first missing: {missing[:10]}"
            )
        all_ids = []
        all_embeddings = []
        all_actions = []
        all_q_values = []
        all_contexts = []

        for batch_idx in sorted(results_map.keys()):
            start, end, _ = batches[batch_idx]
            embs = results_map[batch_idx]
            for i, row_idx in enumerate(range(start, end)):
                mem_id, canonical, ctx, _, q_value = valid_rows[row_idx]
                all_ids.append(mem_id)
                all_embeddings.append(embs[i])
                all_actions.append(canonical)
                all_q_values.append(q_value)
                all_contexts.append(json.dumps(ctx))

        logger.info("Embedded %d / %d memories in %.1fs", len(all_ids), total, time.time() - t0)

    finally:
        # Kill all servers
        for proc in server_procs:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        logger.info("All BGE servers stopped")

    # ── Save ──
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        ids=np.array(all_ids, dtype=object),
        embeddings=np.stack(all_embeddings),
        actions=np.array(all_actions, dtype=object),
        q_values=np.array(all_q_values, dtype=np.float32),
        contexts=np.array(all_contexts, dtype=object),
    )
    logger.info(
        "Saved %d embeddings to %s (%.1f MB)",
        len(all_ids), output_path,
        output_path.stat().st_size / 1e6,
    )


if __name__ == "__main__":
    main()
