"""Durable message delivery with a SQLite-serialized writer and resumable consumers."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def request_id_for(producer: str, event_key: str) -> str:
    """Derive a stable retry ID from a producer and its logical event identity."""
    if not producer or not event_key:
        raise ValueError("producer and event key are required")
    identity = json.dumps([producer, event_key], separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


@dataclass(frozen=True)
class Message:
    offset: int
    request_id: str
    topic: str
    payload: dict[str, Any]


class SQLiteMessageBoard:
    """An append-only board. Each write transaction takes SQLite's single writer lock.

    Use a dedicated local database path. Consumers acknowledge the highest contiguous
    processed offset in their topic and can replay unacknowledged messages.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS msgboard_messages (
                        offset INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL UNIQUE,
                        topic TEXT NOT NULL,
                        payload TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS msgboard_topic_offset "
                    "ON msgboard_messages (topic, offset)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS msgboard_cursors (
                        consumer TEXT NOT NULL,
                        topic TEXT NOT NULL,
                        offset INTEGER NOT NULL REFERENCES msgboard_messages(offset),
                        PRIMARY KEY (consumer, topic)
                    )
                    """
                )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5.0)) as conn:
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn

    def publish(self, request_id: str, topic: str, payload: dict[str, Any]) -> Message:
        """Commit before returning; a repeated ID returns the first committed message."""
        if not request_id or not topic:
            raise ValueError("request ID and topic are required")
        with self._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT offset, request_id, topic, payload FROM msgboard_messages "
                "WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
                cursor = conn.execute(
                    "INSERT INTO msgboard_messages (request_id, topic, payload) VALUES (?, ?, ?)",
                    (request_id, topic, body),
                )
                row = (cursor.lastrowid, request_id, topic, body)
        offset, stored_id, stored_topic, body = row
        return Message(offset, stored_id, stored_topic, json.loads(body))

    def cursor(self, consumer: str, topic: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT offset FROM msgboard_cursors WHERE consumer = ? AND topic = ?",
                (consumer, topic),
            ).fetchone()
        return row[0] if row else 0

    def resume(self, consumer: str, topic: str, *, limit: int = 100) -> list[Message]:
        """Read a topic page from the durable offset without advancing it."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT offset, request_id, topic, payload
                FROM msgboard_messages
                WHERE topic = ? AND offset > COALESCE(
                    (SELECT offset FROM msgboard_cursors WHERE consumer = ? AND topic = ?), 0
                )
                ORDER BY offset LIMIT ?
                """,
                (topic, consumer, topic, limit),
            ).fetchall()
        return [Message(offset, rid, topic, json.loads(body)) for offset, rid, topic, body in rows]

    def acknowledge(self, consumer: str, topic: str, offset: int) -> int:
        """Persist processed progress for this consumer and topic, ignoring stale offsets."""
        if not consumer or not topic or type(offset) is not int or offset <= 0:
            raise ValueError("consumer, topic and positive integer offset are required")
        with self._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if (
                conn.execute(
                    "SELECT 1 FROM msgboard_messages WHERE topic = ? AND offset = ?",
                    (topic, offset),
                ).fetchone()
                is None
            ):
                raise ValueError("offset does not identify a message in this topic")
            row = conn.execute(
                """
                INSERT INTO msgboard_cursors (consumer, topic, offset) VALUES (?, ?, ?)
                ON CONFLICT(consumer, topic) DO UPDATE SET offset = max(offset, excluded.offset)
                RETURNING offset
                """,
                (consumer, topic, offset),
            ).fetchone()
        return row[0]
