"""Single-owner SQLite message history with in-process condition waits."""

import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition
from typing import Iterator, Literal

from .topology import Topology

MENTION = re.compile(r"(?<![\w@-])@([A-Za-z0-9_-]+)(?!\w)")


@dataclass(frozen=True)
class Message:
    id: int
    sender: str
    body: str
    channel: str | None
    recipient: str | None
    parent_id: int | None
    thread_id: int


@dataclass(frozen=True)
class Wake:
    reason: Literal["message", "paused", "cancelled", "timeout"]
    message: Message | None = None


class SwarmBus:
    """One bus per run database. Wait observes; read advances the durable cursor."""

    def __init__(self, topology: Topology, database: str | Path = ":memory:"):
        self.topology = topology
        self._changed = Condition()
        self._paused: set[str] = set()
        self._cancelled: set[str] = set()
        self._db = sqlite3.connect(database, check_same_thread=False)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY, sender TEXT NOT NULL, body TEXT NOT NULL,
                channel TEXT, recipient TEXT, parent_id INTEGER, thread_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS cursors (
                participant TEXT PRIMARY KEY, offset INTEGER NOT NULL
            );
        """)

    @classmethod
    @contextmanager
    def open(cls, topology: Topology, database: str | Path = ":memory:") -> Iterator["SwarmBus"]:
        bus = cls(topology, database)
        try:
            yield bus
        finally:
            bus._db.close()

    def _require_participant(self, participant: str) -> None:
        if participant not in self.topology.participants:
            raise PermissionError("unknown participant")

    def post(
        self,
        sender: str,
        body: str,
        *,
        channel: str | None = None,
        recipient: str | None = None,
        parent_id: int | None = None,
    ) -> Message:
        self._require_participant(sender)
        if (channel is None) == (recipient is None):
            raise ValueError("specify exactly one destination")
        if channel is not None:
            policy = self.topology.channels.get(channel)
            if policy is None or sender not in policy.members or sender not in policy.posters:
                raise PermissionError("channel post denied")
        elif recipient not in self.topology.contacts.get(sender, ()):
            raise PermissionError("direct message denied")
        with self._changed:
            if sender in self._cancelled or sender in self._paused:
                raise PermissionError("sender is paused or cancelled")
            thread_id = None
            if parent_id is not None:
                row = self._db.execute(
                    "SELECT * FROM messages WHERE id = ?", (parent_id,)
                ).fetchone()
                if row is None:
                    raise ValueError("unknown parent")
                parent = Message(*row)
                same_dm = {sender, recipient} == {parent.sender, parent.recipient}
                if channel != parent.channel or (channel is None and not same_dm):
                    raise PermissionError("parent belongs to another conversation")
                thread_id = parent.thread_id
            with self._db:
                message_id = self._db.execute(
                    "INSERT INTO messages VALUES (NULL, ?, ?, ?, ?, ?, ?)",
                    (sender, body, channel, recipient, parent_id, thread_id),
                ).lastrowid
                if thread_id is None:
                    thread_id = message_id
                    self._db.execute(
                        "UPDATE messages SET thread_id = ? WHERE id = ?", (thread_id, message_id)
                    )
            self._changed.notify_all()
            return Message(message_id, sender, body, channel, recipient, parent_id, thread_id)

    def _unread(self, participant: str) -> Iterator[Message]:
        channels = {
            name for name, policy in self.topology.channels.items() if participant in policy.members
        }
        rows = self._db.execute(
            "SELECT * FROM messages WHERE id > COALESCE("
            "(SELECT offset FROM cursors WHERE participant = ?), 0) ORDER BY id",
            (participant,),
        )
        for row in rows:
            message = Message(*row)
            if message.channel in channels or (
                message.channel is None
                and participant in (message.sender, message.recipient)
                and message.recipient in self.topology.contacts.get(message.sender, ())
            ):
                yield message

    def read(self, participant: str) -> list[Message]:
        self._require_participant(participant)
        with self._changed:
            messages = list(self._unread(participant))
            if messages:
                with self._db:
                    self._db.execute(
                        "INSERT INTO cursors VALUES (?, ?) ON CONFLICT(participant) "
                        "DO UPDATE SET offset = excluded.offset",
                        (participant, messages[-1].id),
                    )
            return messages

    def wait(self, participant: str, timeout: float | None = None) -> Wake:
        self._require_participant(participant)

        def ready() -> Wake | None:
            if participant in self._cancelled:
                return Wake("cancelled")
            if participant in self._paused:
                return Wake("paused")
            for message in self._unread(participant):
                if message.sender == participant:
                    continue
                if (
                    message.channel is None
                    or not self.topology.channels[message.channel].mention_only
                    or participant in MENTION.findall(message.body)
                ):
                    return Wake("message", message)
            return None

        with self._changed:
            return self._changed.wait_for(ready, timeout) or Wake("timeout")

    def control(self, participant: str, action: Literal["pause", "resume", "cancel"]) -> None:
        self._require_participant(participant)
        with self._changed:
            if action == "pause":
                self._paused.add(participant)
            elif action == "resume":
                self._paused.discard(participant)
            elif action == "cancel":
                self._cancelled.add(participant)
            else:
                raise ValueError("unknown control action")
            self._changed.notify_all()
