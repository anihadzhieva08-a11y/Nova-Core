"""SQLite persistence, isolated by mode.

Every read and write is keyed by (mode, conversation_id), so the same
conversation id in Work and Personal are two unrelated conversations.

"Start fresh" bumps a conversation's epoch and deletes its messages. The
epoch is stored, so it survives restarts: a response computed for an older
epoch is never written (see commit_turn).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

MODES = ("work", "personal")
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (
    mode TEXT NOT NULL CHECK (mode IN ('work', 'personal')),
    conversation_id TEXT NOT NULL,
    epoch INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (mode, conversation_id)
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL CHECK (mode IN ('work', 'personal')),
    conversation_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    tool_calls TEXT,
    tool_call_id TEXT,
    tool_name TEXT,
    language TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages (mode, conversation_id, epoch, id);
CREATE TABLE IF NOT EXISTS pending_tool_calls (
    mode TEXT NOT NULL CHECK (mode IN ('work', 'personal')),
    conversation_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    call_id TEXT NOT NULL,
    name TEXT NOT NULL,
    arguments TEXT NOT NULL,
    round INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (mode, conversation_id, call_id)
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL CHECK (mode IN ('work', 'personal')),
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_mode ON memories (mode, id);
"""


@dataclass
class Message:
    role: str
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    language: str | None = None
    created_at: float | None = None

    def to_public(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
            out["tool_name"] = self.tool_name
        if self.created_at is not None:
            out["created_at"] = self.created_at
        return out


@dataclass
class PendingCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    round: int


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
            self._db.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- helpers -----------------------------------------------------------
    def _tx(self):
        store = self

        class _Tx:
            def __enter__(self_inner):
                store._lock.acquire()
                store._db.execute("BEGIN IMMEDIATE")
                return store._db

            def __exit__(self_inner, exc_type, exc, tb):
                try:
                    store._db.execute("ROLLBACK" if exc_type else "COMMIT")
                finally:
                    store._lock.release()
                return False

        return _Tx()

    @staticmethod
    def _check_mode(mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"invalid mode {mode!r}")

    # -- conversations -----------------------------------------------------
    def ensure_conversation(self, mode: str, conversation_id: str) -> int:
        self._check_mode(mode)
        now = time.time()
        with self._tx() as db:
            db.execute(
                "INSERT OR IGNORE INTO conversations (mode, conversation_id, epoch, created_at, updated_at)"
                " VALUES (?, ?, 0, ?, ?)",
                (mode, conversation_id, now, now),
            )
            row = db.execute(
                "SELECT epoch FROM conversations WHERE mode = ? AND conversation_id = ?",
                (mode, conversation_id),
            ).fetchone()
        return int(row["epoch"])

    def current_epoch(self, mode: str, conversation_id: str) -> int | None:
        self._check_mode(mode)
        with self._lock:
            row = self._db.execute(
                "SELECT epoch FROM conversations WHERE mode = ? AND conversation_id = ?",
                (mode, conversation_id),
            ).fetchone()
        return None if row is None else int(row["epoch"])

    def history(self, mode: str, conversation_id: str, epoch: int) -> list[Message]:
        self._check_mode(mode)
        with self._lock:
            rows = self._db.execute(
                "SELECT role, content, tool_calls, tool_call_id, tool_name, language, created_at"
                " FROM messages WHERE mode = ? AND conversation_id = ? AND epoch = ? ORDER BY id",
                (mode, conversation_id, epoch),
            ).fetchall()
        return [
            Message(
                role=r["role"],
                content=r["content"],
                tool_calls=json.loads(r["tool_calls"]) if r["tool_calls"] else None,
                tool_call_id=r["tool_call_id"],
                tool_name=r["tool_name"],
                language=r["language"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def pending_calls(self, mode: str, conversation_id: str, epoch: int) -> list[PendingCall]:
        self._check_mode(mode)
        with self._lock:
            rows = self._db.execute(
                "SELECT call_id, name, arguments, round FROM pending_tool_calls"
                " WHERE mode = ? AND conversation_id = ? AND epoch = ? ORDER BY rowid",
                (mode, conversation_id, epoch),
            ).fetchall()
        return [
            PendingCall(r["call_id"], r["name"], json.loads(r["arguments"]), int(r["round"])) for r in rows
        ]

    def commit_turn(
        self,
        mode: str,
        conversation_id: str,
        epoch: int,
        messages: Iterable[Message],
        pending: Iterable[PendingCall] = (),
    ) -> bool:
        """Atomically append a turn, only if the conversation is still at `epoch`.

        Returns False (and writes nothing) if the conversation was reset or
        deleted after the turn started: a late response is discarded.
        """
        self._check_mode(mode)
        now = time.time()
        with self._tx() as db:
            row = db.execute(
                "SELECT epoch FROM conversations WHERE mode = ? AND conversation_id = ?",
                (mode, conversation_id),
            ).fetchone()
            if row is None or int(row["epoch"]) != epoch:
                return False
            db.execute(
                "DELETE FROM pending_tool_calls WHERE mode = ? AND conversation_id = ?",
                (mode, conversation_id),
            )
            for m in messages:
                db.execute(
                    "INSERT INTO messages (mode, conversation_id, epoch, role, content, tool_calls,"
                    " tool_call_id, tool_name, language, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        mode,
                        conversation_id,
                        epoch,
                        m.role,
                        m.content,
                        json.dumps(m.tool_calls) if m.tool_calls else None,
                        m.tool_call_id,
                        m.tool_name,
                        m.language,
                        now,
                    ),
                )
            for p in pending:
                db.execute(
                    "INSERT INTO pending_tool_calls (mode, conversation_id, epoch, call_id, name, arguments,"
                    " round, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (mode, conversation_id, epoch, p.call_id, p.name, json.dumps(p.arguments), p.round, now),
                )
            db.execute(
                "UPDATE conversations SET updated_at = ? WHERE mode = ? AND conversation_id = ?",
                (now, mode, conversation_id),
            )
        return True

    def reset_conversation(self, mode: str, conversation_id: str) -> int:
        """Start fresh: delete the conversation's content and bump its epoch.

        The conversation row is kept as a tombstone (ids and epoch only, no
        content) so that the new epoch survives restarts.
        """
        self._check_mode(mode)
        now = time.time()
        with self._tx() as db:
            db.execute(
                "INSERT OR IGNORE INTO conversations (mode, conversation_id, epoch, created_at, updated_at)"
                " VALUES (?, ?, 0, ?, ?)",
                (mode, conversation_id, now, now),
            )
            db.execute(
                "UPDATE conversations SET epoch = epoch + 1, updated_at = ? WHERE mode = ? AND conversation_id = ?",
                (now, mode, conversation_id),
            )
            db.execute("DELETE FROM messages WHERE mode = ? AND conversation_id = ?", (mode, conversation_id))
            db.execute(
                "DELETE FROM pending_tool_calls WHERE mode = ? AND conversation_id = ?", (mode, conversation_id)
            )
            row = db.execute(
                "SELECT epoch FROM conversations WHERE mode = ? AND conversation_id = ?",
                (mode, conversation_id),
            ).fetchone()
        return int(row["epoch"])

    def reset_mode(self, mode: str) -> int:
        """Delete all history and memory of one mode. Returns conversations reset."""
        self._check_mode(mode)
        now = time.time()
        with self._tx() as db:
            cur = db.execute(
                "UPDATE conversations SET epoch = epoch + 1, updated_at = ? WHERE mode = ?", (now, mode)
            )
            count = cur.rowcount
            db.execute("DELETE FROM messages WHERE mode = ?", (mode,))
            db.execute("DELETE FROM pending_tool_calls WHERE mode = ?", (mode,))
            db.execute("DELETE FROM memories WHERE mode = ?", (mode,))
        with self._lock:
            # Reclaim the space so deleted text does not linger in free pages.
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._db.execute("VACUUM")
        return count

    def list_conversations(self, mode: str) -> list[dict[str, Any]]:
        self._check_mode(mode)
        with self._lock:
            rows = self._db.execute(
                "SELECT c.conversation_id, c.epoch, c.updated_at,"
                " (SELECT COUNT(*) FROM messages m WHERE m.mode = c.mode AND m.conversation_id = c.conversation_id"
                "  AND m.epoch = c.epoch) AS message_count"
                " FROM conversations c WHERE c.mode = ? ORDER BY c.updated_at DESC",
                (mode,),
            ).fetchall()
        return [
            {
                "conversation_id": r["conversation_id"],
                "epoch": int(r["epoch"]),
                "updated_at": r["updated_at"],
                "message_count": int(r["message_count"]),
            }
            for r in rows
            if int(r["message_count"]) > 0
        ]

    # -- memory --------------------------------------------------------------
    def add_memory(self, mode: str, content: str) -> dict[str, Any]:
        self._check_mode(mode)
        now = time.time()
        with self._tx() as db:
            cur = db.execute(
                "INSERT INTO memories (mode, content, created_at) VALUES (?, ?, ?)", (mode, content, now)
            )
            mem_id = cur.lastrowid
        return {"id": mem_id, "mode": mode, "content": content, "created_at": now}

    def list_memories(self, mode: str, limit: int | None = None) -> list[dict[str, Any]]:
        self._check_mode(mode)
        sql = "SELECT id, mode, content, created_at FROM memories WHERE mode = ? ORDER BY id DESC"
        params: tuple = (mode,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (mode, limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, mode: str, memory_id: int) -> bool:
        self._check_mode(mode)
        with self._tx() as db:
            cur = db.execute("DELETE FROM memories WHERE mode = ? AND id = ?", (mode, memory_id))
        return cur.rowcount > 0
