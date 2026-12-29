from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.schemas import Message

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
    id TEXT PRIMARY KEY,
    character_id TEXT,
    title TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    tool_calls_json TEXT,
    tool_call_id TEXT,
    tokens INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    step INTEGER,
    kind TEXT NOT NULL,
    payload_json TEXT,
    latency_ms REAL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: str = "data/preserver.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(db_path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.executescript(SCHEMA)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    # ---------- sessions ----------
    def create_session(self, title: str | None = None, character_id: str = "preserver") -> str:
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            self._con.execute(
                "INSERT INTO sessions(id, character_id, title, created_at) VALUES (?,?,?,?)",
                (sid, character_id, title, _now()),
            )
            self._con.commit()
        return sid

    def session_exists(self, sid: str) -> bool:
        row = self._con.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone()
        return row is not None

    # ---------- messages ----------
    def add_message(self, session_id: str, msg: Message) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO messages(session_id, role, content, tool_calls_json, tool_call_id, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (
                    session_id,
                    msg.role,
                    msg.content,
                    json.dumps(msg.tool_calls, ensure_ascii=False) if msg.tool_calls else None,
                    msg.tool_call_id,
                    _now(),
                ),
            )
            self._con.commit()

    def list_messages(self, session_id: str) -> list[Message]:
        rows = self._con.execute(
            "SELECT role, content, tool_calls_json, tool_call_id FROM messages"
            " WHERE session_id=? ORDER BY id",
            (session_id,),
        ).fetchall()
        out: list[Message] = []
        for r in rows:
            out.append(
                Message(
                    role=r["role"],
                    content=r["content"] or "",
                    tool_calls=json.loads(r["tool_calls_json"]) if r["tool_calls_json"] else None,
                    tool_call_id=r["tool_call_id"],
                )
            )
        return out

    # ---------- traces ----------
    def add_trace(
        self,
        session_id: str,
        step: int,
        kind: str,
        payload: dict,
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO traces(session_id, step, kind, payload_json, latency_ms, tokens_in, tokens_out, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    step,
                    kind,
                    json.dumps(payload, ensure_ascii=False, default=str),
                    latency_ms,
                    tokens_in,
                    tokens_out,
                    _now(),
                ),
            )
            self._con.commit()

    def list_traces(self, session_id: str) -> list[dict]:
        rows = self._con.execute(
            "SELECT step, kind, payload_json, latency_ms, tokens_in, tokens_out FROM traces"
            " WHERE session_id=? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [
            {
                "step": r["step"],
                "kind": r["kind"],
                "payload": json.loads(r["payload_json"]) if r["payload_json"] else {},
                "latency_ms": r["latency_ms"],
                "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"],
            }
            for r in rows
        ]

    # ---------- notes ----------
    def add_note(self, text: str) -> dict:
        with self._lock:
            cur = self._con.execute("INSERT INTO notes(text, created_at) VALUES (?,?)", (text, _now()))
            self._con.commit()
            return {"id": cur.lastrowid, "text": text}

    def list_notes(self) -> list[dict]:
        rows = self._con.execute("SELECT id, text, created_at FROM notes ORDER BY id").fetchall()
        return [{"id": r["id"], "text": r["text"], "created_at": r["created_at"]} for r in rows]

    def delete_note(self, note_id: int) -> bool:
        with self._lock:
            cur = self._con.execute("DELETE FROM notes WHERE id=?", (note_id,))
            self._con.commit()
            return cur.rowcount > 0
