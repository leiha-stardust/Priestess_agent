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
CREATE TABLE IF NOT EXISTS memories(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    source_session_id TEXT,
    source_message_id INTEGER,
    importance REAL DEFAULT 0.5,
    embedding BLOB,
    valid_from TEXT,
    valid_to TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT,
    deleted_at TEXT
);
CREATE TABLE IF NOT EXISTS session_summaries(
    session_id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    upto_message_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS knowledge_docs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_key TEXT UNIQUE,
    title TEXT,
    source TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS knowledge_chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL,
    ord INTEGER NOT NULL,
    heading TEXT,
    text TEXT NOT NULL,
    embedding BLOB,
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
    def add_message(self, session_id: str, msg: Message) -> int:
        with self._lock:
            cur = self._con.execute(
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
            return int(cur.lastrowid)

    def list_messages(self, session_id: str, after_id: int | None = None) -> list[Message]:
        sql = (
            "SELECT id, role, content, tool_calls_json, tool_call_id FROM messages"
            " WHERE session_id=?"
        )
        args: list = [session_id]
        if after_id:
            sql += " AND id > ?"
            args.append(after_id)
        sql += " ORDER BY id"
        rows = self._con.execute(sql, args).fetchall()
        out: list[Message] = []
        for r in rows:
            out.append(
                Message(
                    role=r["role"],
                    content=r["content"] or "",
                    tool_calls=json.loads(r["tool_calls_json"]) if r["tool_calls_json"] else None,
                    tool_call_id=r["tool_call_id"],
                    id=r["id"],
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

    # ---------- memories ----------
    @staticmethod
    def _row_to_memory(r) -> dict:
        return {
            "id": r["id"],
            "kind": r["kind"],
            "content": r["content"],
            "source_session_id": r["source_session_id"],
            "source_message_id": r["source_message_id"],
            "importance": r["importance"],
            "embedding": r["embedding"],
            "valid_from": r["valid_from"],
            "valid_to": r["valid_to"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "deleted_at": r["deleted_at"],
        }

    def add_memory(
        self,
        *,
        kind: str,
        content: str,
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        importance: float = 0.5,
        embedding: bytes | None = None,
    ) -> int:
        now = _now()
        with self._lock:
            cur = self._con.execute(
                "INSERT INTO memories(kind, content, source_session_id, source_message_id,"
                " importance, embedding, valid_from, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    kind,
                    content,
                    source_session_id,
                    source_message_id,
                    float(importance),
                    embedding,
                    now,
                    now,
                ),
            )
            self._con.commit()
            return int(cur.lastrowid)

    def list_memories(
        self,
        kind: str | None = None,
        include_closed: bool = False,
        include_deleted: bool = False,
    ) -> list[dict]:
        sql = "SELECT * FROM memories WHERE 1=1"
        args: list = []
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        if not include_closed:
            sql += " AND valid_to IS NULL"
        if not include_deleted:
            sql += " AND deleted_at IS NULL"
        sql += " ORDER BY id"
        rows = self._con.execute(sql, args).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memory(self, memory_id: int) -> dict | None:
        r = self._con.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return self._row_to_memory(r) if r else None

    def close_memory(self, memory_id: int) -> bool:
        now = _now()
        with self._lock:
            cur = self._con.execute(
                "UPDATE memories SET valid_to=?, updated_at=? WHERE id=? AND valid_to IS NULL",
                (now, now, memory_id),
            )
            self._con.commit()
            return cur.rowcount > 0

    def delete_memory(self, memory_id: int) -> bool:
        now = _now()
        with self._lock:
            cur = self._con.execute(
                "UPDATE memories SET deleted_at=?, updated_at=? WHERE id=? AND deleted_at IS NULL",
                (now, now, memory_id),
            )
            self._con.commit()
            return cur.rowcount > 0

    # ---------- session summaries ----------
    def get_summary(self, session_id: str) -> tuple[str, int | None]:
        r = self._con.execute(
            "SELECT content, upto_message_id FROM session_summaries WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if not r:
            return "", None
        return r["content"] or "", r["upto_message_id"]

    def set_summary(self, session_id: str, content: str, upto_message_id: int | None) -> None:
        now = _now()
        with self._lock:
            self._con.execute(
                "INSERT INTO session_summaries(session_id, content, upto_message_id, created_at, updated_at)"
                " VALUES (?,?,?,?,?)"
                " ON CONFLICT(session_id) DO UPDATE SET content=excluded.content,"
                " upto_message_id=excluded.upto_message_id, updated_at=excluded.updated_at",
                (session_id, content, upto_message_id, now, now),
            )
            self._con.commit()

    # ---------- knowledge base (RAG) ----------
    def upsert_knowledge_doc(self, doc_key: str, title: str, source: str | None = None) -> int:
        now = _now()
        with self._lock:
            row = self._con.execute("SELECT id FROM knowledge_docs WHERE doc_key=?", (doc_key,)).fetchone()
            if row:
                doc_id = int(row["id"])
                self._con.execute(
                    "UPDATE knowledge_docs SET title=?, source=?, updated_at=? WHERE id=?",
                    (title, source, now, doc_id),
                )
                self._con.execute("DELETE FROM knowledge_chunks WHERE doc_id=?", (doc_id,))
            else:
                cur = self._con.execute(
                    "INSERT INTO knowledge_docs(doc_key, title, source, created_at, updated_at) VALUES (?,?,?,?,?)",
                    (doc_key, title, source, now, now),
                )
                doc_id = int(cur.lastrowid)
            self._con.commit()
            return doc_id

    def add_knowledge_chunk(
        self, doc_id: int, ord_: int, heading: str, text: str, embedding: bytes | None = None
    ) -> int:
        with self._lock:
            cur = self._con.execute(
                "INSERT INTO knowledge_chunks(doc_id, ord, heading, text, embedding, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (doc_id, ord_, heading, text, embedding, _now()),
            )
            self._con.commit()
            return int(cur.lastrowid)

    def list_knowledge_docs(self) -> list[dict]:
        rows = self._con.execute(
            "SELECT id, doc_key, title, source, created_at, updated_at FROM knowledge_docs ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    def list_knowledge_chunks(self, doc_id: int | None = None) -> list[dict]:
        sql = (
            "SELECT c.id, c.doc_id, c.ord, c.heading, c.text, c.embedding, d.title, d.doc_key"
            " FROM knowledge_chunks c JOIN knowledge_docs d ON d.id = c.doc_id"
        )
        args: list = []
        if doc_id is not None:
            sql += " WHERE c.doc_id=?"
            args.append(doc_id)
        sql += " ORDER BY c.doc_id, c.ord"
        return [dict(r) for r in self._con.execute(sql, args).fetchall()]

    def clear_knowledge(self) -> None:
        with self._lock:
            self._con.execute("DELETE FROM knowledge_chunks")
            self._con.execute("DELETE FROM knowledge_docs")
            self._con.commit()

    def knowledge_stats(self) -> dict:
        docs = self._con.execute("SELECT COUNT(*) AS n FROM knowledge_docs").fetchone()["n"]
        chunks = self._con.execute("SELECT COUNT(*) AS n FROM knowledge_chunks").fetchone()["n"]
        return {"docs": int(docs), "chunks": int(chunks)}

