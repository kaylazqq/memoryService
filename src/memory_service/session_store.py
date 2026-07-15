from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .message_search import build_fts_query, build_search_document


@dataclass(frozen=True)
class SessionMapping:
    channel_id: str
    team_id: str
    space_id: str
    session_id: str
    actor_id: str | None
    assistant_id: str | None
    status: str = "ready"
    last_error: str | None = None


@dataclass(frozen=True)
class TeamSpaceMapping:
    team_id: str
    space_id: str


@dataclass(frozen=True)
class RecentMessage:
    seq: int
    channel_id: str
    team_id: str
    session_id: str
    message_id: str
    actor_id: str
    assistant_id: str | None
    role: str
    content: str
    message_time: str
    meta: str
    author_name: str | None = None
    thread_id: str | None = None
    root_message_id: str | None = None


class SessionStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts_available = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @property
    def fts_available(self) -> bool:
        return self._fts_available

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS channel_sessions (
                    channel_id TEXT PRIMARY KEY,
                    team_id TEXT,
                    space_id TEXT,
                    session_id TEXT NOT NULL,
                    actor_id TEXT,
                    assistant_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._ensure_column(conn, "channel_sessions", "team_id", "TEXT")
            self._ensure_column(conn, "channel_sessions", "space_id", "TEXT")
            self._ensure_column(
                conn,
                "channel_sessions",
                "status",
                "TEXT NOT NULL DEFAULT 'ready'",
            )
            self._ensure_column(conn, "channel_sessions", "last_error", "TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS team_spaces (
                    team_id TEXT PRIMARY KEY,
                    space_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS channel_messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id TEXT NOT NULL,
                    team_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    assistant_id TEXT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    message_time TEXT NOT NULL,
                    meta TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(channel_id, message_id)
                )
                """
            )
            self._ensure_column(conn, "channel_messages", "author_name", "TEXT")
            self._ensure_column(conn, "channel_messages", "thread_id", "TEXT")
            self._ensure_column(conn, "channel_messages", "root_message_id", "TEXT")
            self._ensure_column(conn, "channel_messages", "search_terms", "TEXT")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_channel_messages_recent
                ON channel_messages(channel_id, seq)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_channel_messages_thread_recent
                ON channel_messages(channel_id, thread_id, seq)
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS channel_messages_fts
                    USING fts5(search_terms, content)
                    """
                )
                self._backfill_message_search(conn)
                self._fts_available = True
            except sqlite3.OperationalError:
                self._fts_available = False

    def _backfill_message_search(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            """
            SELECT messages.seq, messages.content
            FROM channel_messages AS messages
            LEFT JOIN channel_messages_fts AS fts ON fts.rowid = messages.seq
            WHERE fts.rowid IS NULL OR messages.search_terms IS NULL
            """
        ).fetchall()
        for seq, content in rows:
            search_terms = build_search_document(content)
            conn.execute(
                "UPDATE channel_messages SET search_terms = ? WHERE seq = ?",
                (search_terms, seq),
            )
            conn.execute(
                "INSERT OR REPLACE INTO channel_messages_fts(rowid, search_terms, content) VALUES (?, ?, ?)",
                (seq, search_terms, content),
            )

    def _ensure_column(
        self,
        conn: sqlite3.Connection,
        table_name: str,
        column_name: str,
        column_type: str,
    ) -> None:
        columns = {
            row[1]
            for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        if column_name not in columns:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")

    def get(self, channel_id: str) -> SessionMapping | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT channel_id, COALESCE(team_id, ''), COALESCE(space_id, ''),
                       session_id, actor_id, assistant_id,
                       COALESCE(status, 'ready'), last_error
                FROM channel_sessions
                WHERE channel_id = ?
                """,
                (channel_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionMapping(
            channel_id=row[0],
            team_id=row[1],
            space_id=row[2],
            session_id=row[3],
            actor_id=row[4],
            assistant_id=row[5],
            status=row[6],
            last_error=row[7],
        )

    def upsert(
        self,
        channel_id: str,
        team_id: str,
        space_id: str,
        session_id: str,
        actor_id: str | None = None,
        assistant_id: str | None = None,
        status: str = "ready",
        last_error: str | None = None,
    ) -> SessionMapping:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO channel_sessions (
                    channel_id, team_id, space_id, session_id,
                    actor_id, assistant_id, status, last_error, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    team_id = excluded.team_id,
                    space_id = excluded.space_id,
                    session_id = excluded.session_id,
                    actor_id = COALESCE(excluded.actor_id, channel_sessions.actor_id),
                    assistant_id = COALESCE(excluded.assistant_id, channel_sessions.assistant_id),
                    status = excluded.status,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (
                    channel_id,
                    team_id,
                    space_id,
                    session_id,
                    actor_id,
                    assistant_id,
                    status,
                    last_error,
                    now,
                    now,
                ),
            )
        return SessionMapping(
            channel_id,
            team_id,
            space_id,
            session_id,
            actor_id,
            assistant_id,
            status,
            last_error,
        )

    def ensure_pending(
        self,
        channel_id: str,
        team_id: str,
        space_id: str,
        session_id: str,
        actor_id: str | None = None,
        assistant_id: str | None = None,
    ) -> SessionMapping:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO channel_sessions (
                    channel_id, team_id, space_id, session_id,
                    actor_id, assistant_id, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    team_id = COALESCE(NULLIF(channel_sessions.team_id, ''), excluded.team_id),
                    space_id = COALESCE(NULLIF(channel_sessions.space_id, ''), excluded.space_id),
                    session_id = COALESCE(
                        NULLIF(channel_sessions.session_id, ''),
                        excluded.session_id
                    ),
                    actor_id = COALESCE(channel_sessions.actor_id, excluded.actor_id),
                    assistant_id = COALESCE(channel_sessions.assistant_id, excluded.assistant_id),
                    updated_at = excluded.updated_at
                """,
                (channel_id, team_id, space_id, session_id, actor_id, assistant_id, now, now),
            )
        existing = self.get(channel_id)
        if existing is None:
            raise RuntimeError(f"failed to create pending session mapping for {channel_id}")
        return existing

    def try_mark_creating(self, channel_id: str) -> SessionMapping | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE channel_sessions
                SET status = 'creating',
                    last_error = NULL,
                    updated_at = ?
                WHERE channel_id = ?
                  AND status IN ('pending', 'failed')
                """,
                (now, channel_id),
            )
            if cursor.rowcount != 1:
                return None
            row = conn.execute(
                """
                SELECT channel_id, COALESCE(team_id, ''), COALESCE(space_id, ''),
                       session_id, actor_id, assistant_id,
                       COALESCE(status, 'ready'), last_error
                FROM channel_sessions
                WHERE channel_id = ?
                """,
                (channel_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionMapping(
            channel_id=row[0],
            team_id=row[1],
            space_id=row[2],
            session_id=row[3],
            actor_id=row[4],
            assistant_id=row[5],
            status=row[6],
            last_error=row[7],
        )

    def mark_ready(self, channel_id: str, session_id: str | None = None) -> SessionMapping | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            if session_id:
                conn.execute(
                    """
                    UPDATE channel_sessions
                    SET status = 'ready',
                        session_id = ?,
                        last_error = NULL,
                        updated_at = ?
                    WHERE channel_id = ?
                    """,
                    (session_id, now, channel_id),
                )
                conn.execute(
                    """
                    UPDATE channel_messages
                    SET session_id = ?,
                        updated_at = ?
                    WHERE channel_id = ?
                    """,
                    (session_id, now, channel_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE channel_sessions
                    SET status = 'ready',
                        last_error = NULL,
                        updated_at = ?
                    WHERE channel_id = ?
                    """,
                    (now, channel_id),
                )
        return self.get(channel_id)

    def mark_failed(self, channel_id: str, error: str) -> SessionMapping | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE channel_sessions
                SET status = 'failed',
                    last_error = ?,
                    updated_at = ?
                WHERE channel_id = ?
                """,
                (error, now, channel_id),
            )
        return self.get(channel_id)

    def get_team_space(self, team_id: str) -> TeamSpaceMapping | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT team_id, space_id
                FROM team_spaces
                WHERE team_id = ?
                """,
                (team_id,),
            ).fetchone()
        if row is None:
            return None
        return TeamSpaceMapping(team_id=row[0], space_id=row[1])

    def upsert_team_space(self, team_id: str, space_id: str) -> TeamSpaceMapping:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO team_spaces (team_id, space_id, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(team_id) DO UPDATE SET
                    space_id = excluded.space_id,
                    updated_at = excluded.updated_at
                """,
                (team_id, space_id, now, now),
            )
        return TeamSpaceMapping(team_id=team_id, space_id=space_id)

    def upsert_message(
        self,
        *,
        channel_id: str,
        team_id: str,
        session_id: str,
        message_id: str,
        actor_id: str,
        assistant_id: str | None,
        role: str,
        content: str,
        message_time: str,
        meta: str,
        author_name: str | None = None,
        thread_id: str | None = None,
        root_message_id: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        search_terms = build_search_document(content)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO channel_messages (
                    channel_id, team_id, session_id, message_id,
                    actor_id, assistant_id, role, content,
                    message_time, meta, author_name, thread_id,
                    root_message_id, search_terms, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id, message_id) DO UPDATE SET
                    team_id = excluded.team_id,
                    session_id = excluded.session_id,
                    actor_id = excluded.actor_id,
                    assistant_id = excluded.assistant_id,
                    role = excluded.role,
                    content = excluded.content,
                    message_time = excluded.message_time,
                    meta = excluded.meta,
                    author_name = excluded.author_name,
                    thread_id = excluded.thread_id,
                    root_message_id = excluded.root_message_id,
                    search_terms = excluded.search_terms,
                    updated_at = excluded.updated_at
                """,
                (
                    channel_id,
                    team_id,
                    session_id,
                    message_id,
                    actor_id,
                    assistant_id,
                    role,
                    content,
                    message_time,
                    meta,
                    author_name,
                    thread_id,
                    root_message_id,
                    search_terms,
                    now,
                    now,
                ),
            )
            if self._fts_available:
                row = conn.execute(
                    "SELECT seq FROM channel_messages WHERE channel_id = ? AND message_id = ?",
                    (channel_id, message_id),
                ).fetchone()
                if row:
                    conn.execute("DELETE FROM channel_messages_fts WHERE rowid = ?", (row[0],))
                    conn.execute(
                        "INSERT INTO channel_messages_fts(rowid, search_terms, content) VALUES (?, ?, ?)",
                        (row[0], search_terms, content),
                    )

    def message_by_id(self, channel_id: str, message_id: str) -> RecentMessage | None:
        with self._connect() as conn:
            row = conn.execute(
                f"{self._message_select()} WHERE channel_id = ? AND message_id = ?",
                (channel_id, message_id),
            ).fetchone()
        return self._to_recent_message(row) if row else None

    def message_window(
        self,
        *,
        channel_id: str,
        before_seq: int | None,
        exclude_message_id: str | None,
        thread_id: str | None,
        limit: int,
    ) -> list[RecentMessage]:
        filters = ["channel_id = ?"]
        params: list[Any] = [channel_id]
        if before_seq is not None:
            filters.append("seq < ?")
            params.append(before_seq)
        if exclude_message_id:
            filters.append("message_id <> ?")
            params.append(exclude_message_id)
        self._append_thread_filter(filters, params, thread_id)
        params.append(max(int(limit), 1))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM (
                    {self._message_select()}
                    WHERE {' AND '.join(filters)}
                    ORDER BY seq DESC
                    LIMIT ?
                )
                ORDER BY seq ASC
                """,
                params,
            ).fetchall()
        return [self._to_recent_message(row) for row in rows]

    def search_messages(
        self,
        *,
        channel_id: str,
        terms: list[str],
        before_seq: int | None,
        exclude_message_ids: set[str],
        thread_id: str | None,
        limit: int,
    ) -> list[tuple[RecentMessage, float, list[str]]]:
        if not self._fts_available or not terms:
            return []
        filters = ["messages.channel_id = ?"]
        params: list[Any] = [build_fts_query(terms), channel_id]
        if before_seq is not None:
            filters.append("messages.seq < ?")
            params.append(before_seq)
        if thread_id:
            filters.append(
                "(messages.thread_id = ? OR messages.root_message_id = ? OR messages.message_id = ?)"
            )
            params.extend((thread_id, thread_id, thread_id))
        if exclude_message_ids:
            placeholders = ",".join("?" for _ in exclude_message_ids)
            filters.append(f"messages.message_id NOT IN ({placeholders})")
            params.extend(sorted(exclude_message_ids))
        params.append(max(int(limit), 1))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT messages.seq, messages.channel_id, messages.team_id,
                       messages.session_id, messages.message_id, messages.actor_id,
                       messages.assistant_id, messages.role, messages.content,
                       messages.message_time, messages.meta, messages.author_name,
                       messages.thread_id, messages.root_message_id,
                       bm25(channel_messages_fts) AS fts_rank
                FROM channel_messages_fts
                JOIN channel_messages AS messages
                  ON messages.seq = channel_messages_fts.rowid
                WHERE channel_messages_fts MATCH ? AND {' AND '.join(filters)}
                ORDER BY fts_rank ASC, messages.seq DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        results: list[tuple[RecentMessage, float, list[str]]] = []
        for row in rows:
            message = self._to_recent_message(row[:14])
            message_terms = set(build_search_document(message.content).split())
            matched = [term for term in terms if term in message_terms]
            results.append((message, float(row[14]), matched[:12]))
        return results

    def message_neighbors(
        self,
        *,
        channel_id: str,
        anchor_seq: int,
        thread_id: str | None,
        before: int,
        after: int,
    ) -> list[RecentMessage]:
        filters = ["channel_id = ?"]
        params: list[Any] = [channel_id]
        self._append_thread_filter(filters, params, thread_id)
        where = " AND ".join(filters)
        with self._connect() as conn:
            prior = conn.execute(
                f"{self._message_select()} WHERE {where} AND seq < ? ORDER BY seq DESC LIMIT ?",
                (*params, anchor_seq, max(int(before), 0)),
            ).fetchall()
            anchor = conn.execute(
                f"{self._message_select()} WHERE {where} AND seq = ?",
                (*params, anchor_seq),
            ).fetchall()
            following = conn.execute(
                f"{self._message_select()} WHERE {where} AND seq > ? ORDER BY seq ASC LIMIT ?",
                (*params, anchor_seq, max(int(after), 0)),
            ).fetchall()
        rows = list(reversed(prior)) + anchor + following
        return [self._to_recent_message(row) for row in rows]

    @staticmethod
    def _append_thread_filter(filters: list[str], params: list[Any], thread_id: str | None) -> None:
        if thread_id:
            filters.append("(thread_id = ? OR root_message_id = ? OR message_id = ?)")
            params.extend((thread_id, thread_id, thread_id))

    @staticmethod
    def _message_select() -> str:
        return (
            "SELECT seq, channel_id, team_id, session_id, message_id, actor_id, "
            "assistant_id, role, content, message_time, meta, author_name, "
            "thread_id, root_message_id FROM channel_messages"
        )

    @staticmethod
    def _to_recent_message(row: tuple[Any, ...]) -> RecentMessage:
        return RecentMessage(
            seq=row[0],
            channel_id=row[1],
            team_id=row[2],
            session_id=row[3],
            message_id=row[4],
            actor_id=row[5],
            assistant_id=row[6],
            role=row[7],
            content=row[8],
            message_time=row[9],
            meta=row[10],
            author_name=row[11],
            thread_id=row[12],
            root_message_id=row[13],
        )

    def recent_messages(self, channel_id: str, limit: int) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq, channel_id, team_id, session_id, message_id,
                       actor_id, assistant_id, role, content, message_time, meta
                FROM (
                    SELECT seq, channel_id, team_id, session_id, message_id,
                           actor_id, assistant_id, role, content, message_time, meta
                    FROM channel_messages
                    WHERE channel_id = ?
                    ORDER BY seq DESC
                    LIMIT ?
                )
                ORDER BY seq ASC
                """,
                (channel_id, max(int(limit), 1)),
            ).fetchall()
            total_row = conn.execute(
                "SELECT COUNT(*) FROM channel_messages WHERE channel_id = ?",
                (channel_id,),
            ).fetchone()
        items = [
            {
                "id": row[4],
                "seq": row[0],
                "actor_id": row[5],
                "assistant_id": row[6],
                "role": row[7],
                "parts": [{"type": "text", "text": row[8]}],
                "message_time": row[9],
                "meta": row[10],
            }
            for row in rows
        ]
        total = int(total_row[0]) if total_row else len(items)
        return {"items": items, "total": total, "limit": limit, "offset": max(total - limit, 0)}
