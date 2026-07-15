import json
import sqlite3
from pathlib import Path

from memory_service.message_retrieval import MessageRetrievalPolicy, retrieve_message_context
from memory_service.message_search import extract_search_terms
from memory_service.session_store import SessionStore


def _add(
    store: SessionStore,
    *,
    seq_id: str,
    content: str,
    thread_id: str | None = None,
) -> None:
    store.upsert_message(
        channel_id="channel-1",
        team_id="team-1",
        session_id="session-1",
        message_id=seq_id,
        actor_id="user-1",
        assistant_id="agent-1",
        role="user",
        content=content,
        message_time="2026-07-15T10:00:00+08:00",
        meta=json.dumps({"author_name": "Alice"}),
        author_name="Alice",
        thread_id=thread_id,
        root_message_id=thread_id,
    )


def test_channel_fallback_returns_contiguous_window_and_historical_span(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="old-before", content="unrelated setup")
    _add(store, seq_id="old-anchor", content="deployment target uses blue zone and port 9000")
    _add(store, seq_id="old-after", content="health check endpoint is slash health")
    for index in range(5):
        _add(store, seq_id=f"recent-{index}", content=f"ordinary recent chat {index}")
    _add(store, seq_id="current", content="deploy the blue zone service on port 9000")

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="deploy the blue zone service on port 9000",
        policy=MessageRetrievalPolicy(
            recent_message_limit=3,
            recent_token_budget=200,
            recalled_span_limit=2,
            recalled_token_budget=400,
        ),
    )

    assert result.recent_window.scope_type == "channel_timeline"
    assert [item.message_id for item in result.recent_window.messages] == [
        "recent-2",
        "recent-3",
        "recent-4",
    ]
    recalled_ids = {
        item.message_id
        for span in result.recalled_message_spans
        for item in span.messages
    }
    assert "old-anchor" in recalled_ids
    assert "current" not in recalled_ids
    assert recalled_ids.isdisjoint({"recent-2", "recent-3", "recent-4"})


def test_explicit_thread_scope_does_not_recall_other_thread(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="thread-a-root", content="database migration plan", thread_id="thread-a")
    _add(store, seq_id="thread-b-root", content="database migration rollback", thread_id="thread-b")
    _add(store, seq_id="thread-a-recent", content="please continue", thread_id="thread-a")
    _add(store, seq_id="current", content="continue database migration", thread_id="thread-a")

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="continue database migration",
        thread_id="thread-a",
        policy=MessageRetrievalPolicy(recent_message_limit=1),
    )

    all_ids = {
        item.message_id
        for span in result.recalled_message_spans
        for item in span.messages
    }
    assert result.recent_window.scope_type == "thread"
    assert "thread-a-root" in all_ids
    assert "thread-b-root" not in all_ids


def test_empty_or_stopword_query_keeps_recent_window_without_recall(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="history", content="historical fact")
    _add(store, seq_id="current", content="please")

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="please",
    )

    assert [item.message_id for item in result.recent_window.messages] == ["history"]
    assert result.recalled_message_spans == []


def test_existing_database_messages_are_backfilled_into_fts(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE channel_messages (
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
        conn.execute(
            """
            INSERT INTO channel_messages (
                channel_id, team_id, session_id, message_id, actor_id, role,
                content, message_time, meta, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "channel-1",
                "team-1",
                "session-1",
                "legacy-message",
                "user-1",
                "user",
                "legacy database migration plan",
                "now",
                "{}",
                "now",
                "now",
            ),
        )

    store = SessionStore(db_path)
    hits = store.search_messages(
        channel_id="channel-1",
        terms=["database", "migration"],
        before_seq=None,
        exclude_message_ids=set(),
        thread_id=None,
        limit=5,
    )

    assert store.fts_available is True
    assert [item[0].message_id for item in hits] == ["legacy-message"]


def test_fts_failure_degrades_to_recent_window(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="history", content="database migration plan")
    _add(store, seq_id="current", content="continue database migration")

    def fail_search(**_kwargs):
        raise sqlite3.DatabaseError("damaged fts index")

    monkeypatch.setattr(store, "search_messages", fail_search)
    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="continue database migration",
    )

    assert [item.message_id for item in result.recent_window.messages] == ["history"]
    assert result.recalled_message_spans == []
    assert result.diagnostics["message_retrieval_error"] == (
        "fts_search_failed: damaged fts index"
    )


def test_long_chinese_query_keeps_terms_from_late_clauses() -> None:
    terms = extract_search_terms(
        "不用再问我背景，直接基于昨天群里的排查过程写事故复盘，"
        "包含时间线、影响面、根因和action items。"
    )

    assert any("事故" in term or "复盘" in term for term in terms)
    assert any("时间" in term or "根因" in term for term in terms)
