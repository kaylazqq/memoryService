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
    public_ids = [item.message_id for item in result.recalled_messages]
    assert "old-anchor" in public_ids
    assert len(public_ids) == len(set(public_ids))
    assert set(public_ids) == recalled_ids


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
    assert result.recalled_messages == []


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


def test_generic_question_words_do_not_recall_unrelated_history(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="old-schedule", content="我今晚有什么事情")
    _add(store, seq_id="old-color", content="我喜欢什么颜色")
    _add(store, seq_id="old-generic-task", content="请帮忙做个表格")
    _add(store, seq_id="recent-project", content="大家注意我们要做电子屏项目")
    _add(store, seq_id="recent-question", content="当前市面 top 3 的电子屏厂商是哪几个")
    _add(
        store,
        seq_id="recent-answer",
        content="三家厂商是三星电子、LG Display 和京东方",
    )
    _add(
        store,
        seq_id="current",
        content="这三家电子屏厂商在市场占有率上有什么区别，帮忙做个表格",
    )

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="这三家电子屏厂商在市场占有率上有什么区别，帮忙做个表格",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )

    assert [item.message_id for item in result.recent_window.messages] == [
        "recent-project",
        "recent-question",
        "recent-answer",
    ]
    assert result.recalled_message_spans == []
    assert result.diagnostics["message_retrieval_rejected_candidate_count"] >= 0


def test_combined_generic_helper_phrase_produces_no_search_terms() -> None:
    assert extract_search_terms("请帮忙做个表格") == []


def test_agent_routing_mention_does_not_become_a_recall_term() -> None:
    assert "myhermes" not in extract_search_terms(
        "@myhermes End-to-end check E2E-V2-20260716-1248"
    )


def test_mention_only_similarity_does_not_recall_old_agent_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="old-agent", content="myhermes answered an unrelated request")
    for index in range(4):
        _add(store, seq_id=f"recent-{index}", content=f"ordinary message {index}")
    _add(
        store,
        seq_id="current",
        content="@myhermes End-to-end check E2E-V2-20260716-1248",
    )

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="@myhermes End-to-end check E2E-V2-20260716-1248",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )

    assert result.recalled_message_spans == []


def test_low_information_substring_does_not_remove_disagreement() -> None:
    terms = extract_search_terms("我不同意这个方案")
    assert "不同意" in terms


def test_specific_electronic_display_history_is_still_recalled(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(
        store,
        seq_id="old-market-share",
        content="电子屏厂商市场占有率资料：三星第一，京东方第二，LG Display第三",
    )
    for index in range(6):
        _add(store, seq_id=f"recent-{index}", content=f"普通群聊消息 {index}")
    _add(
        store,
        seq_id="current",
        content="这三家电子屏厂商在市场占有率上有什么区别，帮忙做个表格",
    )

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="这三家电子屏厂商在市场占有率上有什么区别，帮忙做个表格",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )

    recalled_ids = {
        item.message_id
        for span in result.recalled_message_spans
        for item in span.messages
    }
    assert "old-market-share" in recalled_ids


def test_numeric_identifier_exact_match_is_recalled(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="old-port", content="蓝区服务监听端口是 9000")
    for index in range(6):
        _add(store, seq_id=f"recent-{index}", content=f"普通群聊消息 {index}")
    _add(store, seq_id="current", content="9000")

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="9000",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )

    recalled_ids = {
        item.message_id
        for span in result.recalled_message_spans
        for item in span.messages
    }
    assert "old-port" in recalled_ids


def test_disagreement_history_is_recalled(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "messages.sqlite3")
    _add(store, seq_id="old-disagreement", content="我不同意这个部署方案")
    for index in range(6):
        _add(store, seq_id=f"recent-{index}", content=f"普通群聊消息 {index}")
    _add(store, seq_id="current", content="他为什么不同意这个部署方案")

    result = retrieve_message_context(
        store,
        channel_id="channel-1",
        current_message_id="current",
        current_content="他为什么不同意这个部署方案",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )

    recalled_ids = {
        item.message_id
        for span in result.recalled_message_spans
        for item in span.messages
    }
    assert "old-disagreement" in recalled_ids
