import time
import threading
import uuid
from concurrent.futures import Executor, Future
from pathlib import Path

from memory_service.models import (
    AddMessagesRequest,
    ContextRequest,
    IncomingMessage,
    SessionCreateRequest,
)
from memory_service.service import MemoryDomainService
from memory_service.session_store import SessionStore
from memory_service.space_resolver import SpaceResolver


class FakeClient:
    def __init__(self) -> None:
        self.search_payloads: list[dict[str, str]] = []
        self.list_payloads: list[dict[str, str]] = []
        self.added: list[dict[str, str]] = []
        self.created: list[dict[str, str]] = []
        self.recent_calls = 0

    def create_session(self, **kwargs):
        self.created.append(kwargs)
        return {"id": kwargs["session_id"]}

    def add_message(self, **kwargs):
        self.added.append(kwargs)
        return {"ok": True}

    def get_recent_messages(self, *, space_id: str, session_id: str, limit: int):
        self.recent_calls += 1
        return {
            "messages": [
                {
                    "id": "m1",
                    "seq": 1,
                    "actor_id": "user_pm_001",
                    "assistant_id": "zhangqinqin-hermes",
                    "message_time": "2026-07-10T10:00:00+08:00",
                    "parts": [{"type": "text", "text": "候选名字包括小畅"}],
                    "meta": {"team_id": "team-1", "channel_id": "channel-1"},
                }
            ]
        }

    def search_memories(self, *, space_id: str, query: str, session_id: str):
        self.search_payloads.append(
            {"space_id": space_id, "query": query, "session_id": session_id}
        )
        return {
            "records": [
                {
                    "score": 0.9,
                    "record": {
                        "strategy_type": "semantic",
                        "content": "小畅、智搭、畅搭都是产品候选名",
                        "actor_id": "user-1",
                        "assistant_id": "agent-2",
                        "created_at": "2026-07-10T10:00:00+08:00",
                    }
                }
            ]
        }

    def list_session_memories(self, *, space_id: str, session_id: str, max_items: int = 300):
        self.list_payloads.append(
            {"space_id": space_id, "session_id": session_id, "max_items": str(max_items)}
        )
        return {
            "items": [
                {
                    "strategy_type": "summary",
                    "content": "投票网站需要支持投票主题、选项、截止时间、统计票数和排行榜",
                },
                {
                    "strategy_type": "episodic",
                    "content": "agent-doc 已整理投票需求列表，agent-frontend 需要实现灵叽问卷",
                },
                {
                    "strategy_type": "semantic",
                    "content": "完全无关的记忆",
                },
            ],
            "total": 3,
        }


class FlakyAddClient(FakeClient):
    def __init__(self, *, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.attempts = 0

    def add_message(self, **kwargs):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise RuntimeError("temporary AgentArts failure")
        return super().add_message(**kwargs)


class ParallelReadClient(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._all_started = threading.Event()
        self.started_reads: list[str] = []

    def _mark_started(self, name: str) -> None:
        with self._lock:
            self.started_reads.append(name)
            if len(self.started_reads) == 2:
                self._all_started.set()
        assert self._all_started.wait(1), f"{name} did not run in parallel"

    def get_recent_messages(self, *, space_id: str, session_id: str, limit: int):
        raise AssertionError("context should read recent messages from local cache")

    def search_memories(self, *, space_id: str, query: str, session_id: str):
        self._mark_started("search")
        return super().search_memories(
            space_id=space_id,
            query=query,
            session_id=session_id,
        )

    def list_session_memories(self, *, space_id: str, session_id: str, max_items: int = 300):
        self._mark_started("list")
        return super().list_session_memories(
            space_id=space_id,
            session_id=session_id,
            max_items=max_items,
        )


class FailingListMemoryClient(FakeClient):
    def list_session_memories(self, *, space_id: str, session_id: str, max_items: int = 300):
        raise RuntimeError("list memories unavailable")


class SlowMemoryReadClient(FakeClient):
    def search_memories(self, *, space_id: str, query: str, session_id: str):
        time.sleep(0.25)
        return super().search_memories(space_id=space_id, query=query, session_id=session_id)

    def list_session_memories(self, *, space_id: str, session_id: str, max_items: int = 300):
        time.sleep(0.25)
        return super().list_session_memories(
            space_id=space_id,
            session_id=session_id,
            max_items=max_items,
        )


class UnsupportedSessionIdClient(FakeClient):
    def create_session(self, **kwargs):
        self.created.append(kwargs)
        if kwargs.get("session_id"):
            raise RuntimeError("not match input filed ['id']")
        return {"id": "agentarts-session-generated"}


class ManualExecutor(Executor):
    def __init__(self) -> None:
        self.submitted: list[tuple] = []

    def submit(self, fn, /, *args, **kwargs):
        future: Future = Future()
        self.submitted.append((future, fn, args, kwargs))
        return future

    def run_next(self) -> None:
        future, fn, args, kwargs = self.submitted.pop(0)
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)


def _service(fake: FakeClient, db_path: Path) -> MemoryDomainService:
    return MemoryDomainService(
        client=fake,  # type: ignore[arg-type]
        space_resolver=SpaceResolver(
            mock_space_management=True,
            mock_space_prefix="space-{team_id}",
        ),
        session_store=SessionStore(db_path),
        default_assistant_id="zhangqinqin-hermes",
        add_message_retry_interval_ms=1,
    )


def _wait_until(predicate, *, timeout_seconds: float = 1.0) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def _assert_uuid(value: str) -> None:
    assert str(uuid.UUID(value)) == value


def _add_local_message(
    service: MemoryDomainService,
    fake: FakeClient,
    *,
    channel_id: str = "channel-1",
    team_id: str = "team-1",
    message_id: str = "post-local",
    content: str = "local recent message",
) -> None:
    service.add_messages(
        AddMessagesRequest(
            channel_id=channel_id,
            team_id=team_id,
            messages=[
                IncomingMessage(
                    message_id=message_id,
                    actor_id="user-1",
                    assistant_id="agent-2",
                    content=content,
                )
            ],
        )
    )
    _wait_until(lambda: bool(fake.added))


def test_add_messages_returns_before_session_creation(tmp_path: Path) -> None:
    fake = FakeClient()
    executor = ManualExecutor()
    service = MemoryDomainService(
        client=fake,  # type: ignore[arg-type]
        space_resolver=SpaceResolver(
            mock_space_management=True,
            mock_space_prefix="space-{team_id}",
        ),
        session_store=SessionStore(tmp_path / "session.sqlite3"),
        default_assistant_id="zhangqinqin-hermes",
        add_message_retry_interval_ms=1,
        add_message_executor=executor,
    )

    result = service.add_messages(
        AddMessagesRequest(
            channel_id="channel-async",
            team_id="team-1",
            messages=[
                IncomingMessage(
                    message_id="post-async",
                    actor_id="user-1",
                    content="hello",
                )
            ],
        )
    )

    _assert_uuid(result.session_id)
    assert result.session_status == "pending"
    assert result.agentarts_results[0]["queued"] is True
    assert fake.created == []
    assert fake.added == []

    executor.run_next()
    assert fake.created[0]["session_id"] == result.session_id
    assert fake.added[0]["session_id"] == result.session_id


def test_create_session_falls_back_when_agentarts_rejects_custom_id(tmp_path: Path) -> None:
    fake = UnsupportedSessionIdClient()
    service = _service(fake, tmp_path / "session.sqlite3")

    result = service.create_session(
        SessionCreateRequest(
            channel_id="channel-no-custom-id",
            team_id="team-1",
            actor_id="user-1",
            assistant_id="agent-frontend",
        )
    )

    assert result.session_id == "agentarts-session-generated"
    assert result.session_status == "ready"
    assert len(fake.created) == 2
    _assert_uuid(fake.created[0]["session_id"])
    assert "session_id" not in fake.created[1]


def test_add_messages_reuses_ready_generated_session(tmp_path: Path) -> None:
    fake = FakeClient()
    executor = ManualExecutor()
    service = MemoryDomainService(
        client=fake,  # type: ignore[arg-type]
        space_resolver=SpaceResolver(
            mock_space_management=True,
            mock_space_prefix="space-{team_id}",
        ),
        session_store=SessionStore(tmp_path / "session.sqlite3"),
        default_assistant_id="zhangqinqin-hermes",
        add_message_retry_interval_ms=1,
        add_message_executor=executor,
    )

    first = service.add_messages(
        AddMessagesRequest(
            channel_id="channel-shared",
            team_id="team-1",
            messages=[
                IncomingMessage(
                    message_id="post-1",
                    actor_id="user-1",
                    content="hello",
                )
            ],
        )
    )
    second = service.add_messages(
        AddMessagesRequest(
            channel_id="channel-shared",
            team_id="team-1",
            messages=[
                IncomingMessage(
                    message_id="post-2",
                    actor_id="user-1",
                    content="again",
                )
            ],
        )
    )

    assert first.session_id == second.session_id
    executor.run_next()
    executor.run_next()

    assert len(fake.created) == 1
    assert [item["idempotency_key"] for item in fake.added] == ["post-1", "post-2"]


def test_add_messages_preserves_actor_assistant_and_space_ids(tmp_path: Path) -> None:
    fake = FakeClient()
    service = _service(fake, tmp_path / "session.sqlite3")

    result = service.add_messages(
        AddMessagesRequest(
            channel_id="channel-1",
            team_id="team-1",
            messages=[
                IncomingMessage(
                    message_id="post-1",
                    actor_id="user-1",
                    assistant_id="agent-2",
                    content="hello",
                )
            ],
        )
    )

    assert result.team_id == "team-1"
    assert result.space_id == "space-team-1"
    _assert_uuid(result.session_id)
    assert result.session_status == "pending"
    assert result.accepted == 1
    assert result.agentarts_results == [
        {
            "queued": True,
            "message_id": "post-1",
            "max_retries": 5,
            "retry_interval_ms": 1,
        }
    ]

    _wait_until(lambda: bool(fake.added))
    assert fake.created == [
        {
            "space_id": "space-team-1",
            "session_id": result.session_id,
            "actor_id": "user-1",
            "assistant_id": "agent-2",
            "meta": {
                "channel_id": "channel-1",
                "team_id": "team-1",
                "session_id_mode": "uuid:v4",
            },
        }
    ]
    assert fake.added[0]["space_id"] == "space-team-1"
    assert fake.added[0]["session_id"] == result.session_id
    assert fake.added[0]["actor_id"] == "user-1"
    assert fake.added[0]["assistant_id"] == "agent-2"
    assert fake.added[0]["idempotency_key"] == "post-1"


def test_add_messages_retries_background_agentarts_failures(tmp_path: Path) -> None:
    fake = FlakyAddClient(failures=2)
    service = _service(fake, tmp_path / "session.sqlite3")

    result = service.add_messages(
        AddMessagesRequest(
            channel_id="channel-1",
            team_id="team-1",
            messages=[
                IncomingMessage(
                    message_id="post-retry",
                    actor_id="user-1",
                    content="hello",
                )
            ],
        )
    )

    assert result.agentarts_results[0]["queued"] is True
    _wait_until(lambda: len(fake.added) == 1)
    assert fake.attempts == 3
    assert fake.added[0]["idempotency_key"] == "post-retry"


def test_context_response_does_not_dump_message_ids(tmp_path: Path) -> None:
    fake = FakeClient()
    service = _service(fake, tmp_path / "session.sqlite3")
    _add_local_message(
        service,
        fake,
        message_id="history-message",
        content="history should not expose message ids",
    )

    response = service.get_context(
        ContextRequest(
            channel_id="channel-1",
            team_id="team-1",
            user_id="user_frontend_003",
            content="build vote page",
            message_id="vote-current",
        )
    )

    payload = response.model_dump()

    assert payload["schema_version"] == "3"
    assert "context" not in payload
    assert "recent_messages" not in payload
    assert "current_message" not in payload
    assert "diagnostics" not in payload
    assert "recalled_message_spans" not in payload
    assert "recalled_messages" in payload
    assert "vote-current" not in {
        item["message_id"] for item in payload["recent_window"]["messages"]
    }
    assert fake.recent_calls == 0


def test_context_excludes_current_message_and_reports_provider_sources(tmp_path: Path) -> None:
    fake = FakeClient()
    service = _service(fake, tmp_path / "session.sqlite3")
    service.add_messages(
        AddMessagesRequest(
            channel_id="channel-current",
            team_id="team-1",
            messages=[
                IncomingMessage(
                    message_id="post-current",
                    actor_id="user-1",
                    author_name="Alice",
                    assistant_id="agent-2",
                    agent_name="MyHermes",
                    content="请记住我喜欢蓝色",
                )
            ],
        )
    )
    _wait_until(lambda: bool(fake.added))

    response = service.get_context(
        ContextRequest(
            channel_id="channel-current",
            team_id="team-1",
            user_id="user-1",
            user_name="Alice",
            assistant_id="agent-2",
            message_id="post-current",
            content="请记住我喜欢蓝色",
        )
    )

    assert response.schema_version == "3"
    assert response.recent_window.messages == []
    assert "diagnostics" not in response.model_dump()


def test_get_context_loads_remote_memory_sources_in_parallel(tmp_path: Path) -> None:
    fake = ParallelReadClient()
    service = _service(fake, tmp_path / "session.sqlite3")
    _add_local_message(service, fake, channel_id="channel-parallel")

    service.get_context(
        ContextRequest(
            channel_id="channel-parallel",
            team_id="team-1",
            user_id="user_frontend_003",
            content="build vote page",
            message_id="vote-current",
        )
    )

    assert sorted(fake.started_reads) == ["list", "search"]
    assert fake.recent_calls == 0


def test_get_context_keeps_local_short_term_when_agentarts_reads_timeout(tmp_path: Path) -> None:
    fake = SlowMemoryReadClient()
    service = MemoryDomainService(
        client=fake,  # type: ignore[arg-type]
        space_resolver=SpaceResolver(
            mock_space_management=True,
            mock_space_prefix="space-{team_id}",
        ),
        session_store=SessionStore(tmp_path / "session.sqlite3"),
        default_assistant_id="zhangqinqin-hermes",
        add_message_retry_interval_ms=1,
        context_read_timeout_seconds=0.05,
    )
    _add_local_message(service, fake, channel_id="channel-timeout")

    started = time.monotonic()
    response = service.get_context(
        ContextRequest(
            channel_id="channel-timeout",
            team_id="team-1",
            user_id="user-1",
            content="recall local history",
            message_id="current-timeout",
        )
    )
    elapsed = time.monotonic() - started

    assert elapsed < 0.2
    assert response.recent_window.messages
    assert all(not values for values in response.memories.values())
    assert "diagnostics" not in response.model_dump()


def test_get_context_degrades_when_optional_memory_list_fails(tmp_path: Path) -> None:
    fake = FailingListMemoryClient()
    service = _service(fake, tmp_path / "session.sqlite3")
    _add_local_message(service, fake, channel_id="channel-partial-context")

    response = service.get_context(
        ContextRequest(
            channel_id="channel-partial-context",
            team_id="team-1",
            user_id="user_frontend_003",
            content="build vote page",
            message_id="vote-current",
        )
    )

    assert response.recent_window.messages
    assert response.memories["semantic"]
    assert "diagnostics" not in response.model_dump()
    assert fake.recent_calls == 0


def test_get_context_uses_search_and_session_list_recall(tmp_path: Path) -> None:
    fake = FakeClient()
    service = _service(fake, tmp_path / "session.sqlite3")
    instruction = "帮忙做一个名叫灵叽问卷的投票网站"
    channel_id = "7514206f4d4957da8c56096dcee95f15"
    _add_local_message(
        service,
        fake,
        channel_id=channel_id,
        message_id="vote-history",
        content="vote site recent local context",
    )

    response = service.get_context(
        ContextRequest(
            channel_id=channel_id,
            team_id="team-1",
            user_id="user_frontend_003",
            content=instruction,
            message_id="vote-current",
        )
    )

    _assert_uuid(response.session_id)
    assert fake.search_payloads == [
        {
            "space_id": "space-team-1",
            "query": instruction,
            "session_id": response.session_id,
        }
    ]
    assert fake.list_payloads == [
        {
            "space_id": "space-team-1",
            "session_id": response.session_id,
            "max_items": "300",
        }
    ]
    assert [item.content for item in response.memories["semantic"]] == [
        "小畅、智搭、畅搭都是产品候选名"
    ]
    assert [item.content for item in response.memories["summary"]] == [
        "投票网站需要支持投票主题、选项、截止时间、统计票数和排行榜"
    ]
    assert [item.content for item in response.memories["episodic"]] == [
        "agent-doc 已整理投票需求列表，agent-frontend 需要实现灵叽问卷"
    ]
    semantic = response.memories["semantic"][0]
    assert semantic.channel_id == channel_id
    assert semantic.team_id == "team-1"
    assert semantic.author_id == "user-1"
    assert semantic.author == "user-1"
    assert semantic.agent_id == "agent-2"
    assert semantic.agent == "agent-2"
    assert semantic.time == "2026-07-10T10:00:00+08:00"
    assert semantic.time_source == "memory_created_at"
    assert response.recent_window.messages
    assert fake.recent_calls == 0
