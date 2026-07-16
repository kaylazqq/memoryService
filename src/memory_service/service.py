from __future__ import annotations

import logging
import json
import time
import uuid
from concurrent.futures import Executor, Future, ThreadPoolExecutor, wait
from typing import Any

from .agentarts_client import AgentArtsMemoryClient
from .context_builder import current_time_iso, merge_memory_payloads, normalize_memory_items
from .message_retrieval import retrieve_message_context
from .message_search import strip_routing_mentions
from .models import (
    AddMessagesRequest,
    AddMessagesResponse,
    ContextRequest,
    ContextResponse,
    SessionCreateRequest,
    SessionCreateResponse,
)
from .session_store import SessionStore
from .space_resolver import SpaceResolver

logger = logging.getLogger(__name__)


def generate_session_id() -> str:
    return str(uuid.uuid4())


class MemoryDomainService:
    def __init__(
        self,
        *,
        client: AgentArtsMemoryClient,
        space_resolver: SpaceResolver,
        session_store: SessionStore,
        default_assistant_id: str,
        auto_create_session: bool = True,
        add_message_retry_count: int = 5,
        add_message_retry_interval_ms: int = 200,
        add_message_executor: Executor | None = None,
        add_message_async_workers: int = 4,
        context_read_executor: Executor | None = None,
        context_read_workers: int = 3,
        context_read_timeout_seconds: float = 7.0,
    ) -> None:
        self._client = client
        self._space_resolver = space_resolver
        self._store = session_store
        self._default_assistant_id = default_assistant_id
        self._auto_create_session = auto_create_session
        self._add_message_retry_count = max(int(add_message_retry_count), 0)
        self._add_message_retry_interval_seconds = max(
            int(add_message_retry_interval_ms),
            0,
        ) / 1000
        self._add_message_executor = add_message_executor or ThreadPoolExecutor(
            max_workers=max(int(add_message_async_workers), 1),
            thread_name_prefix="agentarts-add-message",
        )
        self._context_read_executor = context_read_executor or ThreadPoolExecutor(
            max_workers=max(int(context_read_workers), 3),
            thread_name_prefix="agentarts-context-read",
        )
        self._context_read_timeout_seconds = max(
            float(context_read_timeout_seconds),
            0.1,
        )

    def create_session(self, request: SessionCreateRequest) -> SessionCreateResponse:
        team_id = self._resolve_team_id(request.team_id, request.channel_id)
        space_id = self._resolve_space_id(team_id)
        existing = self._store.get(request.channel_id)
        if existing and request.session is None:
            return SessionCreateResponse(
                channel_id=request.channel_id,
                team_id=existing.team_id or team_id,
                space_id=existing.space_id or space_id,
                session_id=existing.session_id,
                created=False,
                session_status=existing.status,
            )

        if request.session:
            session_id = request.session
        else:
            session_id = generate_session_id()
            session_id = self._create_agentarts_session(
                space_id=space_id,
                desired_session_id=session_id,
                actor_id=request.actor_id,
                assistant_id=request.assistant_id or self._default_assistant_id,
                meta={
                    "channel_id": request.channel_id,
                    "team_id": request.team_id,
                    **request.meta,
                },
            )

        self._store.upsert(
            request.channel_id,
            team_id,
            space_id,
            session_id,
            actor_id=request.actor_id,
            assistant_id=request.assistant_id or self._default_assistant_id,
            status="ready",
        )
        return SessionCreateResponse(
            channel_id=request.channel_id,
            team_id=team_id,
            space_id=space_id,
            session_id=session_id,
            created=True,
            session_status="ready",
        )

    def add_messages(self, request: AddMessagesRequest) -> AddMessagesResponse:
        resolved = self._resolve_session(
            channel_id=request.channel_id,
            team_id=request.team_id,
            session_id=request.session,
            actor_id=request.messages[0].actor_id if request.messages else None,
            assistant_id=(
                request.messages[0].assistant_id
                if request.messages and request.messages[0].assistant_id
                else self._default_assistant_id
            ),
        )
        team_id = resolved.team_id
        space_id = resolved.space_id
        session_id = resolved.session_id
        results: list[dict[str, Any]] = []
        for index, message in enumerate(request.messages):
            message_id = message.message_id or f"{request.channel_id}-{index + 1}"
            meta = {
                "message_id": message_id,
                "channel_id": request.channel_id,
                "team_id": message.team_id or request.team_id,
                "author_id": message.actor_id,
                "author_name": message.author_name or message.actor_id,
                "assistant_id": message.assistant_id or self._default_assistant_id,
                "agent_name": message.agent_name
                or message.assistant_id
                or self._default_assistant_id,
                "thread_id": message.thread_id,
                "root_message_id": message.root_message_id,
                **message.meta,
            }
            if message.timestamp:
                meta["timestamp"] = message.timestamp.isoformat()
            self._store.upsert_message(
                channel_id=request.channel_id,
                team_id=team_id,
                session_id=session_id,
                message_id=message_id,
                actor_id=message.actor_id,
                assistant_id=message.assistant_id or self._default_assistant_id,
                role=message.role,
                content=message.content,
                message_time=_message_time_text(message.timestamp),
                meta=json.dumps(meta, ensure_ascii=False),
                author_name=message.author_name or message.actor_id,
                thread_id=message.thread_id,
                root_message_id=message.root_message_id,
            )
            kwargs = {
                "space_id": space_id,
                "session_id": session_id,
                "role": message.role,
                "content": message.content,
                "actor_id": message.actor_id,
                "assistant_id": message.assistant_id or self._default_assistant_id,
                "meta": meta,
                "timestamp": _timestamp_millis(message.timestamp),
                "idempotency_key": message_id,
                "force_extract": request.force_extract,
            }
            self._add_message_executor.submit(
                self._add_message_with_retry,
                kwargs,
                request.channel_id,
                resolved,
                message_id,
            )
            results.append(
                {
                    "queued": True,
                    "message_id": message_id,
                    "max_retries": self._add_message_retry_count,
                    "retry_interval_ms": int(self._add_message_retry_interval_seconds * 1000),
                }
            )
        return AddMessagesResponse(
            channel_id=request.channel_id,
            team_id=team_id,
            space_id=space_id,
            session_id=session_id,
            session_status=resolved.status,
            accepted=len(request.messages),
            agentarts_results=results,
        )

    def _add_message_with_retry(
        self,
        kwargs: dict[str, Any],
        channel_id: str,
        session,
        message_id: str,
    ) -> None:
        max_attempts = self._add_message_retry_count + 1
        for attempt in range(1, max_attempts + 1):
            try:
                self._ensure_session_ready(session)
                self._client.add_message(**kwargs)
                if attempt > 1:
                    logger.info(
                        "agentarts add_message succeeded after retry "
                        "channel=%s message_id=%s attempt=%d",
                        channel_id,
                        message_id,
                        attempt,
                    )
                return
            except Exception:
                if attempt >= max_attempts:
                    logger.exception(
                        "agentarts add_message failed after retries "
                        "channel=%s message_id=%s attempts=%d",
                        channel_id,
                        message_id,
                        attempt,
                    )
                    return
                logger.warning(
                    "agentarts add_message failed; retrying "
                    "channel=%s message_id=%s attempt=%d/%d",
                    channel_id,
                    message_id,
                    attempt,
                    max_attempts,
                    exc_info=True,
                )
                if self._add_message_retry_interval_seconds > 0:
                    time.sleep(self._add_message_retry_interval_seconds)

    def get_context(self, request: ContextRequest) -> ContextResponse:
        resolved = self._resolve_session(
            channel_id=request.channel_id,
            team_id=request.team_id,
            session_id=request.session,
            actor_id=request.user_id,
            assistant_id=request.assistant_id or self._default_assistant_id,
        )
        team_id = resolved.team_id
        space_id = resolved.space_id
        session_id = resolved.session_id
        resolved = self._ensure_session_ready(resolved)

        source_recent_limit = request.recent_limit + (
            1
            if request.exclude_current_from_recent and request.message_id
            else 0
        )
        memory_query = strip_routing_mentions(request.content)
        raw_messages, raw_memories, listed_memories = self._load_context_sources(
            channel_id=request.channel_id,
            space_id=space_id,
            session_id=session_id,
            query=memory_query or "__no_retrieval_terms__",
            recent_limit=source_recent_limit,
        )
        if request.exclude_current_from_recent and request.message_id:
            raw_messages = _exclude_message(raw_messages, request.message_id)
        message_retrieval = retrieve_message_context(
            self._store,
            channel_id=request.channel_id,
            current_content=request.content,
            current_message_id=request.message_id,
            thread_id=request.thread_id,
            root_message_id=request.root_message_id,
        )
        raw_memories = merge_memory_payloads(
            searched=raw_memories,
            listed=listed_memories,
            query=memory_query,
            raw_messages=raw_messages,
            relevance_messages=[
                message.content
                for message in message_retrieval.recent_window.messages
            ],
        )
        memories = normalize_memory_items(
            raw_memories,
            channel_id=request.channel_id,
            team_id=team_id,
            raw_messages=raw_messages,
        )
        diagnostics = dict(raw_memories.get("diagnostics") or {})
        diagnostics.update(message_retrieval.diagnostics)
        long_term_errors = sorted(
            key
            for key in ("search_memories_error", "list_memories_error")
            if diagnostics.get(key)
        )
        diagnostics.update(
            {
                "memory_provider": "memoryservice",
                "short_term_provider": "memoryservice",
                "short_term_store": "local_message_cache",
                "long_term_provider": "agentarts",
                "long_term_status": "degraded" if long_term_errors else "ok",
                "long_term_errors": long_term_errors,
            }
        )
        logger.info(
            "context retrieval channel=%s session=%s memories=%d recent=%d recalled=%d "
            "long_term_status=%s long_term_errors=%s elapsed_ms=%s",
            request.channel_id,
            session_id,
            sum(len(values) for values in memories.values()),
            message_retrieval.recent_window.message_count,
            len(message_retrieval.recalled_message_spans),
            diagnostics["long_term_status"],
            diagnostics["long_term_errors"],
            diagnostics.get("message_retrieval_elapsed_ms"),
        )

        if request.commit_new_message:
            current_message_id = request.message_id or (
                f"{request.channel_id}-context-{uuid.uuid4()}"
            )
            commit_meta = {
                "message_id": current_message_id,
                "channel_id": request.channel_id,
                "team_id": team_id,
                "author_id": request.user_id,
                "author_name": request.user_name or request.user_id,
                "assistant_id": request.assistant_id or self._default_assistant_id,
                "timestamp": request.timestamp.isoformat() if request.timestamp else None,
                "thread_id": request.thread_id,
                "root_message_id": request.root_message_id,
            }
            self._store.upsert_message(
                channel_id=request.channel_id,
                team_id=team_id,
                session_id=session_id,
                message_id=current_message_id,
                actor_id=request.user_id,
                assistant_id=request.assistant_id or self._default_assistant_id,
                role="user",
                content=request.content,
                message_time=_message_time_text(request.timestamp),
                meta=json.dumps(commit_meta, ensure_ascii=False),
                author_name=request.user_name or request.user_id,
                thread_id=request.thread_id,
                root_message_id=request.root_message_id,
            )
            self._client.add_message(
                space_id=space_id,
                session_id=session_id,
                role="user",
                content=request.content,
                actor_id=request.user_id,
                assistant_id=request.assistant_id or self._default_assistant_id,
                meta=commit_meta,
                timestamp=_timestamp_millis(request.timestamp),
                idempotency_key=current_message_id,
            )

        return ContextResponse(
            channel_id=request.channel_id,
            team_id=team_id,
            session_id=session_id,
            memories=memories,
            recent_window=message_retrieval.recent_window,
            recalled_message_spans=message_retrieval.recalled_message_spans,
        )

    def _load_context_sources(
        self,
        *,
        channel_id: str,
        space_id: str,
        session_id: str,
        query: str,
        recent_limit: int,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        raw_messages = self._store.recent_messages(
            channel_id=channel_id,
            limit=recent_limit,
        )
        search_future = self._context_read_executor.submit(
            self._client.search_memories,
            space_id=space_id,
            query=query,
            session_id=session_id,
        )
        list_future = self._context_read_executor.submit(
            self._client.list_session_memories,
            space_id=space_id,
            session_id=session_id,
        )
        done, pending = wait(
            (search_future, list_future),
            timeout=self._context_read_timeout_seconds,
        )
        for future in pending:
            future.cancel()
        return (
            raw_messages,
            _context_source_result(
                search_future,
                "search_memories",
                {"results": []},
                timed_out=search_future not in done,
                timeout_seconds=self._context_read_timeout_seconds,
            ),
            _context_source_result(
                list_future,
                "list_memories",
                {"items": []},
                timed_out=list_future not in done,
                timeout_seconds=self._context_read_timeout_seconds,
            ),
        )

    def _resolve_session(
        self,
        *,
        channel_id: str,
        team_id: str | None,
        session_id: str | None,
        actor_id: str | None,
        assistant_id: str | None,
    ):
        existing = self._store.get(channel_id)
        resolved_team_id = self._resolve_team_id(
            team_id or (existing.team_id if existing else None),
            channel_id,
        )
        space_id = self._resolve_space_id(resolved_team_id)
        if session_id:
            return self._store.upsert(
                channel_id,
                resolved_team_id,
                space_id,
                session_id,
                actor_id=actor_id,
                assistant_id=assistant_id,
                status="ready",
            )
        if existing and existing.session_id:
            if not existing.team_id or not existing.space_id:
                return self._store.upsert(
                    channel_id,
                    resolved_team_id,
                    space_id,
                    existing.session_id,
                    actor_id=actor_id,
                    assistant_id=assistant_id,
                    status=existing.status,
                    last_error=existing.last_error,
                )
            return existing
        if not self._auto_create_session:
            raise RuntimeError(f"No AgentArts session mapped for channel_id={channel_id}")
        return self._store.ensure_pending(
            channel_id,
            resolved_team_id,
            space_id,
            generate_session_id(),
            actor_id=actor_id,
            assistant_id=assistant_id,
        )

    def _ensure_session_ready(self, session):
        if session.status == "ready":
            return session

        creator = self._store.try_mark_creating(session.channel_id)
        if creator is not None:
            try:
                created_session_id = self._create_agentarts_session(
                    space_id=creator.space_id,
                    actor_id=creator.actor_id,
                    desired_session_id=creator.session_id,
                    assistant_id=creator.assistant_id or self._default_assistant_id,
                    meta={
                        "channel_id": creator.channel_id,
                        "team_id": creator.team_id,
                        "session_id_mode": "uuid:v4",
                    },
                )
                ready = self._store.mark_ready(creator.channel_id, created_session_id)
                if ready is None:
                    raise RuntimeError(f"session mapping disappeared for {creator.channel_id}")
                return ready
            except Exception as exc:
                if _looks_like_existing_session_error(exc):
                    ready = self._store.mark_ready(creator.channel_id)
                    if ready is None:
                        raise RuntimeError(
                            f"session mapping disappeared for {creator.channel_id}"
                        ) from exc
                    return ready
                self._store.mark_failed(creator.channel_id, str(exc))
                raise

        deadline = time.time() + 30
        while time.time() < deadline:
            current = self._store.get(session.channel_id)
            if current is None:
                raise RuntimeError(f"session mapping disappeared for {session.channel_id}")
            if current.status == "ready":
                return current
            if current.status == "failed":
                raise RuntimeError(
                    f"AgentArts session creation failed for channel_id={session.channel_id}: "
                    f"{current.last_error or 'unknown error'}"
                )
            time.sleep(0.05)
        raise RuntimeError(
            f"Timed out waiting for AgentArts session for channel_id={session.channel_id}"
        )

    def _create_agentarts_session(
        self,
        *,
        space_id: str,
        desired_session_id: str,
        actor_id: str | None,
        assistant_id: str,
        meta: dict[str, Any],
    ) -> str:
        try:
            result = self._client.create_session(
                space_id=space_id,
                session_id=desired_session_id,
                actor_id=actor_id,
                assistant_id=assistant_id,
                meta=meta,
            )
        except Exception as exc:
            if _looks_like_existing_session_error(exc):
                return desired_session_id
            if not _looks_like_unsupported_session_id_error(exc):
                raise
            logger.warning(
                "AgentArts create_session rejected client supplied session id; "
                "falling back to server-generated session id",
                exc_info=True,
            )
            result = self._client.create_session(
                space_id=space_id,
                actor_id=actor_id,
                assistant_id=assistant_id,
                meta={**meta, "desired_session_id": desired_session_id},
            )

        returned_session_id = str(result.get("id") or result.get("session_id") or "")
        if not returned_session_id:
            raise RuntimeError(f"AgentArts create session response missing id: {result}")
        return returned_session_id

    def _resolve_team_id(self, team_id: str | None, channel_id: str) -> str:
        if team_id:
            return team_id
        existing = self._store.get(channel_id)
        if existing and existing.team_id:
            return existing.team_id
        raise RuntimeError("team_id is required when channel has no existing session mapping")

    def _resolve_space_id(self, team_id: str) -> str:
        existing = self._store.get_team_space(team_id)
        if existing:
            return existing.space_id
        result = self._space_resolver.create_space(team_id=team_id)
        space_id = str(result.get("id") or result.get("space_id"))
        if not space_id:
            raise RuntimeError(f"AgentArts create space response missing id: {result}")
        self._store.upsert_team_space(team_id, space_id)
        return space_id


def _timestamp_millis(value) -> int | None:
    if value is None:
        return None
    return int(value.timestamp() * 1000)


def _message_time_text(value) -> str:
    if value is None:
        return current_time_iso()
    return str(_timestamp_millis(value))


def _context_source_result(
    future: Future,
    source_name: str,
    fallback: dict[str, Any],
    *,
    timed_out: bool = False,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    if timed_out:
        timeout_text = f" after {timeout_seconds:g}s" if timeout_seconds is not None else ""
        logger.warning("context source %s timed out%s; using fallback", source_name, timeout_text)
        return {
            **fallback,
            "diagnostics": {
                f"{source_name}_error": f"timeout{timeout_text}",
            },
        }
    try:
        return future.result()
    except Exception as exc:
        logger.warning("context source %s failed; using fallback", source_name, exc_info=True)
        return {
            **fallback,
            "diagnostics": {
                f"{source_name}_error": str(exc),
            },
        }


def _exclude_message(payload: dict[str, Any], message_id: str) -> dict[str, Any]:
    """Remove the current turn from recent history while preserving diagnostics."""

    filtered = dict(payload)
    for key in ("items", "messages", "data", "results"):
        items = filtered.get(key)
        if not isinstance(items, list):
            continue
        filtered[key] = [
            item
            for item in items
            if not isinstance(item, dict)
            or str(item.get("id") or item.get("message_id") or "") != message_id
        ]
        break
    return filtered


def _looks_like_existing_session_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "already" in text
        and "exist" in text
        or "duplicate" in text
        or "conflict" in text
    )


def _looks_like_unsupported_session_id_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "not match input" in text and "['id']" in text
