from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from typing import Any

import requests

from .call_logger import CallLogger


class AgentArtsMemoryError(RuntimeError):
    pass


class AgentArtsMemoryClient:
    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        timeout_seconds: float = 30.0,
        http: requests.Session | None = None,
        logger: CallLogger | None = None,
    ) -> None:
        if not api_key:
            raise AgentArtsMemoryError(
                "HUAWEICLOUD_SDK_MEMORY_API_KEY is required for AgentArts Memory calls"
            )
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._http = http
        self._thread_local = threading.local()
        self._logger = logger

    def _http_client(self):
        if self._http is not None:
            return self._http
        client = getattr(self._thread_local, "http", None)
        if client is None:
            client = requests.Session()
            self._thread_local.http = client
        return client

    def create_session(
        self,
        *,
        space_id: str,
        actor_id: str | None = None,
        assistant_id: str | None = None,
        session_id: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"meta": dict(meta or {})}
        if session_id:
            payload["id"] = session_id
        if actor_id:
            payload["actor_id"] = actor_id
        if assistant_id:
            payload["assistant_id"] = assistant_id
        return self._request(
            "POST",
            f"/v1/core/spaces/{space_id}/sessions",
            operation="create_session",
            json=payload,
        )

    def add_message(
        self,
        *,
        space_id: str,
        session_id: str,
        role: str,
        content: str,
        actor_id: str,
        assistant_id: str | None,
        meta: Mapping[str, Any] | None = None,
        timestamp: int | None = None,
        idempotency_key: str | None = None,
        force_extract: bool = False,
    ) -> dict[str, Any]:
        message: dict[str, Any] = {
            "role": role,
            "parts": [{"type": "text", "text": content}],
            "actor_id": actor_id,
        }
        if assistant_id:
            message["assistant_id"] = assistant_id
        if meta:
            # AgentArts data plane accepts message meta as a JSON string.
            message["meta"] = json.dumps(dict(meta), ensure_ascii=False)

        payload: dict[str, Any] = {
            "messages": [message],
            "is_force_extract": force_extract,
        }
        if timestamp:
            payload["timestamp"] = timestamp
        if idempotency_key:
            payload["idempotency_key"] = idempotency_key

        return self._request(
            "POST",
            f"/v1/core/spaces/{space_id}/sessions/{session_id}/messages",
            operation="add_messages",
            json=payload,
        )

    def list_messages(
        self,
        *,
        space_id: str,
        session_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v1/core/spaces/{space_id}/sessions/{session_id}/messages",
            operation="list_messages",
            params={"limit": limit, "offset": offset},
        )

    def get_recent_messages(
        self,
        *,
        space_id: str,
        session_id: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        first_page = self.list_messages(
            space_id=space_id,
            session_id=session_id,
            limit=1,
            offset=0,
        )
        total = _extract_total(first_page)
        if total is not None:
            start = max(total - limit, 0)
            return self._list_messages_window(
                space_id=space_id,
                session_id=session_id,
                limit=limit,
                offset=start,
                total=total,
            )

        items: list[Any] = []
        offset = 0
        page_size = min(limit, 20)
        while len(items) < limit:
            page = self.list_messages(
                space_id=space_id,
                session_id=session_id,
                limit=page_size,
                offset=offset,
            )
            page_items = _extract_message_items(page)
            if not page_items:
                break
            items.extend(page_items)
            if len(page_items) < page_size:
                break
            offset += page_size
        return {"items": items[-limit:], "total": len(items), "limit": limit, "offset": 0}

    def _list_messages_window(
        self,
        *,
        space_id: str,
        session_id: str,
        limit: int,
        offset: int,
        total: int,
    ) -> dict[str, Any]:
        items: list[Any] = []
        remaining = limit
        current_offset = offset
        while remaining > 0 and current_offset < total:
            page_limit = min(remaining, 20)
            page = self.list_messages(
                space_id=space_id,
                session_id=session_id,
                limit=page_limit,
                offset=current_offset,
            )
            page_items = _extract_message_items(page)
            items.extend(page_items)
            if len(page_items) < page_limit:
                break
            current_offset += page_limit
            remaining -= page_limit
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    def search_memories(self, *, space_id: str, query: str, session_id: str) -> dict[str, Any]:
        # Product requirement: search payload only contains query and session.
        payload = {"query": query, "session_id": session_id}
        return self._request(
            "POST",
            f"/v1/core/spaces/{space_id}/memories/search",
            operation="search_memories",
            json=payload,
        )

    def list_memories(
        self,
        *,
        space_id: str,
        session_id: str,
        limit: int = 100,
        offset: int = 0,
        strategy_type: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "session_id": session_id,
            "limit": min(max(limit, 1), 20),
            "offset": max(offset, 0),
            "sort_by": "updated_at",
            "sort_order": "desc",
        }
        if strategy_type:
            params["strategy_type"] = strategy_type
        return self._request(
            "GET",
            f"/v1/core/spaces/{space_id}/memories",
            operation="list_memories",
            params=params,
        )

    def list_session_memories(
        self,
        *,
        space_id: str,
        session_id: str,
        max_items: int = 300,
    ) -> dict[str, Any]:
        items: list[Any] = []
        total: int | None = None
        offset = 0
        page_size = 20
        while len(items) < max_items:
            page = self.list_memories(
                space_id=space_id,
                session_id=session_id,
                limit=min(page_size, max_items - len(items)),
                offset=offset,
            )
            page_items = _extract_memory_items(page)
            items.extend(page_items)
            total = _extract_total(page)
            if not page_items or len(page_items) < page_size:
                break
            offset += len(page_items)
            if total is not None and offset >= total:
                break
        return {
            "items": items[:max_items],
            "total": total if total is not None else len(items),
            "limit": max_items,
            "offset": 0,
        }

    def _request(self, method: str, path: str, *, operation: str, **kwargs: Any) -> dict[str, Any]:
        started = time.perf_counter()
        headers = kwargs.pop("headers", {})
        headers.update(
            {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
        )
        request_log = {
            "method": method,
            "url": f"{self._endpoint}{path}",
            "headers": headers,
            "json": kwargs.get("json"),
            "params": kwargs.get("params"),
        }
        response_log: dict[str, Any] | None = None
        try:
            response = self._http_client().request(
                method,
                f"{self._endpoint}{path}",
                headers=headers,
                timeout=self._timeout,
                **kwargs,
            )
            if response.status_code == 204:
                data: dict[str, Any] = {}
            elif response.status_code not in (200, 201):
                try:
                    detail = response.json()
                except ValueError:
                    detail = response.text
                if response.status_code == 409 and "Duplicate idempotency key" in str(detail):
                    data = {"duplicate": True, "detail": detail}
                else:
                    response_log = {"status_code": response.status_code, "body": detail}
                    raise AgentArtsMemoryError(
                        f"AgentArts Memory request failed: {response.status_code} {detail}"
                    )
            else:
                try:
                    parsed = response.json()
                except ValueError as exc:
                    raise AgentArtsMemoryError(
                        "AgentArts Memory returned non-JSON response"
                    ) from exc
                data = parsed if isinstance(parsed, dict) else {"data": parsed}
            response_log = {"status_code": response.status_code, "body": data}
            self._log(operation, request_log, response_log, latency_ms=_elapsed_ms(started))
            return data
        except Exception as exc:
            if response_log is None:
                response_log = {"error": str(exc)}
            else:
                response_log = {**response_log, "error": str(exc)}
            self._log(
                operation,
                request_log,
                response_log,
                "error",
                latency_ms=_elapsed_ms(started),
            )
            raise

    def _log(
        self,
        operation: str,
        request: dict[str, Any],
        response: dict[str, Any],
        status: str = "ok",
        latency_ms: float | None = None,
    ) -> None:
        if self._logger:
            self._logger.record(
                category="agentarts",
                operation=operation,
                request=request,
                response=response,
                status=status,
                latency_ms=latency_ms,
            )


def _extract_total(payload: Mapping[str, Any]) -> int | None:
    for key in ("total", "total_count", "count"):
        value = payload.get(key)
        if isinstance(value, int):
            return value
    page = payload.get("page")
    if isinstance(page, Mapping):
        for key in ("total", "total_count", "count"):
            value = page.get(key)
            if isinstance(value, int):
                return value
    return None


def _extract_message_items(payload: Mapping[str, Any]) -> list[Any]:
    for key in ("items", "messages", "data", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def _extract_memory_items(payload: Mapping[str, Any]) -> list[Any]:
    for key in ("items", "records", "data", "memories", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
