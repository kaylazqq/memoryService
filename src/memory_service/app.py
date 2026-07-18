from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response

from .agentarts_client import AgentArtsMemoryClient, AgentArtsMemoryError
from .call_logger import CallLogger
from .config import Settings
from .models import (
    AddMessagesRequest,
    AddMessagesResponse,
    ContextRequest,
    ContextResponse,
    SessionCreateRequest,
    SessionCreateResponse,
)
from .service import MemoryDomainService
from .session_store import SessionStore
from .space_resolver import SpaceResolver


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_call_logger() -> CallLogger:
    return CallLogger(get_settings().log_dir)


@lru_cache
def get_domain_service() -> MemoryDomainService:
    settings = get_settings()
    logger = get_call_logger()
    client = AgentArtsMemoryClient(
        endpoint=settings.normalized_endpoint,
        api_key=settings.api_key,
        timeout_seconds=settings.request_timeout_seconds,
        logger=logger,
    )
    space_resolver = SpaceResolver(
        logger=logger,
        mock_space_management=settings.mock_space_management,
        mock_space_prefix=settings.mock_space_prefix,
    )
    store = SessionStore(settings.db_path)
    return MemoryDomainService(
        client=client,
        space_resolver=space_resolver,
        session_store=store,
        default_assistant_id=settings.default_assistant_id,
        auto_create_session=settings.auto_create_session,
        add_message_retry_count=settings.add_message_retry_count,
        add_message_retry_interval_ms=settings.add_message_retry_interval_ms,
        add_message_async_workers=settings.add_message_async_workers,
        context_read_timeout_seconds=settings.context_read_timeout_seconds,
    )


app = FastAPI(
    title="memoryService",
    version="0.1.0",
    description="AgentArts-backed memory and context service for IM intent recognition",
)


@app.middleware("http")
async def log_memory_service_calls(request: Request, call_next):
    if request.url.path == "/logs":
        return await call_next(request)

    started = time.perf_counter()
    body = await request.body()
    request_json = _json_body(body)

    async def receive():
        return {"type": "http.request", "body": body}

    logged_request = Request(request.scope, receive)
    try:
        response = await call_next(logged_request)
        chunks = [chunk async for chunk in response.body_iterator]
        response_body = b"".join(chunks)
        response_json = _json_body(response_body)
        get_call_logger().record(
            category="memoryService",
            operation=f"{request.method} {request.url.path}",
            request={
                "method": request.method,
                "path": request.url.path,
                "query": dict(request.query_params),
                "body": request_json,
            },
            response={
                "status_code": response.status_code,
                "body": response_json,
            },
            status="ok" if response.status_code < 400 else "error",
            latency_ms=_elapsed_ms(started),
        )
        return Response(
            content=response_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )
    except Exception as exc:
        get_call_logger().record(
            category="memoryService",
            operation=f"{request.method} {request.url.path}",
            request={
                "method": request.method,
                "path": request.url.path,
                "query": dict(request.query_params),
                "body": request_json,
            },
            response={"error": str(exc)},
            status="error",
            latency_ms=_elapsed_ms(started),
        )
        raise


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/logs")
def logs() -> FileResponse:
    call_logger = get_call_logger()
    path = call_logger.html_path
    if not path.exists():
        call_logger.record(
            category="memoryService",
            operation="logs.bootstrap",
            request={},
            response={"message": "log page initialized"},
        )
    # The browser page is intentionally not self-refreshing. Re-render on
    # each explicit GET so a user clicking Refresh receives the latest JSONL
    # records without a background polling loop.
    call_logger.render_now()
    return FileResponse(
        path,
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/v1/sessions", response_model=SessionCreateResponse)
def create_session(request: SessionCreateRequest) -> SessionCreateResponse:
    return _call(lambda: get_domain_service().create_session(request))


@app.post("/v1/messages:add", response_model=AddMessagesResponse)
def add_messages(request: AddMessagesRequest) -> AddMessagesResponse:
    return _call(lambda: get_domain_service().add_messages(request))


@app.post("/v1/context", response_model=ContextResponse)
def get_context(request: ContextRequest) -> ContextResponse:
    return _call(lambda: get_domain_service().get_context(request))


def _call(fn):
    try:
        return fn()
    except AgentArtsMemoryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "memory_service.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()


def _json_body(body: bytes) -> Any:
    if not body:
        return None
    try:
        import json

        return json.loads(body.decode("utf-8"))
    except Exception:
        return body.decode("utf-8", errors="replace")


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
