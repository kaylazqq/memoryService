from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


Role = Literal["user", "assistant", "system"]


class SessionCreateRequest(BaseModel):
    channel_id: str
    team_id: str | None = None
    actor_id: str | None = None
    assistant_id: str | None = None
    session: str | None = Field(default=None, description="Existing AgentArts session id")
    meta: dict[str, Any] = Field(default_factory=dict)


class SessionCreateResponse(BaseModel):
    channel_id: str
    team_id: str
    space_id: str
    session_id: str
    created: bool
    session_status: str = "ready"


class IncomingMessage(BaseModel):
    message_id: str | None = None
    actor_id: str
    author_name: str | None = None
    assistant_id: str | None = None
    agent_name: str | None = None
    team_id: str | None = None
    role: Role = "user"
    content: str
    timestamp: datetime | None = None
    thread_id: str | None = None
    root_message_id: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class AddMessagesRequest(BaseModel):
    channel_id: str
    team_id: str | None = None
    session: str | None = Field(default=None, description="AgentArts session id")
    messages: list[IncomingMessage]
    force_extract: bool = False


class AddMessagesResponse(BaseModel):
    channel_id: str
    team_id: str
    space_id: str
    session_id: str
    session_status: str = "ready"
    accepted: int
    agentarts_results: list[dict[str, Any]]


class ContextRequest(BaseModel):
    channel_id: str
    team_id: str | None = None
    user_id: str
    user_name: str | None = None
    content: str
    assistant_id: str | None = None
    message_id: str | None = None
    timestamp: datetime | None = None
    session: str | None = Field(default=None, description="AgentArts session id")
    recent_limit: int = Field(default=50, ge=1, le=200)
    commit_new_message: bool = False
    exclude_current_from_recent: bool = True
    thread_id: str | None = None
    root_message_id: str | None = None


class SourceMessage(BaseModel):
    message_id: str | None = Field(default=None, exclude=True)
    channel_id: str | None = None
    team_id: str | None = None
    author: str
    agent: str | None = None
    time: str
    content: str
    role: str = "user"
    seq: int | None = None


class CurrentMessage(BaseModel):
    message_id: str | None = Field(default=None, exclude=True)
    author: str
    time: str | None = None
    content: str


class RetrievedMessage(BaseModel):
    message_id: str
    seq: int
    channel_id: str
    team_id: str
    thread_id: str | None = None
    root_message_id: str | None = None
    actor_id: str
    author: str
    assistant_id: str | None = None
    role: str
    time: str
    content: str


class RecentWindow(BaseModel):
    scope_type: Literal["thread", "channel_timeline"]
    scope_id: str
    messages: list[RetrievedMessage] = Field(default_factory=list)
    message_count: int = 0
    estimated_tokens: int = 0
    truncated: bool = False


class RecalledMessageSpan(BaseModel):
    span_id: str
    anchor_message_id: str
    scope_type: Literal["thread", "channel_timeline"]
    scope_id: str
    score: float
    matched_terms: list[str] = Field(default_factory=list)
    selection_reason: str
    messages: list[RetrievedMessage] = Field(default_factory=list)
    estimated_tokens: int = 0


class ContextResponse(BaseModel):
    channel_id: str
    team_id: str | None = None
    space_id: str
    session_id: str
    session_status: str = "ready"
    context: str
    memories: dict[str, list[str]]
    recent_messages: list[SourceMessage]
    current_message: CurrentMessage
    recent_window: RecentWindow | None = None
    recalled_message_spans: list[RecalledMessageSpan] = Field(default_factory=list)
    diagnostics: dict[str, Any]
