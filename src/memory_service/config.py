from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    space_id: str = Field(
        default="3e64d02e-4d9c-47ac-8761-01b344d03cef",
        alias="AGENTARTS_MEMORY_SPACE_ID",
    )
    mock_space_management: bool = Field(
        default=True,
        alias="MEMORY_SERVICE_MOCK_SPACE_MANAGEMENT",
    )
    mock_space_prefix: str = Field(
        default="3e64d02e-4d9c-47ac-8761-01b344d03cef",
        alias="MEMORY_SERVICE_MOCK_SPACE_PREFIX",
    )
    endpoint: str = Field(
        default="https://memory.cn-southwest-2.huaweicloud-agentarts.com",
        alias="AGENTARTS_MEMORY_ENDPOINT",
    )
    api_key: str = Field(default="", alias="HUAWEICLOUD_SDK_MEMORY_API_KEY")
    host: str = Field(default="127.0.0.1", alias="MEMORY_SERVICE_HOST")
    port: int = Field(default=8096, alias="MEMORY_SERVICE_PORT")
    db_path: Path = Field(
        default=Path("./data/memory_service.sqlite3"),
        alias="MEMORY_SERVICE_DB_PATH",
    )
    default_assistant_id: str = Field(
        default="zhangqinqin-hermes",
        alias="MEMORY_SERVICE_DEFAULT_ASSISTANT_ID",
    )
    auto_create_session: bool = Field(
        default=True,
        alias="MEMORY_SERVICE_AUTO_CREATE_SESSION",
    )
    request_timeout_seconds: float = Field(
        default=30.0,
        alias="MEMORY_SERVICE_REQUEST_TIMEOUT_SECONDS",
    )
    context_read_timeout_seconds: float = Field(
        default=7.0,
        alias="MEMORY_SERVICE_CONTEXT_READ_TIMEOUT_SECONDS",
    )
    log_dir: Path = Field(default=Path("./out/logs"), alias="MEMORY_SERVICE_LOG_DIR")
    add_message_retry_count: int = Field(
        default=5,
        alias="MEMORY_SERVICE_ADD_MESSAGE_RETRY_COUNT",
    )
    add_message_retry_interval_ms: int = Field(
        default=200,
        alias="MEMORY_SERVICE_ADD_MESSAGE_RETRY_INTERVAL_MS",
    )
    add_message_async_workers: int = Field(
        default=4,
        alias="MEMORY_SERVICE_ADD_MESSAGE_ASYNC_WORKERS",
    )

    @property
    def normalized_endpoint(self) -> str:
        return self.endpoint.rstrip("/")
