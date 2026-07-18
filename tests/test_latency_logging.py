import json
from pathlib import Path

from fastapi.testclient import TestClient

from memory_service.agentarts_client import AgentArtsMemoryClient
from memory_service.app import app, get_call_logger, get_domain_service, get_settings
from memory_service.call_logger import CallLogger


def test_memory_service_middleware_logs_latency(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_SERVICE_LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()
    get_call_logger.cache_clear()
    get_domain_service.cache_clear()

    client = TestClient(app)
    response = client.get("/health")
    get_call_logger().wait_for_render()

    assert response.status_code == 200
    event = _last_event(tmp_path / "logs" / "memory_service_calls.jsonl")
    assert event["category"] == "memoryService"
    assert event["operation"] == "GET /health"
    assert isinstance(event["latency_ms"], int | float)
    assert event["latency_ms"] >= 0


def test_agentarts_client_logs_latency(tmp_path: Path) -> None:
    logger = CallLogger(tmp_path / "logs")
    client = AgentArtsMemoryClient(
        endpoint="https://agentarts.example.com",
        api_key="test-key",
        http=FakeSession(),
        logger=logger,
    )

    response = client.search_memories(
        space_id="space-1",
        session_id="session-1",
        query="build vote page",
    )
    logger.wait_for_render()

    assert response == {"results": []}
    event = _last_event(tmp_path / "logs" / "memory_service_calls.jsonl")
    assert event["category"] == "agentarts"
    assert event["operation"] == "search_memories"
    assert isinstance(event["latency_ms"], int | float)
    assert event["latency_ms"] >= 0
    assert event["request"]["headers"]["Authorization"] == "***REDACTED***"


def test_log_page_renders_latency_stats(tmp_path: Path) -> None:
    logger = CallLogger(tmp_path / "logs")
    logger.record(
        category="memoryService",
        operation="GET /health",
        request={},
        response={"status_code": 200},
        latency_ms=3.4,
    )
    logger.record(
        category="agentarts",
        operation="search_memories",
        request={},
        response={"status_code": 200},
        latency_ms=12.8,
    )
    logger.wait_for_render()

    html = logger.html_path.read_text(encoding="utf-8")

    log_text = (tmp_path / "logs" / "memory_service_calls.jsonl").read_text(
        encoding="utf-8",
    )
    assert "latency_ms" in log_text
    assert '<meta http-equiv="refresh" content="2">' not in html
    assert 'onclick="window.location.reload()"' in html
    assert "P95 ms" in html
    assert "GET /health" in html
    assert "search_memories" in html


def test_log_page_renders_newest_events_first(tmp_path: Path) -> None:
    logger = CallLogger(tmp_path / "logs")
    logger.record(
        category="memoryService",
        operation="older-operation",
        request={},
        response={"status_code": 200},
    )
    logger.record(
        category="memoryService",
        operation="newer-operation",
        request={},
        response={"status_code": 200},
    )
    logger.wait_for_render()

    html = logger.html_path.read_text(encoding="utf-8")

    assert html.index("newer-operation") < html.index("older-operation")


def test_logs_response_disables_browser_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_SERVICE_LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()
    get_call_logger.cache_clear()
    get_domain_service.cache_clear()

    client = TestClient(app)
    response = client.get("/logs")
    get_call_logger().wait_for_render()

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


class FakeSession:
    def request(self, *args, **kwargs):
        return FakeResponse()


class FakeResponse:
    status_code = 200

    def json(self):
        return {"results": []}


def _last_event(path: Path) -> dict:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1])
