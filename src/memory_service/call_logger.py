from __future__ import annotations

import html
import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CallLogger:
    def __init__(self, log_dir: Path) -> None:
        self._log_dir = log_dir
        self._jsonl_path = log_dir / "memory_service_calls.jsonl"
        self._html_path = log_dir / "memory_service_logs.html"
        self._lock = threading.Lock()
        self._render_state_lock = threading.Lock()
        self._render_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="memory-log-render",
        )
        self._render_queued = False
        self._render_dirty = False
        self._render_future: Future | None = None
        self._log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def html_path(self) -> Path:
        return self._html_path

    def record(
        self,
        *,
        category: str,
        operation: str,
        request: Any,
        response: Any,
        status: str = "ok",
        latency_ms: float | None = None,
    ) -> dict[str, Any]:
        event = {
            "time": datetime.now(timezone.utc).isoformat(),
            "category": category,
            "operation": operation,
            "status": status,
            "request": _redact(request),
            "response": _redact(response),
        }
        if latency_ms is not None:
            event["latency_ms"] = round(latency_ms, 2)
        with self._lock:
            with self._jsonl_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._schedule_render()
        return event

    def render_now(self) -> None:
        self._render_html()

    def wait_for_render(self, timeout: float = 5.0) -> None:
        with self._render_state_lock:
            future = self._render_future
        if future is not None:
            future.result(timeout=timeout)

    def _schedule_render(self) -> None:
        with self._render_state_lock:
            if self._render_queued:
                self._render_dirty = True
                return
            self._render_queued = True
            self._render_future = self._render_executor.submit(self._render_loop)

    def _render_loop(self) -> None:
        while True:
            try:
                self._render_html()
            except Exception:
                logger.exception("failed to render memory service log html")
                with self._render_state_lock:
                    self._render_dirty = False
                    self._render_queued = False
                return
            with self._render_state_lock:
                if self._render_dirty:
                    self._render_dirty = False
                    continue
                self._render_queued = False
                return

    def _render_html(self) -> None:
        events = []
        if self._jsonl_path.exists():
            with self._jsonl_path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        stats = _render_stats(events)
        rows = "\n".join(
            _render_event(len(events) - index, event)
            for index, event in enumerate(reversed(events))
        )
        document = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>memoryService 调用日志</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 24px; color: #1f2937; }}
    h1 {{ font-size: 22px; margin-bottom: 12px; }}
    .meta {{ color: #6b7280; margin-bottom: 18px; }}
    details {{ border: 1px solid #d1d5db; border-radius: 6px; margin: 10px 0; background: #fff; }}
    summary {{ cursor: pointer; padding: 10px 12px; background: #f9fafb; font-weight: 600; }}
    .ok {{ color: #047857; }}
    .error {{ color: #b91c1c; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; font-size: 13px; }}
    th {{ background: #f3f4f6; }}
    pre {{
      margin: 0;
      padding: 12px;
      overflow: auto;
      white-space: pre-wrap;
      background: #111827;
      color: #f9fafb;
      border-radius: 6px;
    }}
    h2 {{ font-size: 14px; margin: 0 0 6px; }}
    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <button type="button" onclick="window.location.reload()">刷新日志</button>
  <h1>memoryService 调用日志</h1>
  <div class="meta">共 {len(events)} 条调用记录，文件：{html.escape(str(self._html_path))}</div>
  {stats}
  {rows}
</body>
</html>
"""
        self._html_path.write_text(document, encoding="utf-8")


def _render_event(index: int, event: dict[str, Any]) -> str:
    request = html.escape(json.dumps(event.get("request"), ensure_ascii=False, indent=2))
    response = html.escape(json.dumps(event.get("response"), ensure_ascii=False, indent=2))
    status = html.escape(str(event.get("status", "")))
    status_class = "ok" if status == "ok" else "error"
    latency = event.get("latency_ms")
    latency_text = f" {latency}ms" if isinstance(latency, int | float) else ""
    title = (
        f"#{index} {html.escape(str(event.get('time')))} "
        f"[{html.escape(str(event.get('category')))}] "
        f"{html.escape(str(event.get('operation')))} "
        f"<span class=\"{status_class}\">{status}</span>"
        f"{html.escape(latency_text)}"
    )
    return f"""<details>
  <summary>{title}</summary>
  <div class="grid">
    <div><h2>输入 JSON</h2><pre>{request}</pre></div>
    <div><h2>输出 JSON</h2><pre>{response}</pre></div>
  </div>
</details>"""


def _render_stats(events: list[dict[str, Any]]) -> str:
    groups: dict[tuple[str, str], list[float]] = {}
    for event in events:
        latency = event.get("latency_ms")
        if isinstance(latency, int | float):
            key = (str(event.get("category", "")), str(event.get("operation", "")))
            groups.setdefault(key, []).append(float(latency))
    if not groups:
        return ""

    rows = []
    for (category, operation), values in sorted(groups.items()):
        ordered = sorted(values)
        count = len(values)
        avg = sum(values) / count
        p95 = _percentile(ordered, 0.95)
        rows.append(
            "<tr>"
            f"<td>{html.escape(category)}</td>"
            f"<td>{html.escape(operation)}</td>"
            f"<td>{count}</td>"
            f"<td>{avg:.2f}</td>"
            f"<td>{p95:.2f}</td>"
            f"<td>{max(values):.2f}</td>"
            "</tr>"
        )
    return (
        "<h2>响应时延统计</h2>"
        "<table>"
        "<thead><tr>"
        "<th>类别</th><th>操作</th><th>次数</th>"
        "<th>平均 ms</th><th>P95 ms</th><th>最大 ms</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    index = min(int((len(values) - 1) * percentile), len(values) - 1)
    return values[index]


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in {"authorization", "api_key", "huaweicloud_sdk_memory_api_key"}:
                redacted[key] = "***REDACTED***"
            else:
                redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value
