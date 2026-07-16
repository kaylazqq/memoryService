from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from .models import LongTermMemoryItem, SourceMessage

MEMORY_TYPES = ("semantic", "summary", "user_preference", "episodic")
DEFAULT_MEMORY_LIMITS = {
    "semantic": 8,
    "summary": 8,
    "user_preference": 8,
    "episodic": 8,
}


def normalize_messages(payload: Mapping[str, Any]) -> list[SourceMessage]:
    items = _extract_items(payload, candidates=("messages", "items", "data", "results"))
    messages: list[SourceMessage] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue
        meta = _message_meta(item.get("meta"))
        parts = item.get("parts") if isinstance(item.get("parts"), list) else []
        content = _parts_text(parts) or str(item.get("content") or item.get("text") or "")
        author = str(
            meta.get("author_name")
            or item.get("actor_id")
            or meta.get("author_id")
            or item.get("author")
            or ""
        )
        agent = (
            meta.get("agent_name")
            or item.get("assistant_id")
            or meta.get("assistant_id")
            or item.get("agent")
        )
        message_id = item.get("id") or item.get("message_id") or meta.get("message_id")
        time = str(
            item.get("message_time")
            or item.get("created_at")
            or item.get("timestamp")
            or meta.get("timestamp")
            or meta.get("created_at")
            or ""
        )
        seq = item.get("seq")
        messages.append(
            SourceMessage(
                message_id=str(message_id) if message_id else None,
                channel_id=(
                    meta.get("channel_id")
                    if isinstance(meta.get("channel_id"), str)
                    else None
                ),
                team_id=meta.get("team_id") if isinstance(meta.get("team_id"), str) else None,
                author=author,
                agent=str(agent) if agent else None,
                time=time,
                content=content,
                role=str(item.get("role") or "user"),
                seq=seq if isinstance(seq, int) else None,
            )
        )
    messages.sort(key=lambda msg: (msg.seq if msg.seq is not None else 10**12, msg.time))
    return messages


def normalize_memories(payload: Mapping[str, Any]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {memory_type: [] for memory_type in MEMORY_TYPES}
    for item in _memory_records(payload):
        if not isinstance(item, Mapping):
            continue
        memory_type = str(
            item.get("strategy_type") or item.get("memory_type") or item.get("type") or ""
        )
        content = item.get("content")
        if isinstance(content, Mapping):
            content_text = content.get("text") or content.get("summary") or str(content)
        else:
            content_text = str(content or item.get("text") or "")
        content_text = content_text.strip()
        if memory_type in grouped and content_text:
            grouped[memory_type].append(content_text)
    return grouped


def normalize_memory_items(
    payload: Mapping[str, Any],
    *,
    channel_id: str,
    team_id: str | None,
    raw_messages: Mapping[str, Any],
) -> dict[str, list[LongTermMemoryItem]]:
    """Preserve AgentArts memory provenance without inventing unavailable fields."""
    author_names, agent_names = _participant_names(raw_messages)
    grouped: dict[str, list[LongTermMemoryItem]] = {
        memory_type: [] for memory_type in MEMORY_TYPES
    }
    for raw in _memory_records(payload):
        record = _normalize_memory_record(raw)
        if record is None:
            continue
        memory_type = _memory_type(record)
        if memory_type not in grouped:
            continue
        author_id = _optional_text(record.get("actor_id") or record.get("author_id"))
        agent_id = _optional_text(
            record.get("assistant_id") or record.get("agent_id")
        )
        created_at = _optional_text(record.get("created_at"))
        updated_at = _optional_text(record.get("updated_at"))
        if created_at:
            memory_time = created_at
            time_source = "memory_created_at"
        elif updated_at:
            memory_time = updated_at
            time_source = "memory_updated_at"
        else:
            memory_time = None
            time_source = "unknown"
        grouped[memory_type].append(
            LongTermMemoryItem(
                memory_id=_optional_text(record.get("id") or record.get("memory_id")),
                content=_memory_content(record),
                channel_id=channel_id,
                team_id=team_id,
                author_id=author_id,
                author=(author_names.get(author_id) if author_id else None) or author_id,
                agent_id=agent_id,
                agent=(agent_names.get(agent_id) if agent_id else None) or agent_id,
                time=memory_time,
                time_source=time_source,
            )
        )
    return grouped


def merge_memory_payloads(
    *,
    searched: Mapping[str, Any],
    listed: Mapping[str, Any],
    query: str,
    raw_messages: Mapping[str, Any],
    relevance_messages: list[str] | None = None,
    per_type_limits: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Merge vector-search memories with session-listed memories.

    AgentArts search can miss memories whose extracted wording is semantically
    related but lexically far from the current user instruction. Listing the
    session gives a recall-oriented pool; this function keeps search hits and
    adds locally relevant listed memories.
    """

    limits = dict(DEFAULT_MEMORY_LIMITS)
    limits.update(per_type_limits or {})
    if relevance_messages is None:
        relevance_messages = [
            message.content for message in normalize_messages(raw_messages)
        ]
    relevance_text = "\n".join([query, *relevance_messages])
    query_terms = _relevance_terms(relevance_text)

    candidates: list[dict[str, Any]] = []
    for index, item in enumerate(_memory_records(searched)):
        record = _normalize_memory_record(item)
        if record:
            candidates.append(
                {
                    "record": record,
                    "score": 10_000 + _memory_relevance(record, query_terms) + _search_score(item),
                    "source": "search",
                    "index": index,
                }
            )
    for index, item in enumerate(_memory_records(listed)):
        record = _normalize_memory_record(item)
        if record:
            candidates.append(
                {
                    "record": record,
                    "score": _memory_relevance(record, query_terms),
                    "source": "list",
                    "index": index,
                }
            )

    deduped: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        record = candidate["record"]
        key = _memory_key(record)
        existing = deduped.get(key)
        if existing is None or float(candidate["score"]) > float(existing["score"]):
            deduped[key] = candidate

    grouped: dict[str, list[dict[str, Any]]] = {memory_type: [] for memory_type in MEMORY_TYPES}
    for candidate in sorted(
        deduped.values(),
        key=lambda item: (-float(item["score"]), int(item["index"])),
    ):
        record = candidate["record"]
        memory_type = _memory_type(record)
        if memory_type not in grouped:
            continue
        if candidate["source"] != "search" and float(candidate["score"]) <= 0:
            continue
        if len(grouped[memory_type]) >= limits.get(memory_type, 8):
            continue
        grouped[memory_type].append(record)

    merged_records = [
        {"record": record}
        for memory_type in MEMORY_TYPES
        for record in grouped[memory_type]
    ]
    diagnostics = {
        **dict(raw_messages.get("diagnostics") or {}),
        **dict(searched.get("diagnostics") or {}),
        **dict(listed.get("diagnostics") or {}),
        "search_memory_count": len(_memory_records(searched)),
        "listed_memory_count": len(_memory_records(listed)),
        "merged_memory_count": len(merged_records),
        "memory_retrieval_mode": "search_plus_session_list",
    }
    return {
        "records": merged_records,
        "diagnostics": diagnostics,
    }


def current_time_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_items(payload: Mapping[str, Any], *, candidates: tuple[str, ...]) -> list[Any]:
    for key in candidates:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def _memory_records(payload: Mapping[str, Any]) -> list[Any]:
    for key in ("records", "results", "items", "data", "memories"):
        records = payload.get(key)
        if isinstance(records, list):
            return _unwrap_memory_records(records)
    return []


def _unwrap_memory_records(records: list[Any]) -> list[Any]:
    normalized = []
    for record in records:
        if isinstance(record, Mapping) and isinstance(record.get("record"), Mapping):
            normalized.append(record["record"])
        else:
            normalized.append(record)
    return normalized


def _normalize_memory_record(item: Any) -> dict[str, Any] | None:
    if isinstance(item, Mapping) and isinstance(item.get("record"), Mapping):
        item = item["record"]
    if not isinstance(item, Mapping):
        return None
    memory_type = _memory_type(item)
    content = _memory_content(item)
    if memory_type not in MEMORY_TYPES or not content:
        return None
    return dict(item)


def _memory_key(record: Mapping[str, Any]) -> str:
    memory_id = record.get("id") or record.get("memory_id")
    if memory_id:
        return f"id:{memory_id}"
    return f"{_memory_type(record)}:{_memory_content(record)}"


def _memory_type(record: Mapping[str, Any]) -> str:
    return str(
        record.get("strategy_type")
        or record.get("memory_type")
        or record.get("type")
        or ""
    )


def _memory_content(record: Mapping[str, Any]) -> str:
    content = record.get("content")
    if isinstance(content, Mapping):
        content_text = content.get("text") or content.get("summary") or str(content)
    else:
        content_text = str(content or record.get("text") or "")
    return content_text.strip()


def _search_score(item: Any) -> float:
    if isinstance(item, Mapping):
        value = item.get("score")
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _memory_relevance(record: Mapping[str, Any], query_terms: set[str]) -> float:
    if not query_terms:
        return 0.0
    content = _memory_content(record).lower()
    if not content:
        return 0.0
    hits = sum(1 for term in query_terms if term and term in content)
    if hits == 0:
        return 0.0
    length_penalty = min(len(content) / 2000, 1.0)
    return hits - length_penalty


def _relevance_terms(text: str) -> set[str]:
    cleaned = (text or "").lower()
    terms = {item for item in re.findall(r"[a-z0-9_.:-]{2,}", cleaned)}
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", cleaned):
        if len(chunk) <= 8:
            terms.add(chunk)
        for size in (2, 3, 4):
            if len(chunk) >= size:
                terms.update(
                    chunk[index : index + size]
                    for index in range(0, len(chunk) - size + 1)
                )
    stop_terms = {
        "我们",
        "这个",
        "那个",
        "一下",
        "帮忙",
        "根据",
        "上面",
        "当前",
        "需要",
        "进行",
        "输出",
    }
    return {term for term in terms if term not in stop_terms}


def _parts_text(parts: list[Any]) -> str:
    texts: list[str] = []
    for part in parts:
        if isinstance(part, Mapping):
            text = part.get("text") or part.get("content")
            if text:
                texts.append(str(text))
    return "\n".join(texts).strip()


def _message_meta(raw_meta: Any) -> Mapping[str, Any]:
    if isinstance(raw_meta, Mapping):
        return raw_meta
    if isinstance(raw_meta, str) and raw_meta:
        try:
            parsed = json.loads(raw_meta)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return parsed
    return {}


def _participant_names(
    raw_messages: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    author_names: dict[str, str] = {}
    agent_names: dict[str, str] = {}
    for item in _extract_items(
        raw_messages,
        candidates=("messages", "items", "data", "results"),
    ):
        if not isinstance(item, Mapping):
            continue
        meta = _message_meta(item.get("meta"))
        actor_id = _optional_text(item.get("actor_id") or meta.get("author_id"))
        author_name = _optional_text(meta.get("author_name") or item.get("author"))
        if actor_id and author_name:
            author_names[actor_id] = author_name
        assistant_id = _optional_text(
            item.get("assistant_id") or meta.get("assistant_id")
        )
        agent_name = _optional_text(meta.get("agent_name") or item.get("agent"))
        if assistant_id and agent_name:
            agent_names[assistant_id] = agent_name
    return author_names, agent_names


def _optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None
