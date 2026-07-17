from memory_service.context_builder import (
    merge_memory_payloads,
    normalize_memories,
    normalize_messages,
)


def test_normalize_messages_keeps_source_identity_and_order() -> None:
    payload = {
        "messages": [
            {
                "id": "aa-2",
                "seq": 2,
                "actor_id": "u2",
                "message_time": "2026-07-10T10:01:00+08:00",
                "parts": [{"type": "text", "text": "second"}],
                "meta": {"message_id": "post-2"},
            },
            {
                "id": "aa-1",
                "seq": 1,
                "actor_id": "u1",
                "message_time": "2026-07-10T10:00:00+08:00",
                "parts": [{"type": "text", "text": "first"}],
                "meta": {"message_id": "post-1"},
            },
        ]
    }

    messages = normalize_messages(payload)

    assert [message.content for message in messages] == ["first", "second"]
    assert messages[0].author == "u1"
    assert messages[1].content == "second"


def test_merge_memories_filters_irrelevant_list_and_deduplicates_search() -> None:
    searched = {
        "records": [
            {
                "score": 0.92,
                "record": {
                    "id": "screen-summary",
                    "strategy_type": "summary",
                    "content": "电子屏项目已经完成三星、LG、京东方市场调研",
                },
            }
        ]
    }
    listed = {
        "items": [
            {
                "id": "screen-summary",
                "strategy_type": "summary",
                "content": "电子屏项目已经完成三星、LG、京东方市场调研",
            },
            {
                "id": "peach-preference",
                "strategy_type": "user_preference",
                "content": "用户喜欢吃桃子",
            },
        ]
    }

    merged = merge_memory_payloads(
        searched=searched,
        listed=listed,
        query="总结电子屏项目",
        raw_messages={},
        relevance_messages=[],
    )

    records = [item["record"] for item in merged["records"]]
    assert [item["id"] for item in records] == ["screen-summary"]
    assert merged["diagnostics"]["rejected_list_memory_count"] == 1


def test_listed_memory_requires_current_query_overlap_not_support_only() -> None:
    listed = {
        "items": [
            {
                "id": "screen-fact",
                "strategy_type": "semantic",
                "content": "The screen project is in market research.",
            },
            {
                "id": "peach-preference",
                "strategy_type": "user_preference",
                "content": "The user likes peaches.",
            },
        ]
    }

    merged = merge_memory_payloads(
        searched={"records": []},
        listed=listed,
        query="summarize the screen project",
        raw_messages={},
        relevance_messages=[
            "The user asks to summarize the screen project and likes peaches."
        ],
    )

    records = [item["record"] for item in merged["records"]]
    assert [item["id"] for item in records] == ["screen-fact"]
    assert merged["diagnostics"]["rejected_list_memory_count"] == 1


def test_merge_memories_collapses_near_duplicate_summaries() -> None:
    shared = "电子屏项目完成三星、LG、京东方三家厂商市场占有率调研"
    listed = {
        "items": [
            {
                "id": f"summary-{index}",
                "strategy_type": "summary",
                "content": f"{shared}。当前结论基本一致。版本{index}，追加说明{index}",
            }
            for index in range(6)
        ]
    }

    merged = merge_memory_payloads(
        searched={"records": []},
        listed=listed,
        query="电子屏项目市场占有率",
        raw_messages={},
        relevance_messages=[],
    )

    summaries = [
        item["record"]
        for item in merged["records"]
        if item["record"]["strategy_type"] == "summary"
    ]
    assert len(summaries) == 1
    assert merged["diagnostics"]["near_duplicate_memory_count"] == 5


def test_normalize_memories_groups_required_agentarts_types() -> None:
    payload = {
        "records": [
            {"record": {"strategy_type": "semantic", "content": "候选名字包括小畅"}},
            {"record": {"strategy_type": "summary", "content": "团队在讨论投票网站"}},
            {"record": {"strategy_type": "user_preference", "content": "user_frontend_003 偏好轻量工具"}},
            {"record": {"strategy_type": "episodic", "content": "user_pm_001 要求输出需求表"}},
            {"record": {"strategy_type": "event", "content": "ignored"}},
        ]
    }

    memories = normalize_memories(payload)

    assert memories == {
        "semantic": ["候选名字包括小畅"],
        "summary": ["团队在讨论投票网站"],
        "user_preference": ["user_frontend_003 偏好轻量工具"],
        "episodic": ["user_pm_001 要求输出需求表"],
    }
