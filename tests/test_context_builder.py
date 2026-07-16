from memory_service.context_builder import normalize_memories, normalize_messages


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
