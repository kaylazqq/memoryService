from memory_service.context_builder import build_context, normalize_memories, normalize_messages
from memory_service.models import CurrentMessage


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


def test_build_context_contains_memory_recent_messages_and_current_instruction() -> None:
    context, memories, recent_messages, diagnostics = build_context(
        channel_id="channel-1",
        session_id="session-1",
        raw_messages={
            "messages": [
                {
                    "id": "m1",
                    "seq": 1,
                    "actor_id": "user_pm_001",
                    "message_time": "2026-07-10T10:00:00+08:00",
                    "parts": [{"type": "text", "text": "大家贡献一些名字"}],
                    "meta": {"message_id": "vote-001"},
                }
            ]
        },
        raw_memories={
            "records": [
                {"record": {"strategy_type": "semantic", "content": "产品候选名字有智囊团、智搭、小畅"}},
                {"record": {"strategy_type": "summary", "content": "团队希望做通用投票网站"}},
            ]
        },
        current_message=CurrentMessage(
            message_id="vote-current",
            author="user_frontend_003",
            time="2026-07-10T10:20:00+08:00",
            content="帮忙做一个名叫灵叽问卷的投票网站",
        ),
        recent_limit=50,
        team_id="team-1",
    )

    assert "### semantic" in context
    assert "产品候选名字有智囊团、智搭、小畅" in context
    assert "[channel=channel-1]" in context
    assert "[team=team-1]" in context
    assert "[author=user_pm_001]" in context
    assert "message_id" not in context
    assert "vote-001" not in context
    assert "vote-current" not in context
    assert "帮忙做一个名叫灵叽问卷的投票网站" in context
    assert memories["summary"] == ["团队希望做通用投票网站"]
    assert len(recent_messages) == 1
    assert diagnostics["memory_count"] == 2
