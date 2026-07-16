from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


BASE_URL = "http://127.0.0.1:8096"
CHANNEL_ID = "7514206f4d4957da8c56096dcee95f15"
TEAM_ID = "team-blue"
ASSISTANT_ID = "zhangqinqin-hermes"
START_TIME = datetime(2026, 7, 10, 10, 0, tzinfo=timezone(timedelta(hours=8)))


STORY = [
    ("d00930468", "我们现在产品的名字还没有完全定下来，现在有一些候选名字了，有智囊团、智搭，大家结合我们的产品定位，还可以再贡献一些名字出来，都给一些意见吧"),
    ("z00578775", "我觉得可以叫畅搭， agent作为工作搭子让办公更流畅，协同办公更高效"),
    ("z00616552", "也可以叫小畅，活泼可爱，容易记住"),
    ("w00938605", "小伴呢，工作上的伙伴"),
    ("z00452772", "我觉得小畅挺好的，名字清新，也容易记住"),
    ("d00930468", "大家先想吧，多提供一些备选，有些名字可能已经被注册了"),
    ("w00938605", "发个点赞表情"),
    ("z00578775", "比较科技炫酷一点的，可以叫星际智元，不过好像和智元机器人重复了（表情）"),
    ("j00603704", "小智呢，不知道有没有重复"),
    ("d00930468", "好啊，已经比较多了，大家都有自己的想法，我们选出我们这个团队最中意的3个名字吧，大家每个人写3个出来，我统计一下"),
    ("z00616552", "我们让agent给我们做个简单的投票页面吧，这样也方便统计"),
    ("d00930468", "好的，让agent搞一个吧"),
    ("w00938605", "可以搞个通用的投票小网站，这样我们团队在蓝区开发，可以随时把我们团队的一些想法投票决策一下，做的好的话还可以开放出去"),
    ("z00578775", "行啊，让多个agent协同搞一下吧，要支持输入投票主题、统计投票票数、展示投票排行榜"),
    ("d00930468", "@zhangqinqin-hermes agent，帮我调研飞书问卷特性，并结合我们当前的这个产品，输出一个设计方案到投票方案文档，可以支持在我们的平台实现类似飞书问卷的特性"),
    ("d00930468", "@zhangqinqin-hermes 结合调研的结果，我觉得我们做的这个简单的投票程序要具备“投票征集网站，创建新的投票填入主题，录入投票选项，录入截止时间等”，agent把这些主要特性记录到投票需求列表里面吧，整理成一个投票需求列表.xslx 表格，方便后面刷新修改"),
    ("z00616552", "@zhangqinqin-hermes   按照投上面 投票需求列表.xslx里的特性要求，帮忙做一个名叫灵叽问卷的投票网站，投票主题叫 ai-welink名字投票和选项是上面提到的候选名字进行投票"),
]


def main() -> int:
    session = requests.Session()
    session.post(
        f"{BASE_URL}/v1/sessions",
        json={
            "channel_id": CHANNEL_ID,
            "team_id": TEAM_ID,
            "actor_id": STORY[0][0],
            "assistant_id": ASSISTANT_ID,
        },
        timeout=30,
    ).raise_for_status()

    contexts = []
    for index, (actor_id, content) in enumerate(STORY, start=1):
        timestamp = START_TIME + timedelta(minutes=index - 1)
        message_id = f"vote-{index:03d}"
        session.post(
            f"{BASE_URL}/v1/messages:add",
            json={
                "channel_id": CHANNEL_ID,
                "team_id": TEAM_ID,
                "messages": [
                    {
                        "message_id": message_id,
                        "actor_id": actor_id,
                        "assistant_id": ASSISTANT_ID,
                        "content": content,
                        "timestamp": timestamp.isoformat(),
                    }
                ],
                "force_extract": True,
            },
            timeout=60,
        ).raise_for_status()

        if f"@{ASSISTANT_ID}" not in content:
            continue

        response = session.post(
            f"{BASE_URL}/v1/context",
            json={
                "channel_id": CHANNEL_ID,
                "team_id": TEAM_ID,
                "user_id": actor_id,
                "assistant_id": ASSISTANT_ID,
                "message_id": message_id,
                "content": content,
                "timestamp": timestamp.isoformat(),
            },
            timeout=60,
        )
        response.raise_for_status()
        contexts.append(response.json())

    out_dir = Path(__file__).resolve().parents[1] / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    contexts_path = out_dir / "vote_story_contexts.json"
    contexts_path.write_text(
        json.dumps(contexts, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    latest_path = out_dir / "vote_story_context.json"
    latest_path.write_text(
        json.dumps(contexts[-1], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log_html = Path(__file__).resolve().parents[1] / "out" / "logs" / "memory_service_logs.html"
    print(f"Wrote {contexts_path}")
    print(f"Wrote {latest_path}")
    print(f"Log page: {log_html}")
    print(f"Log URL: {BASE_URL}/logs")
    print(json.dumps(contexts[-1], ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except requests.HTTPError as exc:
        print(exc.response.text, file=sys.stderr)
        raise
