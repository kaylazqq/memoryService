# memoryService

`memoryService` 是一个独立的上下文微服务，用 AgentArts Memory 替换当前 CGS/本地上下文拼接能力。它不直接耦合 Mattermost、semantic-gateway 或 semantic-schedule，意图识别服务只需要通过 HTTP 调用获取上下文。

## 架构

```mermaid
flowchart LR
    MM[Mattermost 群聊消息] --> GW[semantic-gateway]
    GW --> MS[memoryService]
    INTENT[意图识别服务] --> MS
    MS --> DB[(SQLite: team_id -> space_id, channel_id -> session_id)]
    MS --> AA[AgentArts Memory]
    AA --> MSG[(Session Messages)]
    AA --> MEM[(Long-term Memories)]
    INTENT --> SCHED[semantic-schedule / 多 Agent 编排]
```

职责边界：

- `memoryService`：维护 `team_id -> space_id`、`channel_id -> session_id` 映射；写入群聊消息；按“长期记忆 + 最近源消息 + 当前指令”拼接上下文。
- `AgentArts Memory`：保存 session 消息，并基于 `add_messages` 自动抽取 `semantic`、`summary`、`user_preference`、`episodic` 等长期记忆。
- `意图识别服务`：调用 `POST /v1/context` 获取上下文，不关心 AgentArts 细节。
- `semantic-schedule`：后续可消费意图识别结果和上下文，不再承担 CGS 记忆抽取职责。

## 业务流程

```mermaid
sequenceDiagram
    participant IM as 群聊/网关
    participant MS as memoryService
    participant DB as SessionStore
    participant AA as AgentArts Memory
    participant IR as 意图识别服务

    IM->>MS: POST /v1/sessions(channel_id)
    MS->>DB: 查询 team_id -> space_id
    alt 团队未绑定 space
        MS->>MS: 本地 space 解析/占位创建
        MS->>DB: 保存 team_id -> space_id
    end
    MS->>AA: create session
    MS->>DB: 保存 channel_id -> session_id/team_id/space_id
    IM->>MS: POST /v1/messages:add(群聊消息)
    loop 每条群聊消息
        MS->>AA: add_messages(actor_id=user_id, assistant_id=agent_id)
    end
    IR->>MS: POST /v1/context(新消息/用户指令)
    MS->>DB: 查找 session_id
    MS->>AA: list_messages(limit=50)
    MS->>AA: search_memories(query, session)
    MS-->>IR: 返回拼接后的上下文 JSON
```

取上下文时，AgentArts 记忆检索请求严格只使用 `query` 和 `session_id` 两个业务字段，接口入参叫 `session` 时在服务内映射为 AgentArts 的 `session_id`。不同团队使用不同 AgentArts space；如果 `team_id` 找不到对应 `space_id`，当前先走本地 space 解析建立映射，不调用云端 space 管理接口，然后继续直连 AgentArts 的 session/message/memory 接口。默认 `MEMORY_SERVICE_MOCK_SPACE_PREFIX` 是已有 AgentArts space id；如需本地模拟不同团队不同 space，可配置为 `local-space-{team_id}`。

## API

### 创建群聊 Session

`POST /v1/sessions`

```json
{
  "channel_id": "7514206f4d4957da8c56096dcee95f15",
  "team_id": "team-blue",
  "actor_id": "d00930468",
  "assistant_id": "zhangqinqin-hermes"
}
```

### 写入群聊消息

`POST /v1/messages:add`

```json
{
  "channel_id": "7514206f4d4957da8c56096dcee95f15",
  "team_id": "team-blue",
  "messages": [
    {
      "message_id": "vote-001",
      "actor_id": "d00930468",
      "assistant_id": "zhangqinqin-hermes",
      "content": "我们现在产品的名字还没有完全定下来...",
      "timestamp": "2026-07-10T10:00:00+08:00"
    }
  ]
}
```

### 获取上下文

`POST /v1/context`

```json
{
  "channel_id": "7514206f4d4957da8c56096dcee95f15",
  "team_id": "team-blue",
  "user_id": "z00616552",
  "assistant_id": "zhangqinqin-hermes",
  "message_id": "vote-current",
  "content": "@zhangqinqin-hermes 按照投上面 投票需求列表.xslx里的特性要求，帮忙做一个名叫灵叽问卷的投票网站，投票主题叫 ai-welink名字投票和选项是上面提到的候选名字进行投票"
}
```

返回结构里 `context` 是给意图识别服务直接使用的拼接文本；最近源消息包含 AgentArts 原始消息 `message_id`、作者、agent、时间、原文、channel、team，不依赖业务 `message_id` 映射；同时保留结构化的 `memories`、`recent_messages` 和 `current_message`，便于调试和灰度。

## 本地启动

```powershell
cd C:\workspace\mattermost-new\memoryService
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
copy .env.example .env
# 修改 .env 中的 HUAWEICLOUD_SDK_MEMORY_API_KEY
# 当前只 mock space 管理接口；session/message/memory 接口仍直连 AgentArts
.\.venv\Scripts\memory-service.exe
```

健康检查：

```powershell
Invoke-RestMethod http://127.0.0.1:8096/health
```

投票剧本构造用例：

```powershell
.\.venv\Scripts\python.exe .\scripts\seed_vote_story.py
```

调用日志：

- 日志网页 URL：`http://127.0.0.1:8096/logs`
- 本地 HTML 文件：`C:\workspace\mattermost-new\memoryService\out\logs\memory_service_logs.html`
- JSONL 原始日志：`C:\workspace\mattermost-new\memoryService\out\logs\memory_service_calls.jsonl`

日志会记录两类调用：

- `memoryService`：每次 HTTP 接口的输入 JSON 和输出 JSON。
- `space`：本地 space 解析的输入和输出。
- `agentarts`：memoryService 调用 AgentArts 的 `create_session/add_messages/list_messages/search_memories` 输入和输出。
