# memoryService

`memoryService` 是独立的记忆存储与检索服务。它保存 IM 原始消息、从 AgentArts Memory 获取长期记忆，并向 semantic-schedule 返回结构化记忆；最终 agent 上下文由 semantic-schedule 组装。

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

- `memoryService`：维护 `team_id -> space_id`、`channel_id -> session_id` 映射；写入群聊消息；返回长期记忆、连续消息窗口和历史相关消息片段。
- `AgentArts Memory`：保存 session 消息，并基于 `add_messages` 自动抽取 `semantic`、`summary`、`user_preference`、`episodic` 等长期记忆。
- `意图识别服务`：只在需要触发 agent 执行时调用 `POST /v1/context`。
- `semantic-schedule`：消费结构化记忆，和当前用户指令一起组装最终 agent prompt。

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
    MS->>DB: 检索 recent_window + 内部 recalled spans
    MS->>AA: search_memories(query, session)
    MS-->>IR: 返回结构化记忆 JSON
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

响应 `schema_version` 为 `3`，只返回 `memories`、`recent_window` 和消息数组 `recalled_messages` 等结构化记忆。召回评分、命中词、锚点和 span 合并原因仅保留在 memoryService 内部。长期记忆项包含 `channel_id`、`team_id`、`author`、`agent`、`time` 及相应 ID；不再返回 `context`、`recent_messages`、`current_message` 或 `diagnostics`。当前用户指令由 semantic-schedule 自己保留并与这些结构化记忆组装，避免把历史内容误当成当前指令。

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

## Ubuntu 一键部署

部署脚本会构建 wheel、安装独立 Python 虚拟环境、注册 systemd 服务并等待健康检查通过：

```bash
cd memoryService
sudo bash deploy.sh
```

常用运维命令：

```bash
sudo bash deploy.sh status       # 服务状态和健康检查
sudo bash deploy.sh logs         # 实时查看 systemd 服务日志
sudo bash deploy.sh logs-json    # 实时查看结构化调用日志
sudo bash deploy.sh restart      # 重启并等待健康检查
```

`cleanup.sh` 默认只卸载服务、应用和虚拟环境，保留运行配置、SQLite 记忆数据及日志，
因此 `deploy_all.sh` 重新部署不会清空记忆。只有确认需要彻底删除时才执行：

```bash
sudo env PURGE_MEMORY_SERVICE_DATA=1 bash cleanup.sh
```

默认运行目录为 `/opt/ai/memory-service`，监听 `127.0.0.1:8096`。浏览器调用日志页面为
`http://127.0.0.1:8096/logs`，页面不会自动刷新；点击页面上的“Refresh logs”按钮后才重新加载。云端建议保持回环监听，通过 SSH
端口转发访问日志页，避免将包含 IM 上下文的日志直接暴露到公网。

首次部署可在源码 `.env` 中填写 AgentArts 配置，或在执行部署前导出
`HUAWEICLOUD_SDK_MEMORY_API_KEY`、`AGENTARTS_MEMORY_ENDPOINT` 和
`AGENTARTS_MEMORY_SPACE_ID`。再次部署会保留运行目录中的现有配置。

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
