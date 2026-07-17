# 原始消息窗口与历史召回

`memoryService` 的 `POST /v1/context` V2 响应提供两个结构化短期记忆字段：

- `recent_window`：当前 thread 的连续消息窗口；调用方未传 thread 字段时，自动使用当前 channel 时间线。
- `recalled_messages`：根据当前指令从连续窗口之前召回的原始消息。memoryService 内部仍使用锚点和相邻消息 span 保持对话连续性，但接口只返回去重后的消息，不暴露评分、命中词和选择原因。

该能力由 `memory_service.message_retrieval.retrieve_message_context()` 独立提供，不使用大模型或向量模型。检索路径为 SQLite 索引过滤 + FTS5/BM25 候选排序 + scope 隔离 + token/message 预算裁剪。FTS 不可用或检索损坏时，服务降级为仅返回 `recent_window`，不影响长期记忆。

## 兼容行为

- `thread_id`、`root_message_id` 均为可选字段。
- 当前 semantic-schedule 不传新增字段时，`scope_type` 为 `channel_timeline`。
- memoryService 保留已有 thread/root 存储和检索字段；当前 semantic-schedule 不传递这些字段，因此使用 `channel_timeline` scope。
- V2 不返回 `context`、`recent_messages`、`current_message` 或 `diagnostics`。
- semantic-schedule 使用 `memories + recent_window + recalled_messages + 当前用户指令` 组装 agent JSON prompt。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\evaluate_message_retrieval.py
```

数据集评估报告默认写入 `out/message_retrieval_dataset_report.json`。
