# 原始消息窗口与历史召回

`memoryService` 在现有 `POST /v1/context` 响应中新增两个结构化字段：

- `recent_window`：当前 thread 的连续消息窗口；调用方未传 thread 字段时，自动使用当前 channel 时间线。
- `recalled_message_spans`：根据当前指令从连续窗口之前的原始消息中检索锚点，并附带锚点前 1 条、后 2 条相邻消息。

该能力由 `memory_service.message_retrieval.retrieve_message_context()` 独立提供，不使用大模型或向量模型。检索路径为 SQLite 索引过滤 + FTS5/BM25 候选排序 + scope 隔离 + token/message 预算裁剪。FTS 不可用或检索损坏时，服务降级为仅返回 `recent_window`，不影响长期记忆和旧 `context` 字段。

## 兼容行为

- `thread_id`、`root_message_id` 均为可选字段。
- 当前 semantic-schedule 不传新增字段时，`scope_type` 为 `channel_timeline`。
- 现有 `context`、`memories`、`recent_messages` 和 `current_message` 保持不变。
- 新增结构化结果不再次拼入旧 `context` 字符串，避免重复历史污染 prompt。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\evaluate_message_retrieval.py
```

数据集评估报告默认写入 `out/message_retrieval_dataset_report.json`。
