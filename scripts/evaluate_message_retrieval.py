from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from memory_service.message_retrieval import (  # noqa: E402
    MessageRetrievalPolicy,
    retrieve_message_context,
)
from memory_service.session_store import SessionStore  # noqa: E402


DEFAULT_DATASET = (
    PROJECT_ROOT.parent
    / "dataSet"
    / "product_positioning"
    / "generated"
    / "im_multi_agent_context_cases.jsonl"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "out" / "message_retrieval_dataset_report.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate deterministic recent-window and historical-span retrieval."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recent-limit", type=int, default=4)
    parser.add_argument("--span-limit", type=int, default=4)
    args = parser.parse_args()

    cases = _read_cases(args.dataset)
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix="memory-retrieval-eval-",
        ignore_cleanup_errors=True,
    ) as temp_dir:
        for index, case in enumerate(cases):
            results.append(
                _evaluate_case(
                    case,
                    db_path=Path(temp_dir) / f"case-{index}.sqlite3",
                    recent_limit=args.recent_limit,
                    span_limit=args.span_limit,
                )
            )
        guardrails = _evaluate_guardrails(Path(temp_dir))

    latencies = [item["latency_ms"] for item in results]
    summary = {
        "dataset": str(args.dataset.resolve()),
        "case_count": len(results),
        "passed_case_count": sum(1 for item in results if item["passed"]),
        "pass_rate": _ratio(sum(1 for item in results if item["passed"]), len(results)),
        "mean_keyword_hit_ratio": _mean(
            [item["keyword_hit_ratio"] for item in results]
        ),
        "mean_historical_keyword_hit_ratio": _mean(
            [item["historical_keyword_hit_ratio"] for item in results]
        ),
        "mean_evidence_message_recall": _mean(
            [item["evidence_message_recall"] for item in results]
        ),
        "mean_irrelevant_message_ratio": _mean(
            [item["irrelevant_message_ratio"] for item in results]
        ),
        "latency_ms_mean": round(statistics.fmean(latencies), 3) if latencies else 0.0,
        "latency_ms_p95": _percentile(latencies, 0.95),
        "policy": {
            "recent_message_limit": args.recent_limit,
            "recalled_span_limit": args.span_limit,
            "new_request_fields_passed": False,
            "retrieval_model": "deterministic_fts5_no_llm_no_embedding",
        },
        "guardrail_case_count": len(guardrails),
        "guardrail_passed_case_count": sum(
            1 for item in guardrails if item["passed"]
        ),
    }
    report = {"summary": summary, "cases": results, "guardrails": guardrails}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report={args.output.resolve()}")
    return 0 if (
        summary["passed_case_count"] == summary["case_count"]
        and summary["guardrail_passed_case_count"] == summary["guardrail_case_count"]
    ) else 1


def _evaluate_guardrails(temp_dir: Path) -> list[dict[str, Any]]:
    query = "这三家电子屏厂商在市场占有率上有什么区别，帮忙做个表格"
    results: list[dict[str, Any]] = []

    negative_store = SessionStore(temp_dir / "guardrail-negative.sqlite3")
    negative_messages = [
        ("old-schedule", "我今晚有什么事情"),
        ("old-color", "我喜欢什么颜色"),
        ("old-generic-task", "请帮忙做个表格"),
        ("recent-project", "大家注意我们要做电子屏项目"),
        ("recent-question", "当前市面 top 3 的电子屏厂商是哪几个"),
        ("recent-answer", "三家厂商是三星电子、LG Display 和京东方"),
        ("current", query),
    ]
    _seed_guardrail_messages(negative_store, negative_messages)
    negative_result = retrieve_message_context(
        negative_store,
        channel_id="guardrail-channel",
        current_message_id="current",
        current_content=query,
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )
    results.append(
        {
            "case_id": "reject_generic_question_history",
            "expected_recalled_message_ids": [],
            "actual_recalled_message_ids": sorted(
                {
                    message.message_id
                    for span in negative_result.recalled_message_spans
                    for message in span.messages
                }
            ),
            "passed": not negative_result.recalled_message_spans,
            "diagnostics": negative_result.diagnostics,
        }
    )

    mention_store = SessionStore(temp_dir / "guardrail-routing-mention.sqlite3")
    mention_messages = [
        ("old-agent", "myhermes answered an unrelated request"),
        *[(f"noise-{index}", f"ordinary message {index}") for index in range(6)],
        ("current", "@myhermes End-to-end check E2E-V2-20260716-1248"),
    ]
    _seed_guardrail_messages(mention_store, mention_messages)
    mention_result = retrieve_message_context(
        mention_store,
        channel_id="guardrail-channel",
        current_message_id="current",
        current_content="@myhermes End-to-end check E2E-V2-20260716-1248",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )
    results.append(
        {
            "case_id": "ignore_agent_routing_mention",
            "expected_recalled_message_ids": [],
            "actual_recalled_message_ids": sorted(
                {
                    message.message_id
                    for span in mention_result.recalled_message_spans
                    for message in span.messages
                }
            ),
            "passed": not mention_result.recalled_message_spans,
            "diagnostics": mention_result.diagnostics,
        }
    )

    positive_store = SessionStore(temp_dir / "guardrail-positive.sqlite3")
    positive_messages = [
        ("market-overview", "电子屏厂商市场占有率资料包含三星、京东方和LG Display"),
        ("market-samsung", "三星电子显示面板全球市场占有率排名领先"),
        ("market-boe", "京东方和LG Display的面板出货量及市场份额需要对比"),
        *[(f"noise-{index}", f"普通群聊消息 {index}") for index in range(6)],
        ("current", query),
    ]
    _seed_guardrail_messages(positive_store, positive_messages)
    positive_result = retrieve_message_context(
        positive_store,
        channel_id="guardrail-channel",
        current_message_id="current",
        current_content=query,
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )
    positive_ids = {
        message.message_id
        for span in positive_result.recalled_message_spans
        for message in span.messages
    }
    expected_positive_ids = {"market-overview", "market-samsung", "market-boe"}
    results.append(
        {
            "case_id": "keep_specific_market_share_history",
            "expected_recalled_message_ids": sorted(expected_positive_ids),
            "actual_recalled_message_ids": sorted(positive_ids),
            "evidence_recall": _ratio(
                len(positive_ids & expected_positive_ids),
                len(expected_positive_ids),
            ),
            "passed": expected_positive_ids.issubset(positive_ids),
            "diagnostics": positive_result.diagnostics,
        }
    )

    numeric_store = SessionStore(temp_dir / "guardrail-numeric.sqlite3")
    numeric_messages = [
        ("port-config", "蓝区服务监听端口是 9000"),
        *[(f"noise-{index}", f"普通群聊消息 {index}") for index in range(6)],
        ("current", "9000"),
    ]
    _seed_guardrail_messages(numeric_store, numeric_messages)
    numeric_result = retrieve_message_context(
        numeric_store,
        channel_id="guardrail-channel",
        current_message_id="current",
        current_content="9000",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )
    numeric_ids = {
        message.message_id
        for span in numeric_result.recalled_message_spans
        for message in span.messages
    }
    results.append(
        {
            "case_id": "keep_numeric_identifier_history",
            "expected_recalled_message_ids": ["port-config"],
            "actual_recalled_message_ids": sorted(numeric_ids),
            "passed": "port-config" in numeric_ids,
            "diagnostics": numeric_result.diagnostics,
        }
    )

    disagreement_store = SessionStore(temp_dir / "guardrail-disagreement.sqlite3")
    disagreement_messages = [
        ("disagreement", "我不同意这个部署方案"),
        *[(f"noise-{index}", f"普通群聊消息 {index}") for index in range(6)],
        ("current", "他为什么不同意这个部署方案"),
    ]
    _seed_guardrail_messages(disagreement_store, disagreement_messages)
    disagreement_result = retrieve_message_context(
        disagreement_store,
        channel_id="guardrail-channel",
        current_message_id="current",
        current_content="他为什么不同意这个部署方案",
        policy=MessageRetrievalPolicy(recent_message_limit=3),
    )
    disagreement_ids = {
        message.message_id
        for span in disagreement_result.recalled_message_spans
        for message in span.messages
    }
    results.append(
        {
            "case_id": "preserve_meaningful_embedded_phrase",
            "expected_recalled_message_ids": ["disagreement"],
            "actual_recalled_message_ids": sorted(disagreement_ids),
            "passed": "disagreement" in disagreement_ids,
            "diagnostics": disagreement_result.diagnostics,
        }
    )
    return results


def _seed_guardrail_messages(
    store: SessionStore,
    messages: list[tuple[str, str]],
) -> None:
    for message_id, content in messages:
        store.upsert_message(
            channel_id="guardrail-channel",
            team_id="guardrail-team",
            session_id="guardrail-session",
            message_id=message_id,
            actor_id="guardrail-user",
            assistant_id="guardrail-agent",
            role="user",
            content=content,
            message_time="2026-07-15T10:00:00+08:00",
            meta="{}",
        )


def _evaluate_case(
    case: dict[str, Any],
    *,
    db_path: Path,
    recent_limit: int,
    span_limit: int,
) -> dict[str, Any]:
    store = SessionStore(db_path)
    messages = case.get("messages") or []
    for message in messages:
        meta = message.get("meta") or {}
        store.upsert_message(
            channel_id=case["channel_id"],
            team_id=case["team_id"],
            session_id=f"eval-{case['case_id']}",
            message_id=message["message_id"],
            actor_id=message["actor_id"],
            assistant_id=message.get("assistant_id") or case.get("assistant_id"),
            role=message.get("role", "user"),
            content=message["content"],
            message_time=message.get("timestamp") or "",
            meta=json.dumps(meta, ensure_ascii=False),
            author_name=message["actor_id"],
        )

    trigger = case["trigger"]
    store.upsert_message(
        channel_id=case["channel_id"],
        team_id=case["team_id"],
        session_id=f"eval-{case['case_id']}",
        message_id=trigger["message_id"],
        actor_id=trigger["actor_id"],
        assistant_id=case.get("assistant_id"),
        role="user",
        content=trigger["content"],
        message_time=trigger.get("timestamp") or "",
        meta=json.dumps(trigger.get("meta") or {}, ensure_ascii=False),
        author_name=trigger["actor_id"],
    )

    started = time.perf_counter()
    result = retrieve_message_context(
        store,
        channel_id=case["channel_id"],
        current_message_id=trigger["message_id"],
        current_content=trigger["content"],
        policy=MessageRetrievalPolicy(
            recent_message_limit=recent_limit,
            recalled_span_limit=span_limit,
        ),
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    recent_ids = {item.message_id for item in result.recent_window.messages}
    recalled_ids = {
        message.message_id
        for span in result.recalled_message_spans
        for message in span.messages
    }
    all_ids = recent_ids | recalled_ids
    message_by_id = {item["message_id"]: item for item in messages}
    selected_text = "\n".join(
        message_by_id[item]["content"] for item in all_ids if item in message_by_id
    )
    recalled_text = "\n".join(
        message_by_id[item]["content"] for item in recalled_ids if item in message_by_id
    )

    keywords = _expected_keywords(case)
    evidence_ids = {
        message["message_id"]
        for message in messages
        if any(keyword.lower() in message["content"].lower() for keyword in keywords)
    }
    hit_keywords = [keyword for keyword in keywords if keyword.lower() in selected_text.lower()]
    historical_keywords = [
        keyword for keyword in keywords if keyword.lower() in recalled_text.lower()
    ]
    relevant_selected = all_ids & evidence_ids
    irrelevant_selected = all_ids - evidence_ids
    min_keyword_ratio = float(
        (case.get("scoring") or {}).get("min_keyword_hit_ratio", 0.35)
    )
    keyword_hit_ratio = _ratio(len(hit_keywords), len(keywords))
    evidence_recall = _ratio(len(relevant_selected), len(evidence_ids))
    irrelevant_ratio = _ratio(len(irrelevant_selected), len(all_ids))
    passed = (
        keyword_hit_ratio >= min_keyword_ratio
        and bool(result.recalled_message_spans)
        and latency_ms < 100.0
    )
    return {
        "case_id": case["case_id"],
        "message_count": len(messages),
        "recent_message_ids": sorted(recent_ids),
        "recalled_message_ids": sorted(recalled_ids),
        "recalled_span_count": len(result.recalled_message_spans),
        "expected_keyword_count": len(keywords),
        "hit_keyword_count": len(hit_keywords),
        "keyword_hit_ratio": keyword_hit_ratio,
        "historical_keyword_hit_ratio": _ratio(len(historical_keywords), len(keywords)),
        "evidence_message_count": len(evidence_ids),
        "evidence_message_recall": evidence_recall,
        "irrelevant_message_ratio": irrelevant_ratio,
        "latency_ms": latency_ms,
        "minimum_keyword_hit_ratio": min_keyword_ratio,
        "passed": passed,
        "diagnostics": result.diagnostics,
    }


def _expected_keywords(case: dict[str, Any]) -> list[str]:
    keywords: list[str] = []
    for items in (case.get("expected_memories") or {}).values():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            keywords.extend(str(value) for value in item.get("keywords") or [] if value)
    return list(dict.fromkeys(keywords))


def _read_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 1.0


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * percentile), len(ordered) - 1)
    return round(ordered[index], 3)


if __name__ == "__main__":
    raise SystemExit(main())
