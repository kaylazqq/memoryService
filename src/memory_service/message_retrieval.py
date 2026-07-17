from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

from .message_search import estimate_tokens, extract_search_terms, search_term_weight
from .models import RecentWindow, RecalledMessageSpan, RetrievedMessage
from .session_store import RecentMessage, SessionStore


@dataclass(frozen=True)
class MessageRetrievalPolicy:
    recent_message_limit: int = 12
    recent_token_budget: int = 1800
    recalled_span_limit: int = 4
    recalled_token_budget: int = 2200
    candidate_limit: int = 48
    neighbor_before: int = 1
    neighbor_after: int = 2
    minimum_weighted_coverage: float = 0.01
    minimum_matched_weight: float = 2.0


@dataclass(frozen=True)
class MessageRetrievalResult:
    recent_window: RecentWindow
    recalled_message_spans: list[RecalledMessageSpan]
    recalled_messages: list[RetrievedMessage]
    diagnostics: dict[str, object]


def retrieve_message_context(
    store: SessionStore,
    *,
    channel_id: str,
    current_content: str,
    current_message_id: str | None = None,
    thread_id: str | None = None,
    root_message_id: str | None = None,
    policy: MessageRetrievalPolicy | None = None,
) -> MessageRetrievalResult:
    """Return a contiguous current window plus relevant historical raw-message spans."""
    started = time.perf_counter()
    selected_policy = policy or MessageRetrievalPolicy()
    effective_thread_id = thread_id or root_message_id
    scope_type = "thread" if effective_thread_id else "channel_timeline"
    scope_id = effective_thread_id or channel_id

    current = (
        store.message_by_id(channel_id, current_message_id)
        if current_message_id
        else None
    )
    before_seq = current.seq if current else None
    window_candidates = store.message_window(
        channel_id=channel_id,
        before_seq=before_seq,
        exclude_message_id=current_message_id,
        thread_id=effective_thread_id,
        limit=max(selected_policy.recent_message_limit * 3, 1),
    )
    recent_rows, recent_truncated = _take_newest_with_budget(
        window_candidates,
        message_limit=selected_policy.recent_message_limit,
        token_budget=selected_policy.recent_token_budget,
    )
    recent_ids = {item.message_id for item in recent_rows}
    historical_before_seq = min((item.seq for item in recent_rows), default=before_seq)

    terms = extract_search_terms(current_content)
    retrieval_error: str | None = None
    try:
        candidates = store.search_messages(
            channel_id=channel_id,
            terms=terms,
            before_seq=historical_before_seq,
            exclude_message_ids=recent_ids
            | ({current_message_id} if current_message_id else set()),
            thread_id=effective_thread_id,
            limit=selected_policy.candidate_limit,
        )
    except sqlite3.DatabaseError as exc:
        candidates = []
        retrieval_error = f"fts_search_failed: {exc}"

    spans: list[RecalledMessageSpan] = []
    span_message_ids: set[str] = set()
    recalled_tokens = 0
    query_weight = sum(search_term_weight(term) for term in terms)
    rejected_candidate_count = 0
    for rank, (anchor, fts_rank, matched_terms) in enumerate(candidates, start=1):
        matched_weight = sum(search_term_weight(term) for term in matched_terms)
        weighted_coverage = matched_weight / max(query_weight, 1.0)
        adaptive_minimum_weight = min(
            5.0,
            max(
                selected_policy.minimum_matched_weight,
                query_weight * selected_policy.minimum_weighted_coverage,
            ),
        )
        if (
            matched_weight < adaptive_minimum_weight
            or weighted_coverage < selected_policy.minimum_weighted_coverage
        ):
            rejected_candidate_count += 1
            continue
        neighbors = store.message_neighbors(
            channel_id=channel_id,
            anchor_seq=anchor.seq,
            thread_id=effective_thread_id,
            before=selected_policy.neighbor_before,
            after=selected_policy.neighbor_after,
        )
        scoped_rows = [
            row
            for row in neighbors
            if row.message_id not in recent_ids
            and row.message_id != current_message_id
        ]
        overlapping_span = next(
            (
                span
                for span in spans
                if {item.message_id for item in span.messages}
                & {row.message_id for row in scoped_rows}
            ),
            None,
        )
        if overlapping_span is None and len(spans) >= selected_policy.recalled_span_limit:
            continue
        rows = [row for row in scoped_rows if row.message_id not in span_message_ids]
        if not rows:
            if overlapping_span is not None:
                overlapping_span.matched_terms = list(
                    dict.fromkeys([*overlapping_span.matched_terms, *matched_terms])
                )[:12]
            continue
        span_tokens = sum(estimate_tokens(row.content) for row in rows)
        if spans and recalled_tokens + span_tokens > selected_policy.recalled_token_budget:
            continue
        if not spans and span_tokens > selected_policy.recalled_token_budget:
            rows = _take_oldest_with_budget(rows, selected_policy.recalled_token_budget)
            span_tokens = sum(estimate_tokens(row.content) for row in rows)
        if not rows:
            continue

        rank_component = 1.0 / rank
        specificity = min(matched_weight / max(len(matched_terms) * 4.0, 1.0), 1.0)
        score = round(
            0.65 * weighted_coverage
            + 0.25 * specificity
            + 0.10 * rank_component,
            6,
        )
        messages = [_to_retrieved_message(row) for row in rows]
        if overlapping_span is not None:
            merged_messages = [*overlapping_span.messages, *messages]
            merged_messages.sort(key=lambda item: item.seq)
            overlapping_span.messages = merged_messages
            overlapping_span.estimated_tokens += span_tokens
            overlapping_span.matched_terms = list(
                dict.fromkeys([*overlapping_span.matched_terms, *matched_terms])
            )[:12]
            overlapping_span.score = max(overlapping_span.score, score)
            overlapping_span.selection_reason = (
                "keyword_fts5_with_scope_neighbor_expansion_and_overlap_merge"
            )
        else:
            spans.append(RecalledMessageSpan(
                span_id=f"{scope_type}:{anchor.message_id}",
                anchor_message_id=anchor.message_id,
                scope_type=scope_type,
                scope_id=scope_id,
                score=score,
                matched_terms=matched_terms,
                selection_reason="keyword_fts5_with_scope_and_neighbor_expansion",
                messages=messages,
                estimated_tokens=span_tokens,
            ))
        span_message_ids.update(item.message_id for item in rows)
        recalled_tokens += span_tokens

    recent_messages = [_to_retrieved_message(row) for row in recent_rows]
    recalled_messages = flatten_recalled_messages(
        spans,
        recent_message_ids=recent_ids,
        current_message_id=current_message_id,
    )
    recent_tokens = sum(estimate_tokens(row.content) for row in recent_rows)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    return MessageRetrievalResult(
        recent_window=RecentWindow(
            scope_type=scope_type,
            scope_id=scope_id,
            messages=recent_messages,
            message_count=len(recent_messages),
            estimated_tokens=recent_tokens,
            truncated=recent_truncated,
        ),
        recalled_message_spans=spans,
        recalled_messages=recalled_messages,
        diagnostics={
            "message_retrieval_mode": "recent_window_plus_keyword_spans",
            "message_retrieval_scope": scope_type,
            "message_retrieval_query_term_count": len(terms),
            "message_retrieval_candidate_count": len(candidates),
            "message_retrieval_rejected_candidate_count": rejected_candidate_count,
            "message_retrieval_recalled_span_count": len(spans),
            "message_retrieval_elapsed_ms": elapsed_ms,
            "message_retrieval_fts_available": store.fts_available,
            "message_retrieval_error": retrieval_error,
        },
    )


def flatten_recalled_messages(
    spans: list[RecalledMessageSpan],
    *,
    recent_message_ids: set[str] | None = None,
    current_message_id: str | None = None,
) -> list[RetrievedMessage]:
    """Project internal recall spans into the public message-only contract.

    Span order is retrieval-priority order and message order inside a span is
    chronological.  The public response intentionally omits scores, matched
    terms, anchors, and selection reasons because those are retrieval-engine
    implementation details.
    """

    excluded = set(recent_message_ids or set())
    if current_message_id:
        excluded.add(current_message_id)
    selected: list[RetrievedMessage] = []
    seen = set(excluded)
    for span in spans:
        for message in sorted(span.messages, key=lambda item: item.seq):
            if message.message_id in seen:
                continue
            seen.add(message.message_id)
            selected.append(message)
    return selected


def _take_newest_with_budget(
    rows: list[RecentMessage],
    *,
    message_limit: int,
    token_budget: int,
) -> tuple[list[RecentMessage], bool]:
    selected: list[RecentMessage] = []
    tokens = 0
    for row in reversed(rows):
        row_tokens = estimate_tokens(row.content)
        if selected and (len(selected) >= message_limit or tokens + row_tokens > token_budget):
            break
        selected.append(row)
        tokens += row_tokens
    selected.reverse()
    return selected, len(selected) < len(rows)


def _take_oldest_with_budget(rows: list[RecentMessage], token_budget: int) -> list[RecentMessage]:
    selected: list[RecentMessage] = []
    tokens = 0
    for row in rows:
        row_tokens = estimate_tokens(row.content)
        if selected and tokens + row_tokens > token_budget:
            break
        selected.append(row)
        tokens += row_tokens
    return selected


def _to_retrieved_message(row: RecentMessage) -> RetrievedMessage:
    try:
        meta = json.loads(row.meta) if row.meta else {}
    except (TypeError, ValueError):
        meta = {}
    return RetrievedMessage(
        message_id=row.message_id,
        seq=row.seq,
        channel_id=row.channel_id,
        team_id=row.team_id,
        thread_id=row.thread_id,
        root_message_id=row.root_message_id,
        actor_id=row.actor_id,
        author=row.author_name or meta.get("author_name") or row.actor_id,
        assistant_id=row.assistant_id,
        role=row.role,
        time=row.message_time,
        content=row.content,
    )
