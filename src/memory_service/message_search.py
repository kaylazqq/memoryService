from __future__ import annotations

import re


_ASCII_TERM_RE = re.compile(r"[a-z0-9][a-z0-9_./:@+-]{1,}", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_SPACE_RE = re.compile(r"\s+")
_ROUTING_MENTION_RE = re.compile(
    r"(?<![a-z0-9_.+-])@[a-z0-9][a-z0-9_.-]*",
    re.IGNORECASE,
)

_STOP_TERMS = {
    "agent",
    "the",
    "this",
    "that",
    "with",
    "from",
    "please",
    "帮忙",
    "一下",
    "这个",
    "那个",
    "我们",
    "你们",
    "他们",
    "前面",
    "上面",
    "按照",
    "需要",
    "进行",
}

_LOW_INFORMATION_PHRASES = {
    "什么",
    "有什么",
    "有什么区别",
    "有什么不同",
    "怎么",
    "怎么样",
    "如何",
    "区别",
    "不同",
    "帮忙",
    "一下",
    "做个",
    "做一个",
    "表格",
    "请问",
    "告诉我",
    "看看",
    "这个",
    "这些",
    "那些",
    "当前",
    "现在",
    "上面",
    "前面",
    "基于",
    "直接",
}


def _low_information_terms() -> set[str]:
    terms = set(_LOW_INFORMATION_PHRASES)
    for phrase in _LOW_INFORMATION_PHRASES:
        for size in (3, 2):
            for index in range(max(len(phrase) - size + 1, 0)):
                terms.add(phrase[index : index + size])
    return terms


_LOW_INFORMATION_TERMS = _low_information_terms()

_LOW_INFORMATION_CONNECTORS = {
    "请",
    "帮",
    "做",
    "给",
    "问",
    "看",
    "说",
    "弄",
    "个",
    "下",
    "我",
    "你",
    "表",
    "格",
}
_LOW_INFORMATION_CONNECTORS.update(
    character
    for phrase in (*_STOP_TERMS, *_LOW_INFORMATION_PHRASES)
    if _CJK_RUN_RE.fullmatch(phrase)
    for character in phrase
)


def _is_low_information_sequence(value: str) -> bool:
    if value in _LOW_INFORMATION_TERMS or value in _STOP_TERMS:
        return True
    units = (*_LOW_INFORMATION_PHRASES, *_LOW_INFORMATION_CONNECTORS)
    reachable = [False] * (len(value) + 1)
    reachable[0] = True
    for start in range(len(value)):
        if not reachable[start]:
            continue
        for unit in units:
            if value.startswith(unit, start):
                reachable[start + len(unit)] = True
    return reachable[-1]


def search_term_weight(term: str) -> float:
    value = (term or "").strip().lower()
    if not value or _is_low_information_sequence(value):
        return 0.0
    if _CJK_RUN_RE.fullmatch(value):
        if len(value) >= 4:
            return 4.0
        if len(value) == 3:
            return 3.0
        return 2.0
    if _ASCII_TERM_RE.fullmatch(value):
        return 3.0
    return 1.0


def extract_search_terms(text: str, *, max_terms: int = 64) -> list[str]:
    """Extract deterministic FTS terms without an embedding or language model."""
    normalized = _SPACE_RE.sub(" ", strip_routing_mentions(text).strip().lower())
    if not normalized:
        return []

    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        value = term.strip("._/:@+-")
        if len(value) < 2 or search_term_weight(value) <= 0 or value in seen:
            return
        seen.add(value)
        terms.append(value)

    for match in _ASCII_TERM_RE.finditer(normalized):
        add(match.group(0))

    cjk_term_groups: list[list[str]] = []
    for match in _CJK_RUN_RE.finditer(normalized):
        run = match.group(0)
        group: list[str] = []
        if 2 <= len(run) <= 8:
            group.append(run)
        for size in (3, 2):
            if len(run) < size:
                continue
            for index in range(len(run) - size + 1):
                group.append(run[index : index + size])
        cjk_term_groups.append(group)

    index = 0
    while cjk_term_groups and len(terms) < max(int(max_terms), 1):
        added_in_round = False
        for group in cjk_term_groups:
            if index < len(group):
                add(group[index])
                added_in_round = True
                if len(terms) >= max(int(max_terms), 1):
                    break
        if not added_in_round:
            break
        index += 1

    return terms[: max(int(max_terms), 1)]


def strip_routing_mentions(text: str) -> str:
    """Remove IM @agent routing tokens before semantic memory retrieval."""
    return _SPACE_RE.sub(" ", _ROUTING_MENTION_RE.sub(" ", text or "")).strip()


def build_search_document(text: str) -> str:
    return " ".join(extract_search_terms(text, max_terms=256))


def build_fts_query(terms: list[str]) -> str:
    safe = [f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms if term]
    return " OR ".join(safe)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_count = len(_CJK_RUN_RE.findall(text))
    cjk_chars = sum(len(item) for item in _CJK_RUN_RE.findall(text))
    non_cjk = max(len(text) - cjk_chars, 0)
    return max(cjk_chars + (non_cjk + 3) // 4 + cjk_count, 1)
