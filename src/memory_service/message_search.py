from __future__ import annotations

import re


_ASCII_TERM_RE = re.compile(r"[a-z0-9][a-z0-9_./:@+-]{1,}", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_SPACE_RE = re.compile(r"\s+")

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


def extract_search_terms(text: str, *, max_terms: int = 64) -> list[str]:
    """Extract deterministic FTS terms without an embedding or language model."""
    normalized = _SPACE_RE.sub(" ", (text or "").strip().lower())
    if not normalized:
        return []

    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        value = term.strip("._/:@+-")
        if len(value) < 2 or value in _STOP_TERMS or value in seen:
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
