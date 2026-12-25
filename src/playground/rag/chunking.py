"""문서를 검색 단위(청크)로 쪼갠다. 외부 의존 없는 순수 함수라 테스트하기 쉽다."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate

# 청크를 자를 때 이 순서로 자연스러운 경계를 찾는다
_SEPARATORS = ("\n\n", "\n", ". ", " ")

# 쪽을 이을 때 사이에 넣는 글. 쪽 끝은 대개 문단 끝이 아니라 줄 끝이라 줄바꿈 하나로 잇는다
# (문단 경계 "\n\n"으로 이으면 청크가 다시 쪽 경계에서 잘리기 쉽다)
PAGE_BREAK = "\n"

# 구절을 나누는 자리. "3.5"나 "p.3"에서 끊지 않게 공백이 이어지는 문장 끝만 본다
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
PASSAGE_SIZE = 70


@dataclass(frozen=True)
class Page:
    """문서에서 읽은 글 한 덩어리. PDF는 쪽마다 하나, 쪽이 없는 형식은 문서 전체가 하나"""

    text: str
    number: int | None = None  # 1부터 세는 쪽 번호 (쪽이 없는 형식이면 None)


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int
    page: int | None = None  # 이 청크가 시작한 쪽 (인용을 "문서 p.3"처럼 보여 준다)
    last_page: int | None = None  # 이 청크가 끝난 쪽 (쪽을 넘으면 "문서 p.3-4")

    @property
    def id(self) -> str:
        return f"{self.source}#{self.index}"


def split_text(text: str, size: int = 400, overlap: int = 80) -> list[str]:
    """text를 최대 size 글자짜리 조각으로 나눈다.

    이웃한 조각은 overlap 글자 정도 겹친다. 경계에 걸친 문장이 양쪽 조각에 모두 들어가
    검색에서 빠지지 않게 하려는 것. 끝부분(마지막 20%)에서 문단·줄·문장·공백 경계를 찾아 자른다.
    """
    return [text[a:b] for a, b in _spans(text, size, overlap)]


def _spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """split_text가 자르는 자리 (text 안의 [시작, 끝), 앞뒤 공백을 뺀 자리)"""
    if size <= 0:
        raise ValueError("size는 1 이상이어야 합니다")
    if not 0 <= overlap < size:
        raise ValueError("overlap은 0 이상, size 미만이어야 합니다")

    first = len(text) - len(text.lstrip())
    n = len(text.rstrip())
    spans: list[tuple[int, int]] = []
    start = first
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = _find_break(text, start + size - size // 5, end)
            if cut is not None:
                end = cut
        piece = text[start:end]
        if piece.strip():
            a = start + len(piece) - len(piece.lstrip())
            spans.append((a, a + len(piece.strip())))
        if end >= n:
            break
        # 항상 앞으로 나아가게 한다 (overlap이 커도 무한 루프에 빠지지 않게)
        start = max(end - overlap, start + 1)
    return spans


def passages(text: str, size: int = PASSAGE_SIZE) -> list[str]:
    """청크를 문장 한두 개짜리 구절로 나눈다. 짧은 문장은 size 글자까지 이어 붙인다.

    청크 하나에 여러 규정이 들어 있으면 임베딩이 섞여 어느 질문과도 멀어진다. 그래서 찾을 때는
    구절로 찾고 LLM에는 청크를 준다. 긴 문장은 자르지 않는다. 하나로 끝나면 청크와 같으므로 비운다.
    """
    result: list[str] = []
    for sentence in filter(None, map(str.strip, _SENTENCE_END.split(text))):
        if result and len(result[-1]) + 1 + len(sentence) <= size:
            result[-1] += f" {sentence}"
        else:
            result.append(sentence)
    return result if len(result) > 1 else []


def chunk_document(text: str, source: str, size: int = 400, overlap: int = 80) -> list[Chunk]:
    return chunk_pages([Page(text)], source, size, overlap)


def chunk_pages(
    pages: Iterable[Page], source: str, size: int = 400, overlap: int = 80
) -> list[Chunk]:
    """쪽을 PAGE_BREAK로 이어 한 흐름으로 쪼갠다. 쪽마다 따로 쪼개면 쪽 경계에서 한 주제가
    갈리고 쪽 끝마다 짧은 청크가 남는다(작은 종이의 PDF). 청크에는 시작·끝 쪽을 남긴다"""
    pages = list(pages)
    text = PAGE_BREAK.join(page.text for page in pages)
    # 이은 글에서 쪽마다 시작하는 자리
    starts = list(accumulate((len(p.text) + len(PAGE_BREAK) for p in pages[:-1]), initial=0))

    def page_at(offset: int) -> int | None:
        return pages[bisect_right(starts, offset) - 1].number

    spans = _spans(text, size, overlap)
    return [
        Chunk(text[a:b], source, i, page_at(a), page_at(b - 1)) for i, (a, b) in enumerate(spans)
    ]


def _find_break(text: str, lo: int, hi: int) -> int | None:
    for sep in _SEPARATORS:
        i = text.rfind(sep, lo, hi)
        if i != -1:
            return i + len(sep)
    return None
