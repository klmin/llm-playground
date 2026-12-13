"""문서를 검색 단위(청크)로 쪼갠다. 외부 의존 없는 순수 함수라 테스트하기 쉽다."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

# 청크를 자를 때 이 순서로 자연스러운 경계를 찾는다
_SEPARATORS = ("\n\n", "\n", ". ", " ")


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
    page: int | None = None  # 이 청크가 나온 쪽 (인용을 "문서 p.3"처럼 보여 준다)

    @property
    def id(self) -> str:
        return f"{self.source}#{self.index}"


def split_text(text: str, size: int = 400, overlap: int = 80) -> list[str]:
    """text를 최대 size 글자짜리 조각으로 나눈다.

    이웃한 조각은 overlap 글자 정도 겹친다. 경계에 걸친 문장이 양쪽 조각에 모두 들어가
    검색에서 빠지지 않게 하려는 것. 끝부분(마지막 20%)에서 문단·줄·문장·공백 경계를 찾아 자른다.
    """
    if size <= 0:
        raise ValueError("size는 1 이상이어야 합니다")
    if not 0 <= overlap < size:
        raise ValueError("overlap은 0 이상, size 미만이어야 합니다")

    text = text.strip()
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = _find_break(text, start + size - size // 5, end)
            if cut is not None:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        # 항상 앞으로 나아가게 한다 (overlap이 커도 무한 루프에 빠지지 않게)
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(text: str, source: str, size: int = 400, overlap: int = 80) -> list[Chunk]:
    return chunk_pages([Page(text)], source, size, overlap)


def chunk_pages(
    pages: Iterable[Page], source: str, size: int = 400, overlap: int = 80
) -> list[Chunk]:
    """쪽마다 쪼개 청크가 쪽을 넘지 않게 한다. 청크 번호는 문서 전체에서 이어 센다
    (이웃 청크를 이어 붙일 때 쪽이 바뀌어도 순서가 맞게)"""
    pieces = [(t, page.number) for page in pages for t in split_text(page.text, size, overlap)]
    return [Chunk(t, source, i, n) for i, (t, n) in enumerate(pieces)]


def _find_break(text: str, lo: int, hi: int) -> int | None:
    for sep in _SEPARATORS:
        i = text.rfind(sep, lo, hi)
        if i != -1:
            return i + len(sep)
    return None
