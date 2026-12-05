"""문서를 검색 단위(청크)로 쪼갠다. 외부 의존 없는 순수 함수라 테스트하기 쉽다."""

from __future__ import annotations

from dataclasses import dataclass

# 청크를 자를 때 이 순서로 자연스러운 경계를 찾는다
_SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int

    @property
    def id(self) -> str:
        return f"{self.source}#{self.index}"


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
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


def chunk_document(text: str, source: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    return [Chunk(t, source, i) for i, t in enumerate(split_text(text, size, overlap))]


def _find_break(text: str, lo: int, hi: int) -> int | None:
    for sep in _SEPARATORS:
        i = text.rfind(sep, lo, hi)
        if i != -1:
            return i + len(sep)
    return None
