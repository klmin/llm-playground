"""리랭킹 순서 (가짜 점수 함수로, 모델·네트워크 없음)."""

import pytest

from playground.rag import rerank as rr
from playground.rag.store import Hit


def hits(*texts: str) -> list[Hit]:
    return [Hit(t, "a.md", distance=0.1 * n, index=n, id=f"a#{n}") for n, t in enumerate(texts)]


def by_length(query: str, texts: list[str]) -> list[float]:
    return [float(len(t)) for t in texts]


def test_점수_순으로_다시_정렬하고_k개만_돌려준다():
    got = rr.rerank("q", hits("짧", "아주 긴 청크", "중간 청크"), k=2, scorer=by_length)
    assert [h.text for h in got] == ["아주 긴 청크", "중간 청크"]
    assert [h.score for h in got] == [7.0, 5.0]
    # 리랭킹은 순서와 점수만 바꾸고 출처·위치는 그대로 둔다
    assert got[0].id == "a#1" and got[0].index == 1 and got[0].distance == pytest.approx(0.1)


def test_점수가_같으면_1차_검색_순서를_지킨다():
    got = rr.rerank("q", hits("가", "나", "다"), k=3, scorer=lambda q, ts: [1.0] * len(ts))
    assert [h.text for h in got] == ["가", "나", "다"]


def test_후보가_없거나_k가_0이면_점수_함수를_부르지_않는다():
    def boom(q, ts):
        raise AssertionError("불리면 안 된다")

    assert rr.rerank("q", [], k=4, scorer=boom) == []
    assert rr.rerank("q", hits("가"), k=0, scorer=boom) == []


def test_점수_개수가_후보_수와_다르면_막는다():
    with pytest.raises(ValueError, match="점수 개수"):
        rr.rerank("q", hits("가", "나"), k=2, scorer=lambda q, ts: [1.0])
