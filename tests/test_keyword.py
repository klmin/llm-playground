"""키워드 검색(BM25)과 RRF (순수 함수, 외부 의존 없음)."""

import pytest

from playground.rag.keyword import BM25, rrf, tokenize


def test_한글은_두_글자씩_쪼개고_숫자는_따로_둔다():
    assert tokenize("연차는 15일") == ["연차", "차는", "15", "일"]
    assert tokenize("AI 서비스!") == ["ai", "서비", "비스"]
    assert tokenize("") == []


def test_조사가_달라도_같은_단어를_찾는다():
    bm25 = BM25(["병가는 10일이다", "연차가 15일 생긴다"])
    assert [i for i, _ in bm25.top("연차는 며칠?", 2)] == [1]


def test_드문_단어가_겹치는_문서가_먼저_나온다():
    docs = ["출장 신청은 팀장 승인", "해외 출장은 본부장 승인", "출장비 정산은 팀장 확인"]
    ranked = [i for i, _ in BM25(docs).top("본부장 승인 출장", 3)]
    assert ranked[0] == 1


def test_겹치는_단어가_없으면_결과가_없다():
    assert BM25(["연차 규정"]).top("보안 교육", 5) == []


def test_빈_문서와_빈_목록도_처리한다():
    assert BM25([]).top("연차", 5) == []
    assert BM25(["", ""]).top("연차", 5) == []
    assert BM25(["연차", ""]).top("연차", 0) == []


def test_두_목록_모두에서_앞쪽인_것이_올라온다():
    fused = rrf([["a", "b", "c"], ["b", "c", "a"]])
    assert [key for key, _ in fused] == ["b", "a", "c"]


def test_한_목록에만_있어도_결과에_남는다():
    fused = dict(rrf([["a"], ["b"]], k=60))
    assert fused == {"a": pytest.approx(1 / 61), "b": pytest.approx(1 / 61)}


def test_같은_목록에서_중복된_키는_처음_순위만_센다():
    assert dict(rrf([["a", "a"]], k=0)) == {"a": 1.0}


def test_빈_목록끼리_합치면_빈_결과():
    assert rrf([[], []]) == []
