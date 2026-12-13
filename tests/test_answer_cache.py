"""답 캐시: 근거·질문이 같을 때만 다시 쓰기, 권한·신선도, TTL, 비슷한 질문 (모델 호출 없음)."""

import pytest

from playground import usage
from playground.rag import ask as rag_ask
from playground.rag import cache as answer_cache
from playground.rag.cache import AnswerCache
from playground.rag.cache_eval import Measured, summarize
from playground.rag.store import Hit


def hit(id_: str, text: str = "내용") -> Hit:
    return Hit(text=text, source=f"docs/{id_}.md", distance=0.1, id=id_, path=f"{id_}.md")


@pytest.fixture
def calls(monkeypatch):
    """모델 대신. 부른 프롬프트를 남기고, 토큰 사용을 기록한다"""
    made: list[str] = []

    def fake_ask(prompt, system):
        made.append(prompt)
        usage.record("claude", "claude-opus-5-5", {"input": 100, "output": 10})
        return f"답 {len(made)} [1]"

    monkeypatch.setattr(rag_ask, "ask", fake_ask)
    return made


@pytest.fixture
def searching(monkeypatch):
    """검색 대신. results[질문]을 돌려준다 (없으면 기본 근거)"""
    results: dict[str, list[Hit]] = {}
    default = [hit("a"), hit("b")]
    monkeypatch.setattr(rag_ask, "search", lambda q, k, mode, **o: results.get(q, default))
    return results


@pytest.fixture
def cache(tmp_path):
    return AnswerCache(str(tmp_path / "cache.db"))


def test_같은_근거로_같은_질문이면_모델을_다시_부르지_않는다(calls, searching, cache):
    first, hits = rag_ask.answer("연차는 며칠이야?", cache=cache)
    again, hits_again = rag_ask.answer("  연차는   며칠이야 ", cache=cache)  # 공백·문장부호만 다름
    assert again == first and len(calls) == 1
    assert [h.id for h in hits_again] == [h.id for h in hits]
    assert cache.last is not None and cache.last.usage["calls"] == 1  # 아낀 호출


def test_캐시를_주지_않으면_쓰지_않는다(calls, searching):
    rag_ask.answer("연차?")
    rag_ask.answer("연차?")
    assert len(calls) == 2


def test_근거가_다르면_다시_묻는다(calls, searching, cache):
    # 권한 범위가 달라 다른 발췌를 받은 사용자, 또는 문서가 바뀐 경우
    rag_ask.answer("연차?", cache=cache)
    searching["연차?"] = [hit("a"), hit("hidden")]
    rag_ask.answer("연차?", cache=cache)
    searching["연차?"] = [hit("a", "고친 내용"), hit("b")]
    rag_ask.answer("연차?", cache=cache)
    assert len(calls) == 3


def test_발췌_순서가_달라도_맞히고_인용_번호가_맞게_그때_순서로_돌려준다(calls, searching, cache):
    searching["연차?"] = [hit("a"), hit("b")]
    text, _ = rag_ask.answer("연차?", cache=cache)
    searching["연차?"] = [hit("b"), hit("a")]
    again, hits = rag_ask.answer("연차?", cache=cache)
    assert again == text and len(calls) == 1
    assert [h.id for h in hits] == ["a", "b"]  # 답의 [1]은 a를 가리킨다


def test_다른_질문은_근거가_같아도_다시_묻는다(calls, searching, cache):
    rag_ask.answer("식당 점심은 몇 시에 열어?", cache=cache)
    rag_ask.answer("식당 저녁은 몇 시에 열어?", cache=cache)
    assert len(calls) == 2


def test_찾지_못한_질문은_캐시하지_않는다(calls, searching, cache, monkeypatch):
    monkeypatch.setattr(rag_ask, "indexed_count", lambda: 5)
    searching["?"] = []
    assert rag_ask.answer("?", cache=cache) == (rag_ask.NOT_FOUND, [])
    assert calls == []


def test_TTL이_지나면_쓰지_않고_새로_저장할_때_지운다(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(answer_cache.time, "time", lambda: now[0])
    cache = AnswerCache(str(tmp_path / "c.db"), ttl=60)
    cache.put("k", "q", "답", ["a"], {})
    assert cache.get("k", "q").answer == "답"
    now[0] += 61
    assert cache.get("k", "q") is None
    cache.put("k", "other", "새 답", ["a"], {})
    with cache._db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 1


def test_비슷한_질문은_켰을_때만_기준값_이상이면_쓴다(tmp_path):
    vectors = {"연차 며칠?": [1.0, 0.0], "연차 일수?": [0.95, 0.31], "이월 기한?": [0.0, 1.0]}
    embedded: list[str] = []

    def embed(texts):
        embedded.extend(texts)
        return [vectors[t] for t in texts]

    exact = AnswerCache(str(tmp_path / "exact.db"), embed=embed)
    exact.put("k", "연차 며칠?", "15일", ["a"], {})
    assert exact.get("k", "연차 일수?") is None
    assert embedded == []  # 끈 동안은 임베딩하지 않는다

    close = AnswerCache(str(tmp_path / "close.db"), threshold=0.9, embed=embed)
    close.put("k", "연차 며칠?", "15일", ["a"], {})
    found = close.get("k", "연차 일수?")
    assert found is not None and found.answer == "15일" and 0.9 <= found.similarity < 1
    assert close.get("k", "이월 기한?") is None


@pytest.mark.parametrize("threshold", [0, -1, 1.5])
def test_기준값은_0보다_크고_1_이하(tmp_path, threshold):
    with pytest.raises(ValueError):
        AnswerCache(str(tmp_path / "c.db"), threshold=threshold)


def test_key는_모델과_시스템_프롬프트도_가른다():
    base = answer_cache.key("claude:a", "system", "근거")
    assert base != answer_cache.key("claude:b", "system", "근거")
    assert base != answer_cache.key("claude:a", "system v2", "근거")
    assert base == answer_cache.key("claude:a", "system", "근거")


def test_평가는_근거가_같고_가까울_때만_다시_쓴_것으로_센다():
    measured = [
        Measured("s1", True, True, False, 0.93),
        Measured("s2", True, False, False, 0.99),  # 근거가 다르면 아무리 가까워도 못 씀
        Measured("d1", False, True, False, 0.91),  # 점심/저녁: 근거 같고 가까움 → 잘못 씀
        Measured("d2", False, True, True, 1.0),
    ]
    assert summarize(measured, 0.9) == {
        "threshold": 0.9,
        "false_reuse": 2,
        "diff": 2,
        "reused": 1,
        "same": 2,
        "same_evidence": 1,
    }
    assert summarize(measured, 1.0)["false_reuse"] == 1  # 같은 질문(d2)만
    assert summarize(measured, 1.0)["reused"] == 0
