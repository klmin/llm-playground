"""평가 지표 계산 (순수 함수, API 호출 없음)."""

import json
from pathlib import Path

import pytest

from playground import llm
from playground.rag import eval as ev
from playground.rag import store
from playground.rag.eval import (
    DEFAULT_QUESTIONS,
    Item,
    Result,
    evidence_rank,
    load_items,
    summarize,
)


def test_근거가_처음_나온_순위():
    assert evidence_rank(["연차 15일"], ["병가 10일", "연차 15일이 생긴다"]) == 2


def test_근거가_없으면_None():
    assert evidence_rank(["연차 15일"], ["병가 10일"]) is None
    assert evidence_rank([], ["무엇이든"]) is None


def test_근거가_여럿이면_모두_나온_순위():
    texts = ["A 있음", "관계없음", "B 있음"]
    assert evidence_rank(["A", "B"], texts) == 3
    assert evidence_rank(["A", "B"], texts[:2]) is None


def test_요약은_유형별로_검색과_답_점수를_낸다():
    items = [
        Item("1", "single", "q", "a", ["e"]),
        Item("2", "single", "q", "a", ["e"]),
        Item("3", "unanswerable", "q", "문서에 없다", []),
    ]
    results = [
        Result("1", "single", "q", evidence_rank=1, verdict="correct"),
        Result("2", "single", "q", evidence_rank=None, verdict="partial"),
        Result("3", "unanswerable", "q", evidence_rank=None, verdict="wrong"),
    ]
    s = summarize(items, results)
    assert s["single"]["hit_rate"] == 0.5
    assert s["single"]["mrr"] == 0.5
    assert s["single"]["answer_score"] == 0.75
    # 근거가 없는 질문은 검색 점수에서 빠진다
    assert s["unanswerable"]["hit_rate"] is None
    assert s["전체"]["questions"] == 3
    assert s["전체"]["answer_score"] == pytest.approx(0.5)


def test_채점_실패한_질문은_답_점수에서_빠진다():
    items = [Item("1", "single", "q", "a", ["e"]), Item("2", "single", "q", "a", ["e"])]
    results = [
        Result("1", "single", "q", evidence_rank=1, verdict="correct"),
        Result("2", "single", "q", evidence_rank=1, reason="채점 실패"),
    ]
    assert summarize(items, results)["single"]["answer_score"] == 1.0


def test_잘못된_줄은_줄_번호와_함께_알린다(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":1"):
        load_items(path)


def fake_hits(*texts):
    return [store.Hit(text=t, source="a.md", distance=0.1) for t in texts]


def test_한도에_걸리면_그때까지만_평가하고_묶어서_채점한다(monkeypatch):
    items = [Item(str(n), "single", f"q{n}", "a", ["근거"]) for n in range(3)]
    calls = {"answer": 0, "judge": 0}

    def fake_answer(question, k):
        calls["answer"] += 1
        if calls["answer"] == 3:
            raise llm.RateLimitError("하루 한도")
        return "답", fake_hits("근거 있음")

    def fake_ask_json(prompt, schema, **kwargs):
        calls["judge"] += 1
        assert kwargs["model"] == "judge-model"
        return {"grades": [{"id": "0", "verdict": "correct", "reason": "ok"}]}

    monkeypatch.setattr(ev, "answer", fake_answer)
    monkeypatch.setattr(llm, "ask_json", fake_ask_json)
    results = ev.evaluate(items, k=4, with_judge=True, judge_model="judge-model")

    assert [r.id for r in results] == ["0", "1"]
    assert calls["judge"] == 1  # 답 2개를 호출 1번으로 채점
    assert results[0].verdict == "correct"
    assert results[1].verdict is None and results[1].reason == "채점 결과에 빠짐"
    assert ev.summarize(items, results)["전체"]["answer_score"] == 1.0


def test_저장소의_평가_세트는_읽힌다():
    items = load_items(DEFAULT_QUESTIONS)
    assert len({i.id for i in items}) == len(items)
    assert {i.type for i in items} <= {"single", "confusable", "multi", "unanswerable"}


def test_평가_세트의_근거_문구는_실제_문서에_있다():
    # 문서를 고치고 평가 세트를 안 고치면 검색 점수가 이유 없이 떨어진다
    docs = " ".join(p.read_text(encoding="utf-8") for p in Path("data/docs").rglob("*.md"))
    items = load_items(DEFAULT_QUESTIONS)
    missing = [(i.id, e) for i in items for e in i.evidence if e not in docs]
    assert missing == []
