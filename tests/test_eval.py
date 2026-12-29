"""평가 지표 계산 (순수 함수, API 호출 없음)."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from playground import llm
from playground.rag import eval as ev
from playground.rag import store
from playground.rag.chunking import chunk_document
from playground.rag.eval import (
    DEFAULT_QUESTIONS,
    Item,
    Result,
    check_thresholds,
    evidence_rank,
    load_items,
    summarize,
)

# agent-eval이 --questions로 읽는 세트 (이어 묻기, 문서에 없는 질문)
CONVERSATIONS = Path("data/eval/conversations.jsonl")


def hits_of(*texts, source="a.md"):
    """서로 이웃하지 않는 청크들 (번호를 2씩 띄움)."""
    return [store.Hit(t, source, 0.1, index=i * 2) for i, t in enumerate(texts)]


def test_근거가_처음_나온_순위():
    assert evidence_rank(["연차 15일"], hits_of("병가 10일", "연차 15일이 생긴다")) == 2


def test_근거가_없으면_None():
    assert evidence_rank(["연차 15일"], hits_of("병가 10일")) is None
    assert evidence_rank([], hits_of("무엇이든")) is None


def test_근거가_여럿이면_모두_나온_순위():
    hits = hits_of("A 있음", "관계없음", "B 있음")
    assert evidence_rank(["A", "B"], hits) == 3
    assert evidence_rank(["A", "B"], hits[:2]) is None


def test_청크_경계에서_잘린_근거도_이웃_청크가_다_있으면_찾는다():
    # 실제 문서를 작은 청크로 잘라 근거 문구가 두 청크에 걸치는 경우
    doc = Path("data/docs/security-policy-sample.md").read_text(encoding="utf-8")
    evidence = "승인하지 않은 외부 AI 서비스"
    chunks = chunk_document(doc, "security.md", size=100, overlap=10)
    assert not any(evidence in c.text for c in chunks)  # 한 청크에는 통째로 없다
    hits = [store.Hit(c.text, c.source, 0.1, c.index) for c in reversed(chunks)]
    assert evidence_rank([evidence], hits) is not None


@pytest.mark.parametrize(("size", "overlap"), [(20, 0), (72, 0), (73, 0), (100, 10), (60, 30)])
def test_청크_크기와_overlap이_달라도_근거를_다_찾는다(size, overlap):
    # 청크를 모두 가져오면 크기·overlap과 상관없이 모든 근거가 찾아져야 한다
    # (overlap 0에서 경계 글자가 우연히 같아도 놓치지 않는지 포함)
    hits = []
    for path in sorted(Path("data/docs").glob("*.md")):
        chunks = chunk_document(path.read_text(encoding="utf-8"), path.name, size, overlap)
        hits += [store.Hit(c.text, c.source, 0.1, c.index) for c in chunks]
    missed = [
        (i.id, e)
        for i in load_items(DEFAULT_QUESTIONS)
        for e in i.evidence
        if evidence_rank([e], hits) is None
    ]
    assert missed == []


def test_이웃하지_않은_청크는_이어_붙이지_않는다():
    first = store.Hit("앞부분 승인하지", "a.md", 0.1, 0)
    far = store.Hit("않은 외부", "a.md", 0.1, 5)
    other_doc = store.Hit("않은 외부", "b.md", 0.1, 1)
    assert evidence_rank(["승인하지 않은 외부"], [first, far]) is None
    assert evidence_rank(["승인하지 않은 외부"], [first, other_doc]) is None


def test_겹치는_id가_있으면_거부한다(tmp_path):
    path = tmp_path / "q.jsonl"
    rows = [{"id": "q1", "type": "single", "question": f"질문{n}", "answer": "a"} for n in (1, 2)]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="겹칩니다"):
        load_items(path)


def test_같은_시각에_저장해도_덮어쓰지_않는다(tmp_path, monkeypatch):
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 5, 12, 0, 0, 123456)

    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "datetime", FixedTime)
    first = ev.save([], {}, {"run": 1})
    second = ev.save([], {}, {"run": 2})
    assert first != second
    assert json.loads(first.read_text(encoding="utf-8"))["config"] == {"run": 1}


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

    def fake_answer(question, k, mode, rerank=False, follow_refs=False):
        calls["answer"] += 1
        if calls["answer"] == 3:
            raise llm.RateLimitError("하루 한도")
        return "답", fake_hits("근거 <있음>", "또")

    def fake_ask_json(prompt, schema, **kwargs):
        calls["judge"] += 1
        assert kwargs["model"] == "judge-model"
        # 문서에 있는 말을 덧붙인 답을 지어냈다고 보지 않게, 모델이 읽은 글도 함께 준다
        assert prompt.count("<read>[a.md]\n근거 &lt;있음&gt;\n\n[a.md]\n또</read>") == 2
        return {"grades": [{"id": "0", "verdict": "correct", "reason": "ok"}]}

    monkeypatch.setattr(ev, "answer", fake_answer)
    monkeypatch.setattr(llm, "ask_json", fake_ask_json)
    results = ev.evaluate(items, k=4, with_judge=True, judge_model="judge-model")

    assert [r.id for r in results] == ["0", "1"]
    assert calls["judge"] == 1  # 답 2개를 호출 1번으로 채점
    assert results[0].verdict == "correct"
    assert results[1].verdict is None and results[1].reason == "채점 결과에 빠짐"
    assert ev.summarize(items, results)["전체"]["answer_score"] == 1.0


def test_채점_모델이_형식을_어겨도_평가를_이어_간다(monkeypatch):
    items = [Item(str(n), "single", f"q{n}", "a", ["근거"]) for n in range(3)]
    grades = [
        {"id": "0", "verdict": "correct"},  # 이유를 빠뜨렸다
        {"id": "1", "reason": "판정을 빠뜨렸다"},
        {"id": "2", "verdict": "아마도", "reason": "없는 판정"},
    ]
    monkeypatch.setattr(ev, "answer", lambda *a, **k: ("답", fake_hits("근거 있음")))
    monkeypatch.setattr(llm, "ask_json", lambda *a, **k: {"grades": grades})
    results = ev.evaluate(items, k=4, with_judge=True)
    assert [r.verdict for r in results] == ["correct", None, None]
    assert [r.reason for r in results] == ["", "채점 결과에 빠짐", "채점 결과에 빠짐"]


def test_저장소의_평가_세트는_읽힌다():
    items = load_items(DEFAULT_QUESTIONS)
    assert len({i.id for i in items}) == len(items)
    types = {"single", "confusable", "multi", "unanswerable", "paraphrase"}
    assert {i.type for i in items} <= types


def test_대화_평가_세트는_읽히고_유형에_맞게_채워져_있다():
    items = load_items(CONVERSATIONS)
    assert {i.type for i in items} == {"followup", "followup-none", "unanswerable"}
    for i in items:
        assert bool(i.before) == i.type.startswith("followup"), i.id
        assert bool(i.evidence) == (i.type == "followup"), i.id


def test_채점_모델은_앞_질문도_본다(monkeypatch):
    prompts = []
    monkeypatch.setattr(llm, "ask_json", lambda p, *a, **k: prompts.append(p) or {"grades": []})
    item = Item("fu", "followup", "해외는?", "200달러", before=["국내 숙박비는?"])
    ev.judge_batch([(item, ev.Result("fu", "followup", "해외는?", None, "200달러"))], None)
    assert "(앞 질문) 국내 숙박비는?\n(채점할 질문) 해외는?" in prompts[0]


def test_이어_묻는_세트는_rag_eval로_재지_않는다(monkeypatch):
    # 앞 질문을 버리고 "해외는?"만 검색한 점수는 뜻이 없다
    monkeypatch.setattr("sys.argv", ["rag-eval", "--questions", str(CONVERSATIONS)])
    with pytest.raises(SystemExit):
        ev.main()


@pytest.mark.parametrize("path", [DEFAULT_QUESTIONS, CONVERSATIONS])
def test_평가_세트의_근거_문구는_실제_문서에_있다(path):
    # 문서를 고치고 평가 세트를 안 고치면 검색 점수가 이유 없이 떨어진다
    docs = " ".join(p.read_text(encoding="utf-8") for p in Path("data/docs").rglob("*.md"))
    items = load_items(path)
    missing = [(i.id, e) for i in items for e in i.evidence if e not in docs]
    assert missing == []


def test_기준을_넘으면_통과하고_못_미치면_이유를_돌려준다():
    summary = {"전체": {"hit_rate": 0.9, "mrr": 0.7}}
    assert check_thresholds(summary, min_hit=0.85, min_mrr=0.7) == []
    assert check_thresholds(summary) == []  # 기준이 없으면 언제나 통과
    failures = check_thresholds(summary, min_hit=0.95, min_mrr=0.75)
    assert len(failures) == 2
    assert "hit" in failures[0] and "MRR" in failures[1]


def test_잴_질문이_없으면_통과시키지_않는다():
    # 근거 있는 질문이 하나도 없거나 평가가 비면 점수가 None이다. 조용히 통과하면 안 된다
    assert check_thresholds({"전체": {"hit_rate": None, "mrr": None}}, min_hit=0.5) != []
    assert check_thresholds({}, min_mrr=0.5) != []


def test_채점은_지정한_회사와_모델로_보낸다(monkeypatch):
    items = [Item("0", "single", "q", "a", ["근거"])]
    seen = {}

    def fake_ask_json(prompt, schema, **kwargs):
        seen.update(kwargs)
        return {"grades": [{"id": "0", "verdict": "partial", "reason": "일부"}]}

    monkeypatch.setattr(ev, "answer", lambda *a, **kw: ("답", fake_hits("근거 있음")))
    monkeypatch.setattr(llm, "ask_json", fake_ask_json)
    results = ev.evaluate(
        items, k=2, with_judge=True, judge_model="judge-model", judge_provider="gemini"
    )

    assert seen["provider"] == "gemini" and seen["model"] == "judge-model"
    assert results[0].verdict == "partial"
