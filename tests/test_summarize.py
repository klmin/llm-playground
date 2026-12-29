"""긴 글 요약과 그 평가: 가짜 모델로 (API 호출 없음)."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from playground import llm, usage
from playground.rag import acl, store, uploads
from playground.workflows import agent_eval, agent_tools, graph_agent, summarize, summary_eval


@pytest.fixture
def asked(monkeypatch):
    """모델에 보낸 (시스템 프롬프트, 프롬프트)를 남긴다. 답은 answers의 함수가 정한다."""

    class Asked(list):
        answer = staticmethod(lambda system, prompt: "요약")

    calls = Asked()

    def ask(prompt, *, system=None, **_):
        usage.record("claude", "m", {"input": 1})
        calls.append((system, prompt))
        return calls.answer(system, prompt)

    monkeypatch.setattr(summarize, "ask", ask)
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    return calls


def systems(asked):
    return [system for system, _ in asked]


LONG = "\n".join(f"규정{n}: {n}일 안에 낸다." for n in range(3000))


def test_나눈_조각을_빠짐없이_순서대로_읽고_합친다(asked):
    asked.answer = lambda system, prompt: (
        " ".join(re.findall(r"규정\d+", prompt)[:1])
        if system == summarize.MAP_SYSTEM
        else re.search(r">\n(.*)\n</", prompt, re.S)[1]
    )
    with usage.meter() as spent:
        merged = summarize.map_reduce(LONG, "기한은?", size=8000)
    read = "".join(prompt for system, prompt in asked if system == summarize.MAP_SYSTEM)
    assert all(f"규정{n}:" in read for n in range(3000))
    firsts = [int(n) for n in re.findall(r"규정(\d+)", merged)]
    assert len(firsts) > 3 and firsts == sorted(firsts)  # 동시에 보내도 글의 순서대로 합친다
    assert systems(asked).count(summarize.REDUCE_SYSTEM) == 1
    assert all("기한은?" in prompt for _, prompt in asked)
    assert spent.summary()["calls"] == len(asked)  # 스레드에서 부른 것도 센다


def test_조각_경계에_걸친_글은_양쪽에서_읽는다(asked):
    summarize.map_reduce(LONG, size=8000)
    parts = [prompt for system, prompt in asked if system == summarize.MAP_SYSTEM]
    numbers = sorted(
        (set(re.findall(r"규정(\d+):", p)) for p in parts), key=lambda s: min(map(int, s))
    )
    assert all(a & b for a, b in zip(numbers, numbers[1:], strict=False))


def test_관련_없는_조각의_메모는_합치지_않는다(asked):
    def answer(system, prompt):
        if system == summarize.REDUCE_SYSTEM:
            return prompt
        return "규정0만 해당" if "규정0:" in prompt else " 없음.\n"

    asked.answer = answer
    merged = summarize.map_reduce(LONG, size=8000)
    assert "규정0만 해당" in merged and "없음" not in merged
    asked.answer = lambda *_: "없음"
    assert summarize.map_reduce(LONG, size=8000) == summarize.NOT_FOUND


def test_메모가_줄지_않아도_끝난다(asked):
    asked.answer = lambda system, prompt: "가" * (summarize.MERGE_SIZE + 1)
    summarize.map_reduce(LONG, size=8000)
    parts = len(LONG) // 7000
    assert len(asked) < parts * 3
    assert systems(asked)[-1] == summarize.REDUCE_SYSTEM


def test_한_조각이라도_실패하면_요약하지_않는다(asked):
    # 빠진 조각이 있는 요약은 읽는 사람이 알 수 없다
    def answer(system, prompt):
        if "규정1500:" in prompt:
            raise llm.LLMError("거절")
        return "메모"

    asked.answer = answer
    with pytest.raises(llm.LLMError):
        summarize.map_reduce(LONG, size=8000)


def test_짧으면_통째로_길면_나눠_보낸다(asked, monkeypatch):
    summarize.summarize("짧은 글")
    assert systems(asked) == [summarize.SUMMARY_SYSTEM]
    monkeypatch.setattr(summarize, "WHOLE_SIZE", 100)
    summarize.summarize(LONG)
    assert systems(asked)[-1] == summarize.REDUCE_SYSTEM


def test_로컬_모델에는_나눌_때도_합칠_때도_입력_상한_안으로_보낸다(asked, monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "local")
    asked.answer = lambda system, prompt: "가" * 1000
    summarize.summarize(LONG)
    assert summarize.SUMMARY_SYSTEM not in systems(asked)
    assert max(len(prompt) for _, prompt in asked) < summarize.LOCAL_SIZE + 200  # 요청과 울타리


def test_긴_글은_로컬_모델로_넘기지_않는다(monkeypatch):
    sent = []
    monkeypatch.setattr(
        summarize, "ask", lambda p, *, local_fallback, **_: sent.append(local_fallback) or "요약"
    )
    summarize.whole("짧은 글")
    summarize.whole(LONG)
    summarize.map_reduce(LONG, size=8000)
    assert sent[:2] == [True, False]
    assert sent[2:-1] and not any(sent[2:4])


def test_출처가_많으면_짧게_부탁하고_자리가_없으면_부르지_않는다(docs, asked, monkeypatch):
    monkeypatch.setattr(summarize, "_original", lambda source: Path("data/docs/club-sample.md"))
    text = summarize.summarize_docs("요약", [f"docs/{n:02}{'가' * 40}.md" for n in range(30)])
    limit = int(re.search(r"(\d+)자 안에서", asked[-1][1])[1])
    head = "\n".join(f"[source: {s}]" for s in graph_agent.sources(text))
    assert len(head) + limit < agent_tools.MAX_RESULT_CHARS and limit < summarize.LIMIT
    asked.clear()
    many = [f"docs/{n:02}{'가' * 60}.md" for n in range(60)]
    assert "문서를 나눠" in summarize.summarize_docs("요약", many)
    assert asked == []


def test_빈_글은_모델에_보내지_않는다(asked):
    for method in (summarize.whole, summarize.map_reduce):
        with pytest.raises(ValueError):
            method(" \n")
    assert asked == []


@pytest.fixture
def docs(asked, monkeypatch, tmp_path):
    """볼 수 있는 문서 a, b와 볼 수 없는 문서 secret. 권한은 store.original이 정한다."""
    for name in ("a", "b", "secret"):
        (tmp_path / f"{name}.md").write_text(f"{name}의 본문", encoding="utf-8")
    seen = []

    def original(source, scope=None):
        seen.append((source, scope))
        path = tmp_path / source.removeprefix("docs/")
        return path if path.is_file() and "secret" not in source else None

    monkeypatch.setattr(store, "original", original)
    monkeypatch.setattr(uploads, "original", lambda user, source: None)
    asked.answer = lambda system, prompt: prompt
    return seen


def test_도구는_문서_전체를_읽고_출처를_앞에_적는다(docs):
    text = summarize.summarize_docs("요약", ["docs/a.md p.3-4", "docs/a.md", "docs/b.md"])
    assert graph_agent.sources(text) == ["docs/a.md", "docs/b.md"]
    assert text.startswith("[source: docs/a.md]") and "읽지 못한" not in text
    assert text.count("a의 본문") == 1 and "b의 본문" in text


def test_고른_파일이_있으면_그것만_읽는다(docs):
    with acl.choosing(["docs/a.md"]):
        assert "a의 본문" in summarize.summarize_docs("요약", [])
        refused = summarize.summarize_docs("요약", ["docs/b.md"])
    assert "b의 본문" not in refused and "읽지 못한 문서: docs/b.md" in refused
    with acl.choosing([]):
        assert "본문" not in summarize.summarize_docs("요약", ["docs/a.md"])


def test_볼_수_없는_문서는_없는_문서와_똑같이_답한다(docs, asked):
    def answer(source):
        return summarize.summarize_docs("요약", [source]).replace(source, "?")

    assert answer("docs/secret.md") == answer("docs/none.md")
    assert asked == []
    text = summarize.summarize_docs("요약", ["docs/a.md", "docs/secret.md"])
    assert graph_agent.sources(text) == ["docs/a.md"]
    assert "읽지 못한 문서: docs/secret.md" in text


def test_권한은_요청한_사용자의_것이다(docs, monkeypatch):
    monkeypatch.setattr(acl, "scope_for", lambda user: f"{user}의 범위")
    with acl.acting_as("lee"):
        summarize.summarize_docs("요약", ["docs/a.md"])
    assert docs == [("docs/a.md", "lee의 범위")]


def test_읽을_문서를_모르면_먼저_찾으라고_알린다(docs, asked):
    assert "search_docs" in summarize.summarize_docs("요약", [])
    assert asked == []


def test_너무_길면_모델에_보내지_않는다(docs, asked, monkeypatch):
    monkeypatch.setattr(summarize, "MAX_CHARS", 4)
    assert "너무 깁니다" in summarize.summarize_docs("요약", ["docs/a.md"])
    assert asked == []


def test_평가의_검색도_고른_파일에서만_찾는다(monkeypatch):
    asked = []
    monkeypatch.setattr(agent_eval, "search", lambda *_, files, **__: asked.append(files) or [])
    with acl.choosing(["a.md"]):
        agent_eval.recording([], rerank=True)("연차")
    assert asked == [["a.md"]]


ITEM = summary_eval.Item("x", "모아줘", [{"fact": f, "evidence": f} for f in ("가", "나")])


def graded(monkeypatch, *facts, unsupported=()):
    grades = {
        "facts": [{"n": n, "verdict": v} for n, v in facts],
        "unsupported": list(unsupported),
    }
    monkeypatch.setattr(llm, "ask_json", lambda *a, **k: grades)
    monkeypatch.setitem(summary_eval.SOLVERS, "whole", lambda text, request: "답")
    return summary_eval.evaluate(ITEM, "whole", "원문", None, None, check_source=True)


def test_빠지거나_틀린_사실은_담지_못한_것으로_센다(monkeypatch):
    assert graded(monkeypatch, (1, "present"), (2, "present")).recall == 1
    r = graded(monkeypatch, (1, "wrong"), (2, "present"), unsupported=["지어냄"])
    assert (r.recall, r.missed, r.unsupported) == (0.5, ["가"], ["지어냄"])


def test_원문은_달라고_할_때만_채점에_보낸다(monkeypatch):
    prompts = []
    monkeypatch.setattr(llm, "ask_json", lambda p, *a, **k: prompts.append(p) or {})
    monkeypatch.setitem(summary_eval.SOLVERS, "whole", lambda text, request: "답")
    for item, check in ((ITEM, False), (ITEM, True), (replace(ITEM, needs_source=True), False)):
        summary_eval.evaluate(item, "whole", "긴 원문", None, None, check)
    assert ["긴 원문" in p for p in prompts] == [False, True, True]


def test_판정이_빠진_채점은_점수에_넣지_않는다(monkeypatch):
    r = graded(monkeypatch, (1, "present"))
    assert r.recall is None and "[2]" in r.error


def test_답을_못_내면_0점이고_모델을_쓸_수_없으면_멈춘다(monkeypatch):
    def fail(error):
        def solve(text, request):
            raise error

        monkeypatch.setitem(summary_eval.SOLVERS, "whole", solve)
        return summary_eval.evaluate(ITEM, "whole", "원문", None, None)

    assert fail(llm.LLMError("상한")).recall == 0
    for error in (llm.RateLimitError("한도"), llm.BillingError("지출 한도")):
        with pytest.raises(type(error)):
            fail(error)


def test_모델을_쓸_수_없으면_그때까지의_결과만_저장한다(monkeypatch, tmp_path, capsys):
    def evaluate(item, method, **_):
        if item.id == "lost":
            raise llm.BillingError("지출 한도")
        return summary_eval.Result(item.id, method, "답", 1.0, usage=usage.Meter().summary())

    monkeypatch.setattr(summary_eval, "evaluate", evaluate)
    monkeypatch.setattr(summary_eval.rag_eval, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(llm, "disable_fallbacks", lambda: None)
    monkeypatch.setattr("sys.argv", ["summary-eval", "--method", "whole"])
    summary_eval.main()
    assert "1개까지만 평가합니다" in capsys.readouterr().out
    (saved,) = tmp_path.iterdir()
    assert [r["id"] for r in json.loads(saved.read_text())["results"]] == ["director"]
    monkeypatch.setattr("sys.argv", ["summary-eval", "--method", "whole", "--id", "lost"])
    with pytest.raises(SystemExit):
        summary_eval.main()


def test_평가_세트의_근거는_실제_문서에_있다():
    text = summarize.read(summary_eval.DOCS)
    items = summary_eval.load_items(summary_eval.DEFAULT_QUESTIONS)
    assert [f for i in items for f in i.facts if f["evidence"] not in text] == []
    (every,) = [i for i in items if i.id == "all"]
    assert len(every.facts) == len(list(Path("data/docs").glob("*.md")))
    assert json.dumps([i.id for i in items]) == json.dumps(list(dict.fromkeys(i.id for i in items)))
