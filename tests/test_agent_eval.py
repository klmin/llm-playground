"""에이전트 답 평가: 가짜 모델과 가짜 검색으로 끝까지 (API 호출 없음)."""

import json

import pytest

from playground import llm, usage
from playground.rag import eval as rag_eval
from playground.rag.eval import Item
from playground.rag.store import Hit
from playground.workflows import agent, agent_eval, agent_tools

LEAVE = Item("leave", "single", "연차는?", "15일", ["연차 15일"])
BOTH = Item("both", "multi", "연차랑 병가는?", "15일, 10일", ["연차 15일", "병가 10일"])
NONE = Item("none", "unanswerable", "주차장은?", "문서에 없다")
DOCS = {
    "연차": [Hit("연차 15일", "휴가.md", 0.1, 0)],
    "병가": [Hit("병가 10일", "병가.md", 0.1, 0)],
}


@pytest.fixture(autouse=True)
def claude_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")


@pytest.fixture
def searched(monkeypatch):
    seen = []

    def fake(query, k=4, **options):
        seen.append((query, k, options))
        return DOCS.get(query, [])

    monkeypatch.setattr(agent_eval, "search", fake)
    return seen


class FakeModel:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.tools = None

    def __call__(self, messages, *, system, tools):
        self.tools = tools
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def find(*queries, **args):
    calls = [
        llm.ToolCall(f"id{n}", "search_docs", {"query": q, **args}) for n, q in enumerate(queries)
    ]
    return llm.Turn("", calls, {"role": "assistant", "content": "(도구)"})


def final(text):
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def test_첫_검색과_모든_검색에서_근거를_찾았는지_따로_잰다(searched):
    model = FakeModel(
        find("휴가"), find("연차"), final("15일"),  # 다시 찾아 근거를 얻음
        find("연차", "병가"), final("15일, 10일"),  # 주제마다 찾음
        final("못 찾았습니다"),  # 검색하지 않음
    )  # fmt: skip
    leave, both, none = agent_eval.evaluate([LEAVE, BOTH, NONE], chat=model)
    assert (leave.answer, leave.evidence_rank, leave.found) == ("15일", None, True)
    assert leave.queries == ["휴가", "연차"]
    assert (both.evidence_rank, both.found, len(both.queries)) == (None, True, 2)
    assert (none.evidence_rank, none.found, none.queries) == (None, False, [])


def test_앞_질문을_같은_대화에서_먼저_묻고_마지막_질문만_잰다(searched):
    seen = []

    class Remembering(FakeModel):
        def __call__(self, messages, **options):
            seen.append([m["content"] for m in messages if m["role"] == "user"])
            return super().__call__(messages, **options)

    item = Item("fu", "followup", "병가는?", "10일", ["병가 10일"], before=["연차는?", "휴가는?"])
    model = Remembering(
        find("연차"), final("15일"), find("휴가"), final("몰라요"), find("병가"), final("10일"),
        final("15일"),
    )  # fmt: skip
    asked, alone = agent_eval.evaluate([item, LEAVE], chat=model)
    assert (asked.answer, asked.queries, asked.evidence_rank) == ("10일", ["병가"], 1)
    assert [q for q in seen[-2] if isinstance(q, str)] == ["연차는?", "휴가는?", "병가는?"]
    assert len(asked.read) == 2  # 앞에서 읽은 것도 모델에 다시 갔으니 채점 모델에도 보인다
    assert seen[-1] == ["연차는?"]  # 다음 문제는 새 대화다


def test_앞에서_읽은_것으로_답하면_검색은_0번이고_근거는_찾은_것이다(searched):
    item = Item("fu", "followup", "며칠?", "15일", ["연차 15일"], before=["연차는?"])
    (r,) = agent_eval.evaluate([item], chat=FakeModel(find("연차"), final("네"), final("15일")))
    assert (r.found, r.queries, r.evidence_rank, r.search_seconds) == (True, [], None, 0)


def test_토큰은_마지막_질문의_것만_센다(searched):
    def chat(*args, **options):
        usage.record("claude", "m", {"input": 10})
        return final("답")

    item = Item("fu", "followup", "며칠?", "15일", before=["연차는?", "휴가는?"])
    with usage.meter() as total:
        (r,) = agent_eval.evaluate([item], chat=chat)
    assert (r.usage["input"], total.summary()["input"]) == (10, 30)


def test_앞_질문에_답하지_못하면_오류로_센다(searched):
    item = Item("fu", "followup", "며칠?", "15일", before=["연차는?"])
    model = FakeModel(llm.LLMError("거절"), final("15일"))
    broken, after = agent_eval.evaluate([item, LEAVE], chat=model)
    assert (broken.verdict, broken.answer) == (agent_eval.ERROR, None)
    assert after.answer == "15일"


def test_모델이_보는_도구는_search_docs와_같다(searched, monkeypatch):
    model = FakeModel(find("연차"), final("15일"))
    agent_eval.evaluate([LEAVE], chat=model)
    assert model.tools == [agent_tools.local_tool(agent.search_docs).spec]
    monkeypatch.setattr(agent, "search", agent_eval.search)
    assert agent_eval.recording([], False)("연차") == agent.search_docs("연차")


@pytest.mark.parametrize("rerank", [True, False])
def test_리랭킹은_환경_변수가_아니라_옵션을_따른다(searched, monkeypatch, rerank):
    monkeypatch.setenv("RERANK", "0" if rerank else "1")
    agent_eval.evaluate([LEAVE], rerank=rerank, chat=FakeModel(find("연차", k=99), final("15일")))
    assert searched == [("연차", 10, {"rerank": rerank, "files": None})]


def test_반복_상한에_걸리면_0점으로_세고_다음_질문을_계속한다(searched):
    model = FakeModel(find("연차"), find("연차"), find("연차"), final("15일"))
    first, second = agent_eval.evaluate([LEAVE, LEAVE], max_turns=2, chat=model)
    assert (first.verdict, first.answer, first.found) == ("error", None, True)
    assert "상한" in first.reason
    second.verdict = "correct"
    total = agent_eval.summarize([LEAVE], [first, second])["전체"]
    assert (total["answer_score"], total["errors"], total["scored"]) == (0.5, 1, 2)


def test_상한에_걸려_모델이_읽지_못한_검색은_근거로_세지_않는다(searched):
    (only,) = agent_eval.evaluate([LEAVE], max_turns=1, chat=FakeModel(find("연차")))
    assert (only.evidence_rank, only.found, only.queries) == (None, False, ["연차"])
    model = FakeModel(find("연차"), find("병가"))
    (last,) = agent_eval.evaluate([BOTH], max_turns=2, chat=model)
    assert (last.found, last.queries) == (False, ["연차", "병가"])


@pytest.mark.parametrize("error", [llm.RateLimitError, llm.ModelUnavailableError])
def test_모델을_쓸_수_없으면_거기까지만_돌려준다(searched, error):
    model = FakeModel(find("연차"), final("15일"), find("연차"), error("막힘"))
    assert [r.id for r in agent_eval.evaluate([LEAVE, BOTH], chat=model)] == ["leave"]


def test_도구_결과가_잘려_모델이_못_본_글은_찾은_것으로_세지_않는다():
    hits = [Hit("가" * 50, "a", 0.1, 0), Hit("나" * 50, "b", 0.1, 2), Hit("다" * 50, "c", 0.1, 4)]
    text = agent.render(hits)
    for limit in range(len(text) + 1):
        shown = agent_eval.visible(hits, limit)
        cut = text[:limit]
        assert [h.text for h in shown] == [c * cut.count(c) for c in "가나다" if c in cut]


def test_평가도_잘려서_못_본_근거는_못_찾은_것으로_센다(monkeypatch):
    long = [Hit("가" * agent_tools.MAX_RESULT_CHARS, "a", 0.1, 0), *DOCS["연차"]]
    monkeypatch.setattr(agent_eval, "search", lambda *a, **kw: long)
    (result,) = agent_eval.evaluate([LEAVE], chat=FakeModel(find("연차"), final("?")))
    assert (result.evidence_rank, result.found) == (None, False)


@pytest.mark.parametrize("order", [("전체", "잘림", "병가"), ("잘림", "전체", "병가")])
def test_같은_청크가_다른_검색에서_잘려도_본_근거는_남는다(monkeypatch, order):
    leave = Hit("휴가 규정. 연차 15일", "휴가.md", 0.1, 0)
    # 앞 발췌가 길이 제한을 거의 채워 휴가 청크는 앞부분만 보인다
    head = agent_tools.MAX_RESULT_CHARS - len(agent.render([Hit("", "a", 0.1, 0), leave])) + 5
    docs = {"전체": [leave], "잘림": [Hit("가" * head, "a", 0.1, 0), leave], **DOCS}
    cut = agent_eval.visible(docs["잘림"])[-1]
    assert cut.source == "휴가.md" and "연차 15일" not in cut.text
    monkeypatch.setattr(agent_eval, "search", lambda query, *a, **kw: docs[query])
    model = FakeModel(*[find(q) for q in order], final("15일, 10일"))
    (result,) = agent_eval.evaluate([BOTH], chat=model)
    assert result.found


def test_근거_없는_질문과_채점하지_못한_질문은_점수에서_빠진다():
    def result(item, **kw):
        return agent_eval.Result(item.id, item.type, item.question, **{"evidence_rank": None, **kw})

    results = [
        result(LEAVE, evidence_rank=1, found=True, verdict="partial", queries=["a"], seconds=1.0),
        result(BOTH, found=True, queries=["a", "b"], seconds=3.0),  # 채점 실패
        result(NONE, verdict="correct", queries=["a", "b", "c"], seconds=8.0),
    ]
    for r in results:
        r.usage = usage.Meter().summary()
    summary = agent_eval.summarize([LEAVE, BOTH, NONE], results)
    total = summary["전체"]
    assert (total["answer_score"], total["scored"]) == (0.75, 2)
    assert (total["first_hit"], total["found"]) == (0.5, 1.0)
    assert (total["searches"], total["seconds"]) == (2, 3.0)
    assert summary["multi"]["answer_score"] is None
    assert summary["unanswerable"]["found"] is None
    agent_eval.print_summary(summary)


@pytest.fixture
def command(searched, monkeypatch, tmp_path):
    """agent-eval을 가짜 모델·채점으로 돌리고 저장한 결과를 돌려준다."""
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "\n".join(json.dumps(vars(i), ensure_ascii=False) for i in (LEAVE, BOTH, NONE)),
        encoding="utf-8",
    )
    monkeypatch.setattr(rag_eval, "RESULTS_DIR", tmp_path / "out")
    monkeypatch.setattr(agent_eval, "indexed_count", lambda: 1)
    monkeypatch.setattr(agent_eval, "chunk_settings", lambda: [])
    monkeypatch.setattr(llm, "disable_fallbacks", lambda: None)
    monkeypatch.setattr(
        llm,
        "ask_json",
        lambda prompt, *a, **kw: {
            "grades": [{"id": "leave", "verdict": "correct", "reason": "맞음"}]
        },
    )

    def run(*flags, model):
        monkeypatch.setattr(llm, "chat", model)
        monkeypatch.setattr("sys.argv", ["agent-eval", "--questions", str(questions), *flags])
        agent_eval.main()
        (path,) = (tmp_path / "out").iterdir()
        return path, json.loads(path.read_text(encoding="utf-8"))

    return run


def test_명령은_고른_유형만_풀고_채점해_저장한다(command, searched):
    model = FakeModel(find("연차"), final("15일"))
    path, saved = command("--type", "single", "--rerank", model=model)
    assert path.name.startswith("agent-")
    assert [(r["id"], r["verdict"]) for r in saved["results"]] == [("leave", "correct")]
    assert saved["summary"]["전체"]["answer_score"] == 1.0
    assert saved["config"]["rerank_model"] and saved["config"]["types"] == ["single"]
    assert searched[0] == ("준비", 1, {"rerank": True})  # 모델을 먼저 읽어 둔다


def test_색인이_비었거나_없는_유형이면_모델을_부르지_않고_끝낸다(command, monkeypatch):
    with pytest.raises(SystemExit):
        command("--type", "없음", model=FakeModel())
    monkeypatch.setattr(agent_eval, "indexed_count", lambda: 0)
    with pytest.raises(SystemExit, match="rag-ingest"):
        command(model=FakeModel())


def test_채점_수에_답을_못_낸_질문은_넣지_않는다(command, capsys):
    model = FakeModel(find("연차"), final("15일"), find("연차"))  # 둘째는 상한(2회)에 걸린다
    model.turns.append(find("병가"))
    _, saved = command("--limit", "2", "--max-turns", "2", model=model)
    assert "채점: 1/1개" in capsys.readouterr().out
    assert [r["verdict"] for r in saved["results"]] == ["correct", "error"]
    assert saved["summary"]["전체"]["answer_score"] == 0.5


def test_채점에는_모델이_읽은_발췌를_준다(searched):
    model = FakeModel(find("연차"), final("15일"))
    (result,) = agent_eval.evaluate([LEAVE], chat=model)
    assert result.read == [f"[{h.cited}]\n{h.text}" for h in DOCS["연차"]]
