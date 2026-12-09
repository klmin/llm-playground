"""멀티턴: 같은 스레드로 이어 묻기, 최근 질문만 보내기, API 이어 묻기 (가짜 모델, API 호출 없음)."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from playground import llm
from playground.workflows import api, graph_agent
from playground.workflows.agent_tools import local_tool


@pytest.fixture(autouse=True)
def claude_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


notes: list[str] = []


def write_note(text: str) -> str:
    """메모를 남긴다 (쓰기 도구).

    Args:
        text: 내용.
    """
    notes.append(text)
    return "저장함"


class FakeModel:
    """정해 둔 턴을 차례로 돌려주고, 받은 기록을 남긴다."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.seen: list[list[dict]] = []
        self.systems: list[str] = []

    def __call__(self, messages, *, system, tools, on_text=None):
        self.seen.append(list(messages))
        self.systems.append(system)
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def calls(name, args):
    return llm.Turn(
        "", [llm.ToolCall("id-0", name, args)], {"role": "assistant", "content": "(도구)"}
    )


def final(text):
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def texts(messages):
    """기록을 읽기 쉽게: 사용자 질문·답은 글, 도구 호출·결과는 표시만."""
    out = []
    for m in messages:
        content = m["content"]
        out.append(content if isinstance(content, str) else "(결과)")
    return out


def ask(graph, question, thread_id="t"):
    return asyncio.run(graph_agent.run(question, graph, thread_id=thread_id))


def test_같은_스레드로_물으면_앞의_대화에_이어_묻는다():
    model = FakeModel(calls("find", {"query": "연차"}), final("15일"), final("반차로 쓸 수 있어요"))
    graph = graph_agent.build([local_tool(find)], chat=model)
    assert ask(graph, "연차는 며칠?") == "15일"
    assert ask(graph, "반으로 나눠 쓸 수 있어?") == "반차로 쓸 수 있어요"
    assert texts(model.seen[-1]) == [
        "연차는 며칠?",
        "(도구)",
        "(결과)",
        "15일",
        "반으로 나눠 쓸 수 있어?",
    ]


def test_다른_스레드는_대화를_나누지_않는다():
    model = FakeModel(final("1"), final("2"))
    graph = graph_agent.build([local_tool(find)], chat=model)
    ask(graph, "첫 질문", thread_id="a")
    ask(graph, "다른 대화", thread_id="b")
    assert texts(model.seen[-1]) == ["다른 대화"]


def test_모델_호출_상한은_질문마다_새로_센다():
    tool = calls("find", {"query": "x"})
    model = FakeModel(tool, final("1"), tool, final("2"))
    graph = graph_agent.build([local_tool(find)], chat=model, max_turns=2)
    assert ask(graph, "첫 질문") == "1"
    assert ask(graph, "둘째 질문") == "2"  # 앞 질문의 2번이 더해지면 상한에 걸린다


def test_모델에는_최근_질문_몇_개만_질문_경계에서_잘라_보낸다():
    model = FakeModel(final("답1"), calls("find", {"query": "x"}), final("답2"), final("답3"))
    graph = graph_agent.build([local_tool(find)], chat=model, history=2, summarizer=Summaries())
    ask(graph, "질문1")
    ask(graph, "질문2")
    ask(graph, "질문3")
    # 질문2의 도구 호출과 결과는 짝으로 남고, 질문1은 빠진다
    assert texts(model.seen[-1]) == ["질문2", "(도구)", "(결과)", "답2", "질문3"]

    # 기록은 모두 체크포인터에 남는다
    state = asyncio.run(graph.aget_state({"configurable": {"thread_id": "t"}}))
    assert texts(state.values["messages"])[0] == "질문1"


def test_history는_1_이상이어야_한다():
    with pytest.raises(ValueError):
        graph_agent.build([local_tool(find)], chat=FakeModel(), history=0)


# ---------------------------------------------------------------- 오래된 대화 요약


class Summaries:
    """가짜 요약: 받은 (이전 요약, 질문·답)을 남기고 질문을 이어 붙인 문자열을 돌려준다."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls: list[tuple[str, list[dict]]] = []

    def __call__(self, previous, pairs):
        self.calls.append((previous, pairs))
        if self.errors:
            raise self.errors.pop(0)
        return "+".join(filter(None, [previous, *(p["q"] for p in pairs)]))


def test_창_밖으로_밀려난_질문은_요약해_시스템_프롬프트에_붙인다():
    model = FakeModel(final("답1"), final("답2"), final("답3"), final("답4"))
    summaries = Summaries()
    graph = graph_agent.build([local_tool(find)], chat=model, history=2, summarizer=summaries)
    for q in ["질문1", "질문2"]:
        ask(graph, q)
    assert summaries.calls == []  # 아직 창 안이라 요약하지 않는다
    assert graph_agent.SUMMARY_HEADER not in model.systems[-1]

    ask(graph, "질문3")
    assert summaries.calls == [("", [{"q": "질문1", "a": "답1"}])]
    assert model.systems[-1].endswith(graph_agent.SUMMARY_HEADER + "질문1")
    assert texts(model.seen[-1]) == ["질문2", "답2", "질문3"]

    ask(graph, "질문4")  # 새로 밀려난 질문2만 이전 요약에 접는다
    assert summaries.calls[-1] == ("질문1", [{"q": "질문2", "a": "답2"}])
    assert model.systems[-1].endswith("질문1+질문2")


def test_도구를_부른_질문은_최종_답만_요약에_넣는다():
    model = FakeModel(calls("find", {"query": "연차"}), final("15일"), final("네"))
    summaries = Summaries()
    graph = graph_agent.build([local_tool(find)], chat=model, history=1, summarizer=summaries)
    ask(graph, "연차는 며칠?")
    ask(graph, "반차도 돼?")
    assert summaries.calls == [("", [{"q": "연차는 며칠?", "a": "15일"}])]
    assert texts(model.seen[-1]) == ["반차도 돼?"]


def test_요약에_실패하면_요약_없이_답하고_다음_질문에_다시_접는다():
    model = FakeModel(final("답1"), final("답2"), final("답3"))
    summaries = Summaries(llm.RateLimitError("한도"))
    graph = graph_agent.build([local_tool(find)], chat=model, history=1, summarizer=summaries)
    ask(graph, "질문1")
    assert ask(graph, "질문2") == "답2"
    assert graph_agent.SUMMARY_HEADER not in model.systems[-1]

    ask(graph, "질문3")  # 지난번에 못 접은 질문1과 새로 밀려난 질문2를 함께 접는다
    assert summaries.calls[-1] == (
        "",
        [{"q": "질문1", "a": "답1"}, {"q": "질문2", "a": "답2"}],
    )
    assert model.systems[-1].endswith("질문1+질문2")


def test_답_없이_오류로_끝난_질문은_건너뛴다():
    model = FakeModel(llm.RateLimitError("한도"), final("답2"), final("답3"))
    summaries = Summaries()
    graph = graph_agent.build([local_tool(find)], chat=model, history=1, summarizer=summaries)
    with pytest.raises(llm.RateLimitError):
        ask(graph, "질문1")
    ask(graph, "질문2")
    assert summaries.calls == []  # 질문1은 답이 없어 접을 것이 없다
    ask(graph, "질문3")
    assert summaries.calls == [("", [{"q": "질문2", "a": "답2"}])]


def test_요약_프롬프트는_이전_요약과_질문_답을_담고_긴_답은_자른다():
    long = "가" * (graph_agent.ANSWER_LIMIT + 100)
    prompt = graph_agent.summary_prompt("앞 요약", [{"q": "연차?", "a": long}])
    assert "앞 요약" in prompt
    assert "Q: 연차?" in prompt
    assert "100자를 잘랐습니다" in prompt
    assert "(없음)" in graph_agent.summary_prompt("", [{"q": "q", "a": "a"}])


def test_기본_요약은_llm_ask로_하고_길면_자른다(monkeypatch):
    seen = {}

    def fake_ask(prompt, **kwargs):
        seen.update(kwargs, prompt=prompt)
        return "  " + "요" * (graph_agent.SUMMARY_LIMIT + 10)

    monkeypatch.setattr(llm, "ask", fake_ask)
    text = graph_agent.summarize("", [{"q": "연차?", "a": "15일"}])
    assert seen["system"] == graph_agent.SUMMARY_SYSTEM
    assert "Q: 연차?" in seen["prompt"]
    assert text.startswith("요" * graph_agent.SUMMARY_LIMIT)
    assert "10자를 잘랐습니다" in text


# ---------------------------------------------------------------- API


def client_for(model):
    async def make_graph(stack):
        tools = [local_tool(find), local_tool(write_note, read_only=False)]
        return graph_agent.build(tools, chat=model)

    return TestClient(api.create_app(make_graph))


def events(response):
    assert response.status_code == 200, response.text
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_API로_끝난_실행에_이어_묻는다():
    model = FakeModel(final("15일"), final("반차 가능"))
    with client_for(model) as client:
        first = events(client.post("/runs", json={"question": "연차?"}))
        run_id = first[0][1]["run_id"]
        got = events(client.post(f"/runs/{run_id}/messages", json={"question": "반차는?"}))
    assert got[-1] == ("answer", {"text": "반차 가능"})
    assert texts(model.seen[-1]) == ["연차?", "15일", "반차는?"]


def test_승인을_기다리는_실행에는_이어_묻지_못한다():
    model = FakeModel(calls("write_note", {"text": "메모"}))
    with client_for(model) as client:
        got = events(client.post("/runs", json={"question": "메모 남겨"}))
        assert got[-1][0] == "approval"
        run_id = got[0][1]["run_id"]
        response = client.post(f"/runs/{run_id}/messages", json={"question": "다른 거"})
    assert response.status_code == 409
    assert "승인" in response.json()["detail"]
    assert notes == []  # 기다리던 쓰기가 승인 없이 실행되지 않았다


def test_오류로_멈춘_실행에는_이어_묻지_못한다():
    model = FakeModel(llm.RateLimitError("한도"))
    with client_for(model) as client:
        got = events(client.post("/runs", json={"question": "?"}))
        assert got[-1][0] == "error"
        run_id = got[0][1]["run_id"]
        response = client.post(f"/runs/{run_id}/messages", json={"question": "다시"})
    assert response.status_code == 409


def test_없는_실행에는_이어_묻지_못한다():
    with client_for(FakeModel()) as client:
        response = client.post("/runs/nope/messages", json={"question": "?"})
    assert response.status_code == 404
