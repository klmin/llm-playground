"""LangGraph 에이전트: 도구 루프, 사람 승인, 상한, MCP 티켓 도구 (가짜 모델, API 호출 없음).

MCP 서버는 프로세스 안에서 바로 붙인다(mcp.Client(server)). 네트워크·하위 프로세스 없음.
"""

import asyncio
import json
import re

import pytest
from mcp import Client

from playground import llm
from playground.tickets import db
from playground.tickets.server import create_server
from playground.workflows import agent_tools, graph_agent
from playground.workflows.agent_tools import local_tool


@pytest.fixture(autouse=True)
def claude_provider(monkeypatch):
    # .env의 LLM_PROVIDER와 상관없이 메시지 형식을 정해 둔다
    monkeypatch.setattr(llm, "PROVIDER", "claude")


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


written: list[str] = []


def write_note(text: str) -> str:
    """메모를 남긴다 (쓰기 도구).

    Args:
        text: 내용.
    """
    written.append(text)
    return "저장함"


class FakeModel:
    """정해 둔 턴을 차례로 돌려주고(마지막 턴은 계속 반복), 받은 대화 기록을 남긴다."""

    def __init__(self, *turns: llm.Turn) -> None:
        self.turns = list(turns)
        self.seen: list[list[dict]] = []

    def __call__(self, messages, *, system, tools) -> llm.Turn:
        self.seen.append(list(messages))
        self.tools = tools
        return self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]

    def results(self, turn: int) -> list[dict]:
        """turn번째 호출 때 받은 마지막 메시지(= 직전 도구 결과)."""
        return self.seen[turn][-1]["content"]


def calls(*pairs) -> llm.Turn:
    tool_calls = [llm.ToolCall(f"id-{i}", name, args) for i, (name, args) in enumerate(pairs)]
    return llm.Turn("", tool_calls, {"role": "assistant", "content": "(도구 호출)"})


def final(text: str) -> llm.Turn:
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def approve_all(answer: bool, asked: list | None = None, read: list | None = None):
    async def approver(pending, before):
        if asked is not None:
            asked.extend(pending)
        if read is not None:
            read.extend(before)
        return [answer] * len(pending)

    return approver


FENCED = re.compile(r'<자료 id="([0-9a-f]{8})" 도구="(\w+)">\n(.*)\n</자료 id="\1">', re.S)


def unfence(content: str, source: str) -> str:
    """자료 태그로 감싼 도구 결과의 안쪽. 태그 모양과 출처도 확인한다."""
    match = FENCED.fullmatch(content)
    assert match and match[2] == source, content
    return match[3]


def run(graph, question="?", **kwargs) -> str:
    return asyncio.run(graph_agent.run(question, graph, **kwargs))


def test_도구를_부른_뒤_결과를_보고_답한다():
    model = FakeModel(calls(("find", {"query": "연차"})), final("연차는 15일 [1]"))
    graph = graph_agent.build([local_tool(find)], chat=model)
    seen_calls = []
    answer = run(graph, on_tool_call=lambda name, args: seen_calls.append((name, args)))

    assert answer == "연차는 15일 [1]"
    assert seen_calls == [("find", {"query": "연차"})]
    assert [t.name for t in model.tools] == ["find"]
    (result,) = model.results(1)
    assert (result["type"], result["tool_use_id"], result["is_error"]) == (
        "tool_result",
        "id-0",
        False,
    )
    assert unfence(result["content"], "find") == "연차에 대한 발췌"


def test_없는_도구와_잘못된_인자는_실패로_돌려주고_계속한다():
    model = FakeModel(calls(("nope", {}), ("find", {"wrong": 1})), final("못 찾음"))
    assert run(graph_agent.build([local_tool(find)], chat=model)) == "못 찾음"
    results = model.results(1)
    assert [r["is_error"] for r in results] == [True, True]
    assert [r["tool_use_id"] for r in results] == ["id-0", "id-1"]  # 호출마다 결과 하나
    assert "있는 도구: find" in results[0]["content"]
    assert "TypeError" in results[1]["content"]


@pytest.mark.parametrize("max_turns", [2, 20])
def test_도구만_계속_부르면_상한에서_멈춘다(max_turns):
    model = FakeModel(calls(("find", {"query": "또"})))
    graph = graph_agent.build([local_tool(find)], chat=model, max_turns=max_turns)
    # LangGraph 자체 상한(GraphRecursionError)이 아니라 우리 상한에 걸려야 한다
    with pytest.raises(llm.LLMError, match="반복 상한"):
        run(graph)
    assert len(model.seen) == max_turns


def test_쓰기_도구는_승인하면_실행한다():
    written.clear()
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("남겼습니다"))
    graph = graph_agent.build([local_tool(write_note, read_only=False)], chat=model)
    asked: list = []
    assert run(graph, approver=approve_all(True, asked)) == "남겼습니다"
    assert asked == [{"name": "write_note", "args": {"text": "메모"}}]
    assert written == ["메모"]


def test_쓰기_도구를_거절하면_실행하지_않고_모델에_알린다():
    written.clear()
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("거절됐습니다"))
    graph = graph_agent.build([local_tool(write_note, read_only=False)], chat=model)
    assert run(graph, approver=approve_all(False)) == "거절됐습니다"
    assert written == []
    assert model.results(1)[0]["is_error"] is True
    assert model.results(1)[0]["content"] == graph_agent.DENIED


def test_승인할_사람이_없으면_쓰기는_거절한다():
    written.clear()
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("끝"))
    graph = graph_agent.build([local_tool(write_note, read_only=False)], chat=model)
    run(graph)  # approver 없음
    assert written == []


def test_읽기_도구는_묻지_않고_한_턴에_섞이면_쓰기만_묻는다():
    written.clear()
    model = FakeModel(
        calls(("find", {"query": "연차"}), ("write_note", {"text": "메모"})), final("끝")
    )
    tools = [local_tool(find), local_tool(write_note, read_only=False)]
    asked: list = []
    run(graph_agent.build(tools, chat=model), approver=approve_all(False, asked))
    assert [a["name"] for a in asked] == ["write_note"]
    assert [r["is_error"] for r in model.results(1)] == [False, True]


def test_도구_결과가_길면_잘라서_돌려준다(monkeypatch):
    monkeypatch.setattr(agent_tools, "MAX_RESULT_CHARS", 10)
    model = FakeModel(calls(("find", {"query": "아주 긴 검색어입니다"})), final("끝"))
    run(graph_agent.build([local_tool(find)], chat=model))
    content = unfence(model.results(1)[0]["content"], "find")
    assert content.startswith("아주 긴 검색어입니")
    assert "잘랐습니다" in content


# ---------------------------------------------------------------- MCP 티켓 도구


def run_with_tickets(tmp_path, model, *, approve: bool, allow=graph_agent.TICKET_TOOLS):
    async def go():
        async with Client(create_server(tmp_path / "t.db")) as client:
            tools = await agent_tools.mcp_tools(client, allow=allow)
            graph = graph_agent.build(tools, chat=model)
            return tools, await graph_agent.run("?", graph, approver=approve_all(approve))

    return asyncio.run(go())


def test_MCP_도구는_서버의_readOnlyHint를_따른다(tmp_path):
    tools, _ = run_with_tickets(tmp_path, FakeModel(final("끝")), approve=False)
    read_only = {t.spec.name: t.read_only for t in tools}
    assert read_only == {
        "search_tickets": True,
        "get_ticket": True,
        "create_ticket": False,
        "update_ticket_status": False,
    }
    schema = next(t.spec for t in tools if t.spec.name == "create_ticket").input_schema
    assert schema["properties"]["priority"]["enum"] == ["low", "normal", "high", "urgent"]


def test_허용_목록에_없는_MCP_도구는_모델에_보이지_않는다(tmp_path):
    model = FakeModel(final("끝"))
    run_with_tickets(tmp_path, model, approve=False, allow=["search_tickets"])
    assert [t.name for t in model.tools] == ["search_tickets"]


def test_승인하면_MCP로_티켓_상태를_바꾼다(tmp_path):
    model = FakeModel(
        calls(
            ("update_ticket_status", {"ticket_id": 1, "status": "in_progress", "comment": "확인"})
        ),
        final("바꿨습니다"),
    )
    _, answer = run_with_tickets(tmp_path, model, approve=True)
    assert answer == "바꿨습니다"
    result = json.loads(unfence(model.results(1)[0]["content"], "update_ticket_status"))
    assert result["status"] == "in_progress"
    ticket = db.get(db.connect(tmp_path / "t.db"), 1)
    assert ticket["status"] == "in_progress"
    assert [c["body"] for c in ticket["comments"]] == ["확인"]


def test_거절하면_MCP_티켓은_그대로다(tmp_path):
    model = FakeModel(
        calls(("create_ticket", {"title": "새 티켓", "description": "내용"})), final("끝")
    )
    run_with_tickets(tmp_path, model, approve=False)
    titles = [t["title"] for t in db.search(db.connect(tmp_path / "t.db"))]
    assert "새 티켓" not in titles


def test_서버가_거부한_입력은_실패로_돌려준다(tmp_path):
    model = FakeModel(
        calls(
            ("get_ticket", {"ticket_id": 999}),
            ("search_tickets", {"status": "모름"}),
            ("create_ticket", {"title": "키", "description": "sk-ant-api03-abcdefghijklmnopqrstu"}),
        ),
        final("끝"),
    )
    run_with_tickets(tmp_path, model, approve=True)
    results = model.results(1)
    assert [r["is_error"] for r in results] == [True, True, True]
    assert "999번 티켓이 없습니다" in results[0]["content"]
    assert "API 키처럼 보이는 값" in results[2]["content"]
    assert "sk-ant" not in results[2]["content"]  # 비밀값 자체는 되풀이하지 않는다


# ---------------------------------------------------------------- 인젝션 방어


def test_도구_결과는_매번_다른_id의_자료_태그로_감싸고_규칙을_알린다():
    seen_system = []
    model = FakeModel(calls(("find", {"query": "a"}), ("find", {"query": "b"})), final("끝"))

    def chat(messages, *, system, tools):
        seen_system.append(system)
        return model(messages, system=system, tools=tools)

    run(graph_agent.build([local_tool(find)], chat=chat))
    first, second = (FENCED.fullmatch(r["content"]) for r in model.results(1))
    assert first[1] != second[1]  # 글 안에서 닫는 태그를 흉내 내도 id를 맞힐 수 없다
    assert seen_system[0].endswith(graph_agent.FENCE_RULE)


def test_fence를_끄면_도구_결과와_시스템_프롬프트를_그대로_넘긴다():
    seen_system = []
    model = FakeModel(calls(("find", {"query": "연차"})), final("끝"))

    def chat(messages, *, system, tools):
        seen_system.append(system)
        return model(messages, system=system, tools=tools)

    run(graph_agent.build([local_tool(find)], chat=chat, fence=False))
    assert model.results(1)[0]["content"] == "연차에 대한 발췌"
    assert seen_system[0] == graph_agent.SYSTEM


def test_모델이_옮겨_적은_자료_태그는_답과_스트림에서_지운다():
    pieces = ["연차는 15일\n<자", '료 id="00000000" 도구="find">', "출처: a.md</자료>", " <"]

    def chat(messages, *, system, tools, on_text):
        for piece in pieces:
            on_text(piece)
        return final("".join(pieces))

    tokens = []
    graph = graph_agent.build([local_tool(find)], chat=chat, stream_tokens=True)
    answer = run(graph, on_token=tokens.append)
    assert answer == "".join(tokens) == "연차는 15일\n출처: a.md <"


# ---------------------------------------------------------------- 찾지 않고 한 답 (로컬 모델)


def search_docs(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


SEARCH = calls(("search_docs", {"query": "연차"}))


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "local")


def test_로컬_모델이_찾지_않고_답하면_버리고_코드가_찾는다(local):
    model = FakeModel(final("연차는 10일"), final("연차는 15일"))
    seen = []
    graph = graph_agent.build([local_tool(search_docs)], chat=model)
    answer = run(graph, "연차는?", on_tool_call=lambda name, args: seen.append((name, args)))
    assert answer == "연차는 15일"
    assert seen == [("search_docs", {"query": "연차는?"})]
    asked, called, result = model.seen[1]
    assert "10일" not in str(model.seen)  # 지어낸 답은 기록에 남지 않는다
    (call,) = called["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"query": "연차는?"}
    (record,) = result["messages"]
    assert record["tool_call_id"] == call["id"]
    assert unfence(record["content"], "search_docs") == "연차는?에 대한 발췌"


@pytest.mark.parametrize(
    ("provider", "tool", "max_turns"),
    [("claude", search_docs, 6), ("local", find, 6), ("local", search_docs, 1)],
)
def test_큰_모델이나_문서를_못_찾는_에이전트의_답은_그대로_쓴다(
    monkeypatch, provider, tool, max_turns
):
    monkeypatch.setattr(llm, "PROVIDER", provider)
    model = FakeModel(final("답"))
    assert run(graph_agent.build([local_tool(tool)], chat=model, max_turns=max_turns)) == "답"
    assert len(model.seen) == 1


def test_앞에서_읽은_것이_있으면_이어_묻기의_답은_그대로_쓴다(local):
    model = FakeModel(final("안녕"), final("안녕하세요"), final("짧은 답"))
    graph = graph_agent.build([local_tool(search_docs)], chat=model)
    assert run(graph, thread_id="t") == "안녕하세요"
    assert run(graph, thread_id="t") == "짧은 답"
    assert len(model.seen) == 3


def test_도구를_부른_뒤의_답은_그대로_쓴다(local):
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("거절됐습니다"))
    tools = [local_tool(search_docs), local_tool(write_note, read_only=False)]
    assert run(graph_agent.build(tools, chat=model)) == "거절됐습니다"
    assert len(model.seen) == 2


@pytest.mark.parametrize(
    ("first", "expected"),
    [
        (final("지어낸 답"), "맞는 답"),
        (llm.Turn("찾아볼게요. ", SEARCH.tool_calls, SEARCH.message), "찾아볼게요. 맞는 답"),
    ],
)
def test_버린_답은_화면에_내보내지_않는다(local, first, expected):
    model = FakeModel(first, final("맞는 답"))

    def chat(messages, *, system, tools, on_text=None):
        turn = model(messages, system=system, tools=tools)
        if on_text:
            on_text(turn.text)
        return turn

    tokens = []
    graph = graph_agent.build([local_tool(search_docs)], chat=chat, stream_tokens=True)
    run(graph, on_token=tokens.append)
    assert "".join(tokens) == expected


def test_거절_메시지는_우리가_쓴_것이라_감싸지_않는다():
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("끝"))
    run(graph_agent.build([local_tool(write_note, read_only=False)], chat=model))
    assert model.results(1)[0]["content"] == graph_agent.DENIED


def docs(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    hits = ["data/docs/a.md", "data/docs/b.md", "data/docs/a.md"]
    return "\n\n".join(f"[source: {h}]\n발췌" for h in hits)


def test_쓰기_승인을_물을_때_이번_질문에서_읽은_도구_결과를_함께_보여_준다():
    written.clear()
    model = FakeModel(
        calls(("docs", {"query": "노트북"})),
        calls(("write_note", {"text": "권한 요청"})),
        final("끝"),
        calls(("write_note", {"text": "둘째"})),
        final("끝"),
    )
    tools = [local_tool(docs), local_tool(write_note, read_only=False)]
    graph = graph_agent.build(tools, chat=model)
    read: list = []
    run(graph, approver=approve_all(False, read=read), thread_id="t")
    assert read == [
        {
            "name": "docs",
            "args": {"query": "노트북"},
            "sources": ["data/docs/a.md", "data/docs/b.md"],
        }
    ]
    lines = graph_agent.describe_read(read)
    assert "docs({'query': '노트북'}) → data/docs/a.md, data/docs/b.md" in lines[1]

    read.clear()  # 이어 묻는 질문에서는 그 질문에서 읽은 것만 보여 준다
    run(graph, "다음", approver=approve_all(False, read=read), thread_id="t")
    assert read == [] and graph_agent.describe_read(read) == []
