"""멀티 에이전트: 담당에게 맡기기, 권한 분리(쓰기는 조율자만), 실패·한도 (가짜 모델)."""

import asyncio

import pytest

from playground import llm
from playground.workflows import graph_agent, multi_agent
from playground.workflows.agent_tools import local_tool


@pytest.fixture(autouse=True)
def claude_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")


def search_docs(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return "[source: data/docs/policy.md]\n연차는 15일이다."


def get_ticket(ticket_id: int) -> str:
    """티켓을 본다.

    Args:
        ticket_id: 티켓 번호.
    """
    return f'{{"id": {ticket_id}, "status": "open"}}'


changed: list[tuple[int, str]] = []


def update_ticket_status(ticket_id: int, status: str) -> str:
    """티켓 상태를 바꾼다 (쓰기).

    Args:
        ticket_id: 티켓 번호.
        status: 새 상태.
    """
    changed.append((ticket_id, status))
    return "바꿈"


TOOLS = [
    local_tool(search_docs),
    local_tool(get_ticket),
    local_tool(update_ticket_status, read_only=False),
]


class FakeModel:
    """정해 둔 턴을 차례로 돌려주고, 받은 기록·시스템 프롬프트·도구 이름을 남긴다."""

    def __init__(self, *turns: llm.Turn) -> None:
        self.turns = list(turns)
        self.seen: list[list[dict]] = []
        self.systems: list[str] = []
        self.tools: list[list[str]] = []

    def __call__(self, messages, *, system, tools, on_text=None) -> llm.Turn:
        self.seen.append(list(messages))
        self.systems.append(system)
        self.tools.append([t.name for t in tools])
        return self.turns.pop(0)


def calls(*pairs) -> llm.Turn:
    tool_calls = [llm.ToolCall(f"id-{i}", name, args) for i, (name, args) in enumerate(pairs)]
    return llm.Turn("", tool_calls, {"role": "assistant", "content": "(도구 호출)"})


def final(text: str) -> llm.Turn:
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def run(graph, question="?", **kwargs) -> str:
    return asyncio.run(graph_agent.run(question, graph, **kwargs))


def test_조율자는_담당에게_맡기고_담당은_자기_도구만_본다():
    boss = FakeModel(
        calls(("ask_docs", {"task": "연차 일수"})),
        final("연차는 15일입니다. (data/docs/policy.md)"),
    )
    worker = FakeModel(
        calls(("search_docs", {"query": "연차"})),
        final("15일 [source: data/docs/policy.md]"),
    )
    worker_calls = []
    graph = multi_agent.build(
        TOOLS,
        chat=boss,
        worker_chat=worker,
        on_worker_tool_call=lambda name, args: worker_calls.append(name),
    )
    assert run(graph) == "연차는 15일입니다. (data/docs/policy.md)"

    # 조율자에게는 맡기는 도구와 쓰기 도구만 보인다. 바깥 글을 읽는 도구는 담당에게만
    assert boss.tools[0] == ["ask_docs", "ask_tickets", "update_ticket_status"]
    assert boss.systems[0].startswith(multi_agent.SUPERVISOR)
    assert worker.tools[0] == ["search_docs"]
    assert worker.systems[0].startswith(multi_agent.DOCS_SYSTEM)
    assert worker.seen[0][-1]["content"] == "연차 일수"  # 담당은 새 대화로, 맡은 일만 받는다
    assert worker_calls == ["search_docs"]
    # 담당의 답은 조율자에게 자료 태그로 감싸 돌아간다
    (result,) = boss.seen[1][-1]["content"]
    assert "15일 [source: data/docs/policy.md]" in result["content"]
    assert result["content"].startswith('<자료 id="')


def test_담당에게_쓰기_도구를_줄_수_없다():
    writable = local_tool(get_ticket, read_only=False)
    with pytest.raises(ValueError, match="ask_tickets에 쓰기 도구"):
        multi_agent.build([writable], chat=FakeModel())


def test_쓰기는_조율자가_하고_승인할_때_어느_담당에게_무엇을_맡겼는지_보여_준다():
    changed.clear()
    boss = FakeModel(
        calls(("ask_tickets", {"task": "1번 티켓 상태"})),
        calls(("update_ticket_status", {"ticket_id": 1, "status": "closed"})),
        final("승인이 거절돼 바꾸지 않았습니다."),
    )
    worker = FakeModel(calls(("get_ticket", {"ticket_id": 1})), final("1번은 open"))
    asked, read = [], []

    async def deny(calls_, before):
        asked.extend(calls_)
        read.extend(before)
        return [False] * len(calls_)

    graph = multi_agent.build(TOOLS, chat=boss, worker_chat=worker)
    run(graph, approver=deny)
    assert [a["name"] for a in asked] == ["update_ticket_status"]
    # 승인 화면에는 맡긴 일과 함께 담당이 실제로 읽은 것(via)이 보인다
    (delegated,) = read
    assert (delegated["name"], delegated["args"]) == ("ask_tickets", {"task": "1번 티켓 상태"})
    assert [(r["name"], r["args"]) for r in delegated["via"]] == [("get_ticket", {"ticket_id": 1})]
    lines = graph_agent.describe_read(read)
    assert lines[1].strip().startswith("- ask_tickets")
    assert lines[2].startswith("      - get_ticket")  # 맡긴 일 아래로 들여 쓴다
    assert changed == []


def test_담당이_답하지_못하면_조율자에게_실패로_돌려준다():
    boss = FakeModel(calls(("ask_docs", {"task": "연차"})), final("찾지 못했습니다."))
    worker = FakeModel(calls(("search_docs", {"query": "연차"})))  # 상한(1회)까지 도구만 부른다
    errors = []
    graph = multi_agent.build(
        TOOLS,
        chat=boss,
        worker_chat=worker,
        worker_turns=1,
        on_worker_error=lambda name, e: errors.append((name, type(e))),
    )
    assert run(graph) == "찾지 못했습니다."
    assert errors == [("ask_docs", llm.LLMError)]  # 평가가 끝까지 못 돈 시도를 알 수 있다
    (result,) = boss.seen[1][-1]["content"]
    assert result["is_error"] is True
    assert "ask_docs 담당이 답하지 못했습니다" in result["content"]


def test_맡길_일이_비면_담당을_부르지_않는다():
    boss = FakeModel(calls(("ask_docs", {"task": " "})), final("끝"))
    graph = multi_agent.build(TOOLS, chat=boss, worker_chat=FakeModel())
    run(graph)
    (result,) = boss.seen[1][-1]["content"]
    assert result["is_error"] is True and "task" in result["content"]


def test_담당이_호출_한도에_걸리면_그대로_올린다():
    def limited(messages, *, system, tools, on_text=None):
        raise llm.RateLimitError("하루 한도")

    boss = FakeModel(calls(("ask_docs", {"task": "연차"})))
    graph = multi_agent.build(TOOLS, chat=boss, worker_chat=limited)
    with pytest.raises(llm.RateLimitError):
        run(graph)


def test_맡을_도구가_없는_담당은_만들지_않는다():
    boss = FakeModel(final("끝"))
    run(multi_agent.build([local_tool(search_docs)], chat=boss))
    assert boss.tools[0] == ["ask_docs"]


def test_담당이_읽은_문서_출처도_승인_화면에_남는다():
    boss = FakeModel(
        calls(("ask_docs", {"task": "연차 규정"})),
        calls(("update_ticket_status", {"ticket_id": 1, "status": "closed"})),
        final("끝"),
    )
    worker = FakeModel(calls(("search_docs", {"query": "연차"})), final("15일"))  # 답에 출처 없음
    read = []
    run(multi_agent.build(TOOLS, chat=boss, worker_chat=worker), approver=approve(read))
    assert read[0]["via"][0]["sources"] == ["data/docs/policy.md"]


def test_담당이_읽은_문서도_화면에_알린다():
    boss = FakeModel(calls(("ask_docs", {"task": "연차 규정"})), final("끝"))
    worker = FakeModel(calls(("search_docs", {"query": "연차"})), final("15일"))
    graph = multi_agent.build(TOOLS, chat=boss, worker_chat=worker)

    async def collect():
        config = {"configurable": {"thread_id": "t"}}
        inputs = graph_agent.initial_state("연차?")
        return [e async for e in graph_agent.events(graph, inputs, config)]

    found = [e["sources"] for e in asyncio.run(collect()) if e["type"] == "sources"]
    assert found == [["data/docs/policy.md"]]


def approve(read):
    async def deny(calls_, before):
        read.extend(before)
        return [False] * len(calls_)

    return deny


def test_담당도_요청한_사용자로_고른_파일에서만_찾는다():
    from playground.rag import acl

    seen = []

    def search_docs(query: str) -> str:
        """문서를 찾는다.

        Args:
            query: 검색어.
        """
        seen.append((acl.current_user(), acl.chosen_files()))
        return "발췌"

    boss = FakeModel(calls(("ask_docs", {"task": "연차"})), final("답"))
    worker = FakeModel(calls(("search_docs", {"query": "연차"})), final("15일"))
    graph = multi_agent.build([local_tool(search_docs)], chat=boss, worker_chat=worker)
    config = {"configurable": {"thread_id": "t", "user": "kim"}}

    async def drain():
        inputs = graph_agent.initial_state("?", ["a.md"])
        return [e async for e in graph_agent.events(graph, inputs, config)]

    assert asyncio.run(drain())[-1] == {"type": "answer", "text": "답"}
    assert seen == [("kim", ["a.md"])]
    assert acl.chosen_files() is None
