"""LangGraph 에이전트와 한 턴 chat (가짜 모델·가짜 SDK 응답으로, API 호출 없음)."""

from types import SimpleNamespace as NS

import pytest
from anthropic.types.beta import BetaMessage
from google.genai import types

from playground import llm
from playground.workflows import graph_agent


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


class FakeModel:
    """정해 둔 턴을 차례로 돌려주고, 받은 대화 기록을 남긴다."""

    def __init__(self, *turns: llm.Turn) -> None:
        self.turns = list(turns)
        self.seen: list[list[dict]] = []

    def __call__(self, messages, *, system, tools) -> llm.Turn:
        self.seen.append(list(messages))
        self.tools = tools
        return self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]


def calls(*pairs) -> llm.Turn:
    tool_calls = [llm.ToolCall(f"id-{i}", name, args) for i, (name, args) in enumerate(pairs)]
    return llm.Turn("", tool_calls, {"role": "assistant", "content": "(도구 호출)"})


def final(text: str) -> llm.Turn:
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def test_도구를_부른_뒤_결과를_보고_답한다():
    model = FakeModel(calls(("find", {"query": "연차"})), final("연차는 15일 [1]"))
    graph = graph_agent.build([find], chat=model)
    seen_calls = []
    answer = graph_agent.run("연차?", graph, lambda name, args: seen_calls.append((name, args)))

    assert answer == "연차는 15일 [1]"
    assert seen_calls == [("find", {"query": "연차"})]
    assert [t.name for t in model.tools] == ["find"]
    results = model.seen[1][-1]["content"]  # 두 번째 호출의 마지막 메시지 = 도구 결과
    assert results == [
        {
            "type": "tool_result",
            "tool_use_id": "id-0",
            "content": "연차에 대한 발췌",
            "is_error": False,
        }
    ]


def test_없는_도구와_잘못된_인자는_실패로_돌려주고_계속한다():
    model = FakeModel(calls(("nope", {}), ("find", {"wrong": 1})), final("못 찾음"))
    assert graph_agent.run("?", graph_agent.build([find], chat=model)) == "못 찾음"
    results = model.seen[1][-1]["content"]
    assert [r["is_error"] for r in results] == [True, True]
    assert [r["tool_use_id"] for r in results] == ["id-0", "id-1"]  # 호출마다 결과 하나
    assert "있는 도구: find" in results[0]["content"]
    assert "TypeError" in results[1]["content"]


@pytest.mark.parametrize("max_turns", [2, 20])
def test_도구만_계속_부르면_상한에서_멈춘다(max_turns):
    model = FakeModel(calls(("find", {"query": "또"})))
    graph = graph_agent.build([find], chat=model, max_turns=max_turns)
    # LangGraph 자체 상한(GraphRecursionError)이 아니라 우리 상한에 걸려야 한다
    with pytest.raises(llm.LLMError, match="반복 상한"):
        graph_agent.run("?", graph)
    assert len(model.seen) == max_turns


def test_도구_설명은_타입_힌트와_docstring에서_만든다():
    tool = llm.Tool.from_function(find)
    assert tool.name == "find"
    assert tool.description.startswith("문서를 찾는다")
    assert tool.input_schema["properties"]["query"]["description"] == "검색어."
    assert tool.input_schema["required"] == ["query"]


def test_gemini_도구_결과는_id가_없으면_이름으로_짝짓는다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "gemini")
    message = llm.tool_results_message(
        [(llm.ToolCall("", "find", {}), "결과", False), (llm.ToolCall("c1", "find", {}), "x", True)]
    )
    assert message["parts"] == [
        {"function_response": {"name": "find", "response": {"result": "결과"}}},
        {"function_response": {"name": "find", "response": {"error": "x"}, "id": "c1"}},
    ]
    types.Content.model_validate(message)  # SDK가 받는 형식인지


def test_claude_한_턴은_도구_호출과_보낼_메시지를_꺼낸다(monkeypatch):
    response = BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 3},
            "content": [
                {"type": "thinking", "thinking": "찾아보자", "signature": "sig"},
                {"type": "text", "text": "찾아볼게요"},
                {"type": "tool_use", "id": "toolu_1", "name": "find", "input": {"query": "연차"}},
            ],
        }
    )
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return response

    monkeypatch.setattr(llm, "_claude", lambda: NS(beta=NS(messages=NS(create=create))))
    tools = [llm.Tool.from_function(find)]
    turn = llm.chat([llm.user_message("연차?")], system="규칙", tools=tools)

    assert turn.text == "찾아볼게요"
    assert turn.tool_calls == [llm.ToolCall("toolu_1", "find", {"query": "연차"})]
    assert sent["tools"][0]["name"] == "find"
    # thinking 블록(서명 포함)까지 그대로 다음 요청에 돌려준다
    assert turn.message["role"] == "assistant"
    assert [b["type"] for b in turn.message["content"]] == ["thinking", "text", "tool_use"]
    assert turn.message["content"][0]["signature"] == "sig"


def test_claude_한_턴도_거절이면_에러(monkeypatch):
    response = BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "stop_reason": "refusal",
            "usage": {"input_tokens": 10, "output_tokens": 0},
            "content": [],
        }
    )
    client = NS(beta=NS(messages=NS(create=lambda **kw: response)))
    monkeypatch.setattr(llm, "_claude", lambda: client)
    with pytest.raises(llm.LLMError, match="거절"):
        llm.chat([llm.user_message("?")], system="", tools=[])


def test_gemini_한_턴은_서명을_지켜_돌려준다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "gemini")
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="생각 중", thought=True),
                        types.Part(text="찾아볼게요"),
                        types.Part(
                            function_call=types.FunctionCall(name="find", args={"query": "연차"}),
                            thought_signature=b"\x00sig",
                        ),
                    ],
                ),
            )
        ]
    )
    client = NS(models=NS(generate_content=lambda **kw: response))
    monkeypatch.setattr(llm, "_gemini", lambda: client)
    turn = llm.chat([llm.user_message("연차?")], system="", tools=[llm.Tool.from_function(find)])

    assert turn.text == "찾아볼게요"  # 생각(thought) 조각은 답에서 뺀다
    assert turn.tool_calls == [llm.ToolCall("", "find", {"query": "연차"})]
    restored = types.Content.model_validate(turn.message)
    assert restored.parts[2].thought_signature == b"\x00sig"
