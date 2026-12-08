"""그래프용 한 턴 llm.chat과 도구 설명 (실제 SDK 타입으로 만든 가짜 응답, API 호출 없음)."""

from types import SimpleNamespace as NS

import pytest
from anthropic.types.beta import BetaMessage
from google.genai import types

from playground import llm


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
