"""OpenAI provider (실제 SDK 타입으로 만든 가짜 응답, API 호출 없음)."""

import json
from types import SimpleNamespace as NS

import pytest
from openai.types.chat import ChatCompletion

from playground import llm, tracing


@pytest.fixture(autouse=True)
def openai_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    monkeypatch.setattr(llm, "MODEL", "gpt-test")


def completion(
    content=None, tool_calls=None, finish_reason="stop", refusal=None, usage=None
) -> ChatCompletion:
    message = {"role": "assistant", "content": content, "refusal": refusal}
    if tool_calls:
        message["tool_calls"] = [
            {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}
            for id_, name, args in tool_calls
        ]
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
            "usage": usage,
        }
    )


class FakeClient:
    """보낸 요청을 모으고 응답을 차례로 준다."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.sent: list[dict] = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.sent.append(json.loads(json.dumps(kwargs)))  # 이후 변경과 상관없이 그때의 요청
        return self.responses.pop(0)


@pytest.fixture
def client(monkeypatch):
    def use(*responses):
        fake = FakeClient(*responses)
        monkeypatch.setattr(llm, "_openai", lambda: fake)
        return fake

    return use


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


def test_한_턴은_도구_호출을_꺼내고_결과는_tool_메시지로_펼쳐_보낸다(client):
    fake = client(
        completion(
            content="찾아볼게요",
            tool_calls=[("call_1", "find", '{"query": "연차"}'), ("call_2", "find", "{}")],
            finish_reason="tool_calls",
        ),
        completion(content="15일입니다"),
    )
    tools = [llm.Tool.from_function(find)]
    messages = [llm.user_message("연차?")]
    turn = llm.chat(messages, system="규칙", tools=tools)

    assert turn.text == "찾아볼게요"
    assert turn.tool_calls == [
        llm.ToolCall("call_1", "find", {"query": "연차"}),
        llm.ToolCall("call_2", "find", {}),
    ]
    sent = fake.sent[0]
    assert sent["model"] == "gpt-test"
    assert sent["messages"] == [
        {"role": "system", "content": "규칙"},
        {"role": "user", "content": "연차?"},
    ]
    assert sent["tools"][0]["function"]["name"] == "find"
    assert sent["tools"][0]["function"]["parameters"]["required"] == ["query"]
    assert "max_completion_tokens" in sent and sent["reasoning_effort"] == "medium"

    messages.append(turn.message)
    results = [(turn.tool_calls[0], "발췌", False), (turn.tool_calls[1], "없음", True)]
    messages.append(llm.tool_results_message(results))
    final = llm.chat(messages, system="규칙", tools=tools)

    assert final.text == "15일입니다" and final.tool_calls == []
    second = fake.sent[1]["messages"]
    assert second[2]["tool_calls"][0]["id"] == "call_1"  # 모델 메시지를 그대로 돌려준다
    # 도구 결과는 호출마다 tool 메시지 하나씩, ID로 짝을 맞춘다
    assert second[3:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": "발췌"},
        {"role": "tool", "tool_call_id": "call_2", "content": "오류: 없음"},
    ]


@pytest.mark.parametrize(
    ("response", "match"),
    [
        (completion(refusal="도와드릴 수 없습니다"), "거절"),
        (completion(content="잘린 답", finish_reason="length"), "잘렸습니다"),
        (completion(finish_reason="content_filter"), "content_filter"),
        (
            completion(tool_calls=[("c", "find", "{깨진")], finish_reason="tool_calls"),
            "JSON 객체가 아닙니다",
        ),
        (
            completion(tool_calls=[("c", "find", "[1]")], finish_reason="tool_calls"),
            "JSON 객체가 아닙니다",
        ),
    ],
)
def test_거절_잘림_필터_깨진_인자는_에러(client, response, match):
    client(response)
    with pytest.raises(llm.LLMError, match=match):
        llm.chat([llm.user_message("?")], system="", tools=[])


def test_ask_json은_json_schema로_요청하고_토큰을_나눠_남긴다(client, monkeypatch):
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 30,
        "total_tokens": 130,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens_details": {"reasoning_tokens": 10},
    }
    fake = client(completion(content='{"route": "faq"}', usage=usage))
    schema = {"type": "object", "properties": {"route": {"type": "string"}}}

    assert llm.ask_json("분류", schema, system="규칙", effort="low") == {"route": "faq"}
    sent = fake.sent[0]
    assert sent["messages"][0] == {"role": "system", "content": "규칙"}
    assert sent["reasoning_effort"] == "low"
    assert sent["response_format"]["json_schema"]["schema"] == schema
    # prompt_tokens에서 캐시분을, completion_tokens에서 추론분을 빼 두 번 세지 않는다
    assert llm.openai_usage(completion(usage=usage)) == {
        "input": 60,
        "input_cached": 40,
        "output": 20,
        "output_reasoning": 10,
    }


def test_에이전트는_도구를_돌리고_상한에서_멈춘다(client, monkeypatch):
    monkeypatch.setattr(tracing, "traced_tool", lambda f: f)
    seen = []
    fake = client(
        completion(
            tool_calls=[("c1", "find", '{"query": "연차"}'), ("c2", "nope", "{}")],
            finish_reason="tool_calls",
        ),
        completion(content="15일"),
    )
    answer = llm.run_agent(
        "연차?", system="규칙", tools=[find], on_tool_call=lambda n, a: seen.append(n)
    )
    assert answer == "15일"
    assert seen == ["find", "nope"]
    tool_messages = fake.sent[1]["messages"][-2:]
    assert tool_messages[0]["content"] == "연차에 대한 발췌"
    assert tool_messages[1]["content"].startswith("오류: 모르는 도구")

    looping = completion(tool_calls=[("c", "find", '{"query": "x"}')], finish_reason="tool_calls")
    client(*[looping] * 3)
    seen.clear()
    with pytest.raises(llm.LLMError, match="반복 상한"):
        llm.run_agent(
            "?",
            system="",
            tools=[find],
            max_iterations=2,
            on_tool_call=lambda n, a: seen.append(n),
        )
    assert seen == ["find", "find"]  # 마지막 턴의 도구 호출은 실행하지 않는다


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("billing_not_active", "billing_not_active"),
        ("insufficient_quota", "insufficient_quota"),
        # 선불 크레딧을 다 쓰면 code는 이렇게, type은 insufficient_quota로 온다 (실제 응답)
        ("credit_balance_exhausted", "insufficient_quota"),
    ],
)
def test_결제_문제는_호출_한도와_구분해_알린다(monkeypatch, code, kind):
    import httpx
    import openai

    def create(**kwargs):
        response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com"))
        raise openai.RateLimitError("429", response=response, body={"code": code, "type": kind})

    monkeypatch.setattr(llm, "_openai", lambda: NS(chat=NS(completions=NS(create=create))))
    with pytest.raises(llm.LLMError, match="결제") as info:
        llm.ask("?")
    assert not isinstance(info.value, llm.RateLimitError)
