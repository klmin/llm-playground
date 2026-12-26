"""OpenAI provider (실제 SDK 타입으로 만든 가짜 응답, API 호출 없음)."""

import json
from types import SimpleNamespace as NS

import pytest
from openai.types.chat import ChatCompletion

from openai_fakes import REASONING, response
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

    def __init__(self, *answers):
        self.answers = list(answers)
        self.sent: list[dict] = []
        self.chat = NS(completions=NS(create=self.create))
        self.responses = NS(create=self.create)

    def create(self, **kwargs):
        self.sent.append(json.loads(json.dumps(kwargs)))  # 이후 변경과 상관없이 그때의 요청
        return self.answers.pop(0)


@pytest.fixture
def client(monkeypatch):
    def use(*answers):
        fake = FakeClient(*answers)
        monkeypatch.setattr(llm, "_openai", lambda: fake)
        return fake

    return use


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


USAGE = {
    "input_tokens": 100,
    "output_tokens": 30,
    "total_tokens": 130,
    "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 10},
}


def test_한_턴은_도구_호출을_꺼내고_모델이_쓴_것은_추론까지_그대로_돌려준다(client):
    calls = [("call_1", "find", '{"query": "연차"}'), ("call_2", "find", "{}")]
    fake = client(response("찾아볼게요", calls, reasoning=True), response("15일입니다"))
    tools = [llm.Tool.from_function(find)]
    messages = [llm.user_message("연차?")]
    turn = llm.chat(messages, system="규칙", tools=tools)

    assert turn.text == "찾아볼게요"
    assert turn.tool_calls == [
        llm.ToolCall("call_1", "find", {"query": "연차"}),
        llm.ToolCall("call_2", "find", {}),
    ]
    sent = fake.sent[0]
    assert (sent["model"], sent["instructions"]) == ("gpt-test", "규칙")
    assert sent["input"] == [{"role": "user", "content": "연차?"}]
    assert (sent["tools"][0]["name"], sent["tools"][0]["strict"]) == ("find", False)
    assert sent["tools"][0]["parameters"]["required"] == ["query"]
    assert sent["reasoning"] == {"effort": "medium"} and sent["max_output_tokens"] == 16000
    assert sent["store"] is False  # 대화를 OpenAI에 저장하지 않는다

    messages.append(json.loads(json.dumps(turn.message)))  # 체크포인트에 저장할 수 있다
    results = [(turn.tool_calls[0], "발췌", False), (turn.tool_calls[1], "없음", True)]
    messages.append(llm.tool_results_message(results))
    final = llm.chat(messages, system="규칙", tools=tools)

    assert final.text == "15일입니다" and final.tool_calls == []
    second = fake.sent[1]["input"]
    assert second[1] == REASONING
    assert [item["type"] for item in second[2:5]] == ["message", "function_call", "function_call"]
    assert second[5:] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "발췌"},
        {"type": "function_call_output", "call_id": "call_2", "output": "오류: 없음"},
    ]


def test_Chat_Completions로_받던_때의_기록도_이어_간다(client):
    fake = client(response("15일입니다"))
    call = llm.ToolCall("call_1", "find", {"query": "연차"})
    history = [
        llm.user_message("연차?"),
        {
            "role": "assistant",
            "content": "찾아볼게요",
            "tool_calls": [llm._openai_call(call.id, call.name, call.args)],
        },
        llm.tool_results_message([(call, "발췌", False)]),
    ]
    llm.chat(history, system="", tools=[])
    assert fake.sent[0]["input"][1:] == [
        {"role": "assistant", "content": "찾아볼게요"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "find",
            "arguments": '{"query": "연차"}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "발췌"},
    ]
    assert "instructions" not in fake.sent[0] and "tools" not in fake.sent[0]


@pytest.mark.parametrize(
    ("answer", "match"),
    [
        (response(refusal="도와드릴 수 없습니다"), "거절"),
        (response("잘린 답", stopped="max_output_tokens"), "잘렸습니다"),
        (response(stopped="content_filter"), "content_filter"),
        (response(), "비어 있습니다"),
        (response(error=("invalid_prompt", "잘못된 요청")), "잘못된 요청"),
        (response(tool_calls=[("c", "find", "{깨진")]), "JSON 객체가 아닙니다"),
        (response(tool_calls=[("c", "find", "[1]")]), "JSON 객체가 아닙니다"),
    ],
)
def test_거절_잘림_필터_깨진_인자는_다른_모델로_넘기지_않는_에러(client, answer, match):
    client(answer)
    with pytest.raises(llm.LLMError, match=match) as info:
        llm.chat([llm.user_message("?")], system="", tools=[])
    assert not isinstance(info.value, llm.ModelUnavailableError)


@pytest.mark.parametrize(
    ("code", "error"),
    [("server_error", llm.ModelUnavailableError), ("rate_limit_exceeded", llm.RateLimitError)],
)
def test_응답에_담겨_온_서버_오류와_한도는_넘길_수_있는_에러(client, code, error):
    client(response(error=(code, "잠시 뒤에")))
    with pytest.raises(error, match="잠시 뒤에"):
        llm.chat([llm.user_message("?")], system="", tools=[])


@pytest.mark.parametrize(
    ("schema", "strict"),
    [
        ({"required": ["a"], "additionalProperties": False}, True),
        ({"required": ["a"]}, False),
        ({"additionalProperties": False}, False),
    ],
)
def test_strict로_받을_수_있는_스키마만_strict로_보낸다(client, schema, strict):
    inner = {"type": "object", "properties": {"a": {"type": "string"}}, **schema}
    outer = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": inner}},
        "required": ["items"],
        "additionalProperties": False,
    }
    fake = client(completion(content="{}"))
    llm.ask_json("?", outer)
    assert fake.sent[0]["response_format"]["json_schema"]["strict"] is strict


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
    assert llm.openai_usage(response("답", usage=USAGE)) == llm.openai_usage(
        completion(usage=usage)
    )


def test_에이전트는_도구를_돌리고_상한에서_멈춘다(client, monkeypatch):
    monkeypatch.setattr(tracing, "traced_tool", lambda f: f)
    seen = []
    fake = client(
        response(tool_calls=[("c1", "find", '{"query": "연차"}'), ("c2", "nope", "{}")]),
        response(content="15일"),
    )
    answer = llm.run_agent(
        "연차?", system="규칙", tools=[find], on_tool_call=lambda n, a: seen.append(n)
    )
    assert answer == "15일"
    assert seen == ["find", "nope"]
    tool_messages = fake.sent[1]["input"][-2:]
    assert tool_messages[0]["output"] == "연차에 대한 발췌"
    assert tool_messages[1]["output"].startswith("오류: 모르는 도구")

    looping = response(tool_calls=[("c", "find", '{"query": "x"}')])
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
