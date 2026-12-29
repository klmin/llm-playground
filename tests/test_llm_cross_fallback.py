"""회사 간 폴백: 같은 회사 모델이 모두 막히면 로컬 모델(FALLBACK_PROVIDER=local)로 넘긴다."""

import json
from types import SimpleNamespace as NS

import pytest
from openai.types.chat import ChatCompletion

from openai_fakes import response
from playground import llm


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(llm, "FALLBACK_PROVIDER", "local")
    monkeypatch.setattr(llm, "LOCAL_FALLBACK_MODEL", "qwen-test")
    monkeypatch.setattr(llm, "LOCAL_THINKING", False)
    monkeypatch.setattr(llm, "MODEL", "main")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", [])
    monkeypatch.setattr(llm, "_cooling", {})


def completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}
            for id_, name, args in tool_calls
        ]
    finish = "tool_calls" if tool_calls else "stop"
    return ChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "x",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        }
    )


class Local:
    """로컬 서버 흉내. 받은 요청을 남기고 준비한 응답을 차례로 준다."""

    def __init__(self, monkeypatch, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []
        client = NS(chat=NS(completions=NS(create=self.create)))
        monkeypatch.setattr(llm, "_local_client", client)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def blocked(*args, **kwargs):
    raise llm.RateLimitError("한도")


# ---------------------------------------------------------------- 기록 바꾸기


def test_claude_history_becomes_openai():
    messages = [
        {"role": "user", "content": "9월 판매 상위는?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "표를 보자", "signature": "sig"},
                {"type": "text", "text": "찾아볼게요."},
                {"type": "tool_use", "id": "toolu_1", "name": "run_sql", "input": {"sql": "S"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [{"type": "text", "text": "원두"}],
                    "is_error": False,
                },
                {"type": "text", "text": "가격도 알려 줘"},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t2", "is_error": True}],
        },
    ]
    assert llm._as_openai(messages) == [
        {"role": "user", "content": "9월 판매 상위는?"},
        {
            "role": "assistant",
            "content": "찾아볼게요.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": '{"sql": "S"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "원두"},
        {"role": "user", "content": "가격도 알려 줘"},
        {"role": "tool", "tool_call_id": "t2", "content": "오류: "},
    ]


def test_openai_history_keeps_tool_calls():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {
            "role": "tool_results",
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": "r"}],
        },
    ]
    assert llm._as_openai(messages) == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"},
    ]


def test_gemini_history_pairs_calls_without_id_in_order():
    messages = [
        {"role": "user", "parts": [{"text": "질문"}]},
        {
            "role": "model",
            "parts": [
                {"text": "생각 중", "thought": True},
                {"function_call": {"name": "a", "args": {"x": 1}}, "thought_signature": "c2ln"},
                {"function_call": {"name": "b", "args": {}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"function_response": {"name": "a", "response": {"result": "1"}}},
                {"function_response": {"name": "b", "response": {"error": "없음"}}},
            ],
        },
        {"role": "model", "parts": [{"text": "답"}]},
    ]
    out = llm._as_openai(messages)
    ids = [c["id"] for c in out[1]["tool_calls"]]
    assert out[0] == {"role": "user", "content": "질문"}
    assert out[1]["content"] is None  # 생각은 옮기지 않는다
    assert [c["function"]["name"] for c in out[1]["tool_calls"]] == ["a", "b"]
    assert len(set(ids)) == 2
    assert out[2] == {"role": "tool", "tool_call_id": ids[0], "content": "1"}
    assert out[3] == {"role": "tool", "tool_call_id": ids[1], "content": "오류: 없음"}
    assert out[4] == {"role": "assistant", "content": "답"}


# ---------------------------------------------------------------- ask


def test_ask_goes_local_when_cloud_is_blocked(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_ask", blocked)
    local = Local(monkeypatch, completion("로컬 답"))

    assert llm.ask("질문", system="시스템", max_tokens=100) == "로컬 답"
    sent = local.requests[0]
    assert sent["model"] == "qwen-test"
    assert sent["messages"] == [
        {"role": "system", "content": "시스템"},
        {"role": "user", "content": "질문"},
    ]
    # 로컬 서버용 설정 (클라우드가 claude여도)
    assert sent["max_tokens"] == 100
    assert sent["reasoning_effort"] == "none"


def test_ask_does_not_go_local_when_off(monkeypatch):
    monkeypatch.setattr(llm, "FALLBACK_PROVIDER", "")
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_ask", blocked)
    local = Local(monkeypatch)

    with pytest.raises(llm.RateLimitError):
        llm.ask("질문")
    assert local.requests == []


def test_ask_does_not_go_local_on_refusal(monkeypatch):
    def refuses(*args, **kwargs):
        raise llm.LLMError("거절")

    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_ask", refuses)
    local = Local(monkeypatch)

    with pytest.raises(llm.LLMError, match="거절"):
        llm.ask("질문")
    assert local.requests == []


def test_cooling_cloud_is_skipped(monkeypatch):
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        raise llm.RateLimitError("한도")

    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_ask", counted)
    Local(monkeypatch, completion("1"), completion("2"))

    assert llm.ask("a") == "1"
    assert llm.ask("b") == "2"  # 한도로 쉬는 동안은 클라우드를 부르지 않고 바로 로컬로
    assert len(calls) == 1


def test_local_server_down_is_reported(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "gemini")
    monkeypatch.setattr(llm, "_gemini_ask", blocked)
    Local(monkeypatch, llm.ModelUnavailableError("로컬 서버가 꺼져 있습니다"))

    with pytest.raises(llm.ModelUnavailableError, match="로컬"):
        llm.ask("질문")


# ---------------------------------------------------------------- chat (그래프)


def test_chat_goes_local_and_stays_there(monkeypatch):
    claude_calls = []

    def claude_chat(messages, *args, **kwargs):
        claude_calls.append(messages)
        raise llm.ModelUnavailableError("과부하")

    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_chat", claude_chat)
    local = Local(
        monkeypatch,
        completion(tool_calls=[("call_1", "run_sql", '{"sql": "S"}')]),
        completion("원두 17개"),
    )
    tools = [llm.Tool("run_sql", "SQL", {"type": "object"})]

    messages = [llm.user_message("9월 판매 상위는?")]
    turn = llm.chat(messages, system="시스템", tools=tools)
    assert turn.model == "qwen-test"
    assert turn.tool_calls == [llm.ToolCall("call_1", "run_sql", {"sql": "S"})]
    assert turn.message["_from"] == "local"

    # 그래프는 원래 회사(claude) 형식으로 도구 결과를 붙인다
    messages += [turn.message, llm.tool_results_message([(turn.tool_calls[0], "원두", False)])]
    turn = llm.chat(messages, system="시스템", tools=tools)
    assert turn.text == "원두 17개"
    assert len(claude_calls) == 1  # 로컬 메시지가 기록에 있으면 클라우드에 보내지 않는다
    assert local.requests[1]["messages"][1:] == [
        {"role": "user", "content": "9월 판매 상위는?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": '{"sql": "S"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "원두"},
    ]
    assert local.requests[1]["tools"][0]["function"]["name"] == "run_sql"


def test_chat_does_not_go_local_after_streaming(monkeypatch):
    def claude_chat(messages, system, tools, effort, max_tokens, gen, model, on_text=None):
        on_text("반쯤")
        raise llm.ModelUnavailableError("끊김")

    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_chat", claude_chat)
    local = Local(monkeypatch)

    with pytest.raises(llm.ModelUnavailableError):
        llm.chat([llm.user_message("q")], system="s", tools=[], on_text=lambda t: None)
    assert local.requests == []  # 이미 내보낸 글이 있으면 같은 글이 두 번 나가지 않게 멈춘다


# ---------------------------------------------------------------- run_agent


def lookup(city: str) -> str:
    """도시 매출을 찾는다.

    Args:
        city: 도시 이름
    """
    return f"{city} 4,683,000"


def test_agent_restarts_on_local_before_tools_ran(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "gemini")
    monkeypatch.setattr(llm, "_gemini_agent", blocked)
    local = Local(
        monkeypatch,
        completion(tool_calls=[("c1", "lookup", json.dumps({"city": "대구"}))]),
        completion("대구가 1위"),
    )

    answer = llm.run_agent("1위 도시는?", system="s", tools=[lookup])
    assert answer == "대구가 1위"
    assert all(r["model"] == "qwen-test" for r in local.requests)
    # 도구 결과는 Gemini 형식이 아니라 OpenAI tool 메시지로 간다
    assert local.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "대구 4,683,000",
    }


def test_agent_does_not_restart_after_tools_ran(monkeypatch):
    def fails_after_tool(question, system, tools, max_iterations, on_tool_call, obs, model):
        tools[0](city="대구")
        raise llm.ModelUnavailableError("과부하")

    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude_agent", fails_after_tool)
    local = Local(monkeypatch)

    with pytest.raises(llm.ModelUnavailableError):
        llm.run_agent("q", system="s", tools=[lookup])
    assert local.requests == []


def test_openai_agent_continues_on_local_mid_loop(monkeypatch):
    cloud = [
        response(tool_calls=[("c1", "lookup", json.dumps({"city": "부산"}))], reasoning=True),
        llm.RateLimitError("한도"),
    ]

    def cloud_create(**kwargs):
        item = cloud.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm, "PROVIDER", "openai")
    monkeypatch.setattr(llm, "_openai", lambda: NS(responses=NS(create=cloud_create)))
    local = Local(monkeypatch, completion("부산 2위"))

    assert llm.run_agent("q", system="s", tools=[lookup]) == "부산 2위"
    # 기록 형식이 같아 처음부터 다시 돌지 않고, 실행한 도구 결과를 그대로 넘긴다
    sent = local.requests[0]["messages"]
    assert sent[-1]["content"] == "부산 4,683,000"
    assert set(sent[-2]) == {"role", "content", "tool_calls"}  # OpenAI만 읽는 추론은 뺀다


def test_로컬로_넘기지_말라고_한_호출은_막힌_오류를_그대로_낸다(monkeypatch):
    # 긴 글은 로컬 서버가 앞을 알리지 않고 자른다
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "FALLBACK_PROVIDER", "local")
    monkeypatch.setattr(llm, "_claude_ask", blocked)
    local = Local(monkeypatch, completion("로컬 답"))
    with pytest.raises(llm.RateLimitError):
        llm.ask("긴 글", local_fallback=False)
    assert local.requests == []
    assert llm.ask("짧은 글") == "로컬 답"
