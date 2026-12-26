"""토큰 스트리밍: llm.chat(on_text=...)과 그래프·API의 token 이벤트 (가짜 응답, API 호출 없음)."""

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace as NS

import httpx
import openai
import pytest
from anthropic.types.beta import BetaMessage
from fastapi.testclient import TestClient
from google.genai import types
from openai.types.chat import ChatCompletionChunk

from openai_fakes import response, stream
from playground import llm
from playground.workflows import api, graph_agent
from playground.workflows.agent_tools import local_tool


@pytest.fixture(autouse=True)
def no_fallback(monkeypatch):
    monkeypatch.setattr(llm, "MODEL", "main")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", [])
    monkeypatch.setattr(llm, "_cooling", {})


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


TOOLS = [llm.Tool.from_function(find)]


def stream_chat(messages=None):
    pieces: list[str] = []
    turn = llm.chat(
        messages or [llm.user_message("?")], system="", tools=TOOLS, on_text=pieces.append
    )
    return turn, pieces


# ---------------------------------------------------------------- Gemini


def gemini_chunk(*parts, finish=None, usage=None, block=None):
    candidates = (
        []
        if block
        else [
            types.Candidate(
                content=types.Content(role="model", parts=list(parts)), finish_reason=finish
            )
        ]
    )
    return types.GenerateContentResponse(
        candidates=candidates,
        usage_metadata=types.GenerateContentResponseUsageMetadata(**usage) if usage else None,
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block)
        if block
        else None,
    )


def use_gemini(monkeypatch, chunks):
    monkeypatch.setattr(llm, "PROVIDER", "gemini")
    sent = {}

    def generate_content_stream(**kwargs):
        sent.update(kwargs)
        return iter(chunks)

    monkeypatch.setattr(
        llm, "_gemini", lambda: NS(models=NS(generate_content_stream=generate_content_stream))
    )
    return sent


def test_gemini_스트리밍은_조각을_내보내고_한_턴으로_모은다(monkeypatch):
    call = types.Part(
        function_call=types.FunctionCall(id="c1", name="find", args={"query": "연차"}),
        thought_signature=b"sig",
    )
    use_gemini(
        monkeypatch,
        [
            gemini_chunk(types.Part(text="생각 중", thought=True)),
            gemini_chunk(types.Part(text="찾아")),
            gemini_chunk(types.Part(text="볼게요")),
            gemini_chunk(call, finish="STOP", usage={"prompt_token_count": 7}),
        ],
    )
    turn, pieces = stream_chat()
    assert pieces == ["찾아", "볼게요"]  # 생각 내용은 내보내지 않는다
    assert turn.text == "찾아볼게요"
    assert turn.tool_calls == [llm.ToolCall("c1", "find", {"query": "연차"})]
    parts = turn.message["parts"]
    assert parts[1] == {"text": "찾아볼게요"}  # 텍스트 조각은 합치고
    assert parts[2]["thought_signature"]  # 서명이 붙은 조각은 그대로 둔다
    types.Content.model_validate(turn.message)  # 다음 요청에 그대로 보낼 수 있는 형식


@pytest.mark.parametrize(
    ("chunks", "match"),
    [
        ([gemini_chunk(block="SAFETY")], "차단"),
        ([gemini_chunk(types.Part(text="잘"), finish="MAX_TOKENS")], "잘렸"),
        ([], "끊겼"),
        (
            [gemini_chunk(types.Part(text="중간까지"))],
            "끊겼",
        ),  # 종료 사유가 담긴 마지막 조각이 없음
    ],
)
def test_gemini_스트리밍도_차단과_잘림을_확인한다(monkeypatch, chunks, match):
    use_gemini(monkeypatch, chunks)
    with pytest.raises(llm.LLMError, match=match):
        stream_chat()


# ---------------------------------------------------------------- 로컬 (Chat Completions)


def openai_chunk(content=None, *, tool=None, finish=None, refusal=None, usage=None):
    delta = {"role": "assistant", "content": content, "refusal": refusal}
    if tool:
        index, id_, name, args = tool
        function = {"name": name, "arguments": args}
        delta["tool_calls"] = [
            {"index": index, "id": id_, "type": "function", "function": function}
        ]
    choices = [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "main",
            "choices": choices,
            "usage": usage,
        }
    )


def use_local(monkeypatch, chunks):
    monkeypatch.setattr(llm, "PROVIDER", "local")
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return iter(chunks)

    monkeypatch.setattr(llm, "_openai", lambda: NS(chat=NS(completions=NS(create=create))))
    return sent


def test_로컬_스트리밍은_나눠_온_도구_인자를_이어_붙인다(monkeypatch):
    sent = use_local(
        monkeypatch,
        [
            openai_chunk("찾아"),
            openai_chunk("볼게요"),
            openai_chunk(tool=(0, "call_1", "find", '{"que')),
            openai_chunk(tool=(0, None, None, 'ry": "연차"}')),
            openai_chunk(finish="tool_calls"),
            openai_chunk(usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}),
        ],
    )
    turn, pieces = stream_chat()
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert pieces == ["찾아", "볼게요"]
    assert turn.text == "찾아볼게요"
    assert turn.tool_calls == [llm.ToolCall("call_1", "find", {"query": "연차"})]
    assert turn.message["tool_calls"][0]["function"]["arguments"] == '{"query": "연차"}'


@pytest.mark.parametrize(
    ("chunks", "error", "match"),
    [
        ([openai_chunk(refusal="안 돼요"), openai_chunk(finish="stop")], llm.LLMError, "거절"),
        ([openai_chunk("잘"), openai_chunk(finish="length")], llm.LLMError, "잘렸"),
        ([openai_chunk("끊")], llm.ModelUnavailableError, "끊겼"),  # 종료 사유 없이 끝남
    ],
)
def test_로컬_스트리밍도_종료_사유를_확인한다(monkeypatch, chunks, error, match):
    use_local(monkeypatch, chunks)
    with pytest.raises(error, match=match):
        stream_chat()


# ---------------------------------------------------------------- OpenAI (Responses)


def use_openai(monkeypatch, events):
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return events

    monkeypatch.setattr(llm, "_openai", lambda: NS(responses=NS(create=create)))
    return sent


def test_openai_스트리밍은_조각을_넘기고_끝에_온_응답을_쓴다(monkeypatch):
    end = response("찾아볼게요", [("call_1", "find", '{"query": "연차"}')])
    sent = use_openai(monkeypatch, stream("찾아", "볼게요", end=end))
    turn, pieces = stream_chat()
    assert sent["stream"] is True
    assert (pieces, turn.text) == (["찾아", "볼게요"], "찾아볼게요")
    assert turn.tool_calls == [llm.ToolCall("call_1", "find", {"query": "연차"})]


@pytest.mark.parametrize(
    ("events", "error", "match"),
    [
        (stream(end=response(refusal="안 돼요")), llm.LLMError, "거절"),
        (stream("잘", end=response("잘", stopped="max_output_tokens")), llm.LLMError, "잘렸"),
        (stream("끊"), llm.ModelUnavailableError, "끊겼"),  # 끝을 알리는 이벤트 없이 끝남
        (stream("끊", error="과부하"), llm.ModelUnavailableError, "과부하"),
        (
            stream(end=response(error=("server_error", "고장"))),
            llm.ModelUnavailableError,
            "고장",
        ),
    ],
)
def test_openai_스트리밍도_끝난_사유를_확인한다(monkeypatch, events, error, match):
    use_openai(monkeypatch, events)
    with pytest.raises(error, match=match):
        stream_chat()


# ---------------------------------------------------------------- Claude


def test_claude_스트리밍은_SDK가_모은_메시지를_쓴다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    final = BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "main",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "content": [
                {"type": "thinking", "thinking": "음", "signature": "sig"},
                {"type": "text", "text": "15일입니다"},
            ],
        }
    )

    @contextmanager
    def stream(**kwargs):
        yield NS(text_stream=iter(["15일", "입니다"]), get_final_message=lambda: final)

    monkeypatch.setattr(llm, "_claude", lambda: NS(beta=NS(messages=NS(stream=stream))))
    turn, pieces = stream_chat()
    assert pieces == ["15일", "입니다"]
    assert turn.text == "15일입니다"
    assert turn.message["content"][0]["signature"] == "sig"


# ---------------------------------------------------------------- 폴백


def test_글을_내보내기_전에_막혔을_때만_다른_모델로_넘긴다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", ["backup"])
    request = httpx.Request("POST", "https://api.openai.com")

    def broken_after(n):
        def chunks():
            yield from stream(*["앞부분"][:n])
            raise openai.APIConnectionError(request=request)

        return chunks()

    tried = []

    def create(**kwargs):
        tried.append(kwargs["model"])
        if kwargs["model"] == "main":
            return broken_after(attempt["sent_before_error"])
        return stream("다른 모델", end=response("다른 모델"))

    monkeypatch.setattr(llm, "_openai", lambda: NS(responses=NS(create=create)))

    attempt = {"sent_before_error": 0}
    turn, pieces = stream_chat()
    assert (tried, pieces, turn.model) == (["main", "backup"], ["다른 모델"], "backup")

    # 이미 내보낸 글이 있으면 넘기지 않는다 (받는 쪽에 같은 내용이 두 번 가지 않게)
    tried.clear()
    monkeypatch.setattr(llm, "_cooling", {})
    attempt["sent_before_error"] = 1
    with pytest.raises(llm.ModelUnavailableError):
        stream_chat()
    assert tried == ["main"]


# ---------------------------------------------------------------- 그래프·API


class StreamingModel:
    """on_text로 조각을 흘린 뒤 턴을 돌려준다. 받은 on_text 유무를 남긴다."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.streamed: list[bool] = []

    def __call__(self, messages, *, system, tools, on_text=None):
        self.streamed.append(on_text is not None)
        pieces, turn = self.turns.pop(0)
        for piece in pieces:
            if on_text:
                on_text(piece)
        return turn


def turns():
    call = llm.Turn(
        "찾아볼게요",
        [llm.ToolCall("id-0", "find", {"query": "연차"})],
        {"role": "assistant", "content": "(도구 호출)"},
    )
    answer = llm.Turn("15일입니다", [], {"role": "assistant", "content": "15일입니다"})
    return (["찾아", "볼게요"], call), (["15일", "입니다"], answer)


def collect(graph):
    async def go():
        config = {"configurable": {"thread_id": "t"}}
        inputs = graph_agent.initial_state("연차?")
        return [e async for e in graph_agent.events(graph, inputs, config)]

    return asyncio.run(go())


def test_그래프는_조각을_도구_호출과_답보다_먼저_순서대로_낸다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    model = StreamingModel(*turns())
    graph = graph_agent.build([local_tool(find)], chat=model, stream_tokens=True)
    got = [(e["type"], e.get("text") or e.get("name")) for e in collect(graph)]
    assert got == [
        ("token", "찾아"),
        ("token", "볼게요"),
        ("tool_call", "find"),
        ("token", "15일"),
        ("token", "입니다"),
        ("answer", "15일입니다"),
    ]
    assert model.streamed == [True, True]


def test_stream_tokens가_꺼져_있으면_스트리밍하지_않는다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    model = StreamingModel(*turns())
    graph = graph_agent.build([local_tool(find)], chat=model)  # 작업자처럼
    types_ = [e["type"] for e in collect(graph)]
    assert "token" not in types_
    assert model.streamed == [False, False]


def test_API는_조각을_token_이벤트로_흘려보낸다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")

    async def make_graph(stack):
        return graph_agent.build(
            [local_tool(find)], chat=StreamingModel(*turns()), stream_tokens=True
        )

    with TestClient(api.create_app(make_graph)) as client:
        response = client.post("/runs", json={"question": "연차?"})
    got = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        got.append((lines["event"], json.loads(lines["data"])))
    tokens = "".join(data["text"] for kind, data in got if kind == "token")
    assert tokens == "찾아볼게요15일입니다"
    assert got[-1] == ("answer", {"text": "15일입니다"})


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("closed")])
def test_스트림을_읽다_끊긴_전송_오류도_다른_모델로_넘긴다(monkeypatch, error):
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", ["backup"])

    def cut():
        raise error
        yield  # 제너레이터로 만들어 읽을 때 오류가 나게

    def create(**kwargs):
        if kwargs["model"] == "main":
            return cut()
        return stream("다른 모델", end=response("다른 모델"))

    monkeypatch.setattr(llm, "_openai", lambda: NS(responses=NS(create=create)))
    turn, pieces = stream_chat()
    assert (pieces, turn.model) == (["다른 모델"], "backup")


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("closed")])
def test_claude_스트림을_읽다_끊겨도_넘길_수_있는_오류다(error):
    with pytest.raises(llm.ModelUnavailableError):
        with llm._claude_errors("m"):
            raise error


def test_claude_스트림이_종료_사유_없이_끝나면_끊긴_응답이다(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    cut = BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "main",
            "stop_reason": None,  # message_delta 없이 끝남
            "usage": {"input_tokens": 3, "output_tokens": 1},
            "content": [{"type": "text", "text": "중간까"}],
        }
    )

    @contextmanager
    def stream(**kwargs):
        yield NS(text_stream=iter(["중간까"]), get_final_message=lambda: cut)

    monkeypatch.setattr(llm, "_claude", lambda: NS(beta=NS(messages=NS(stream=stream))))
    with pytest.raises(llm.ModelUnavailableError, match="끊겼"):
        stream_chat()
