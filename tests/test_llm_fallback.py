"""모델 폴백: 한도·서버 오류면 FALLBACK_MODELS로 넘기고, 그 밖의 실패는 그대로 낸다."""

import json
from types import SimpleNamespace as NS

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

from openai_fakes import response
from playground import llm


@pytest.fixture(autouse=True)
def provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    monkeypatch.setattr(llm, "MODEL", "main")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", ["backup"])
    monkeypatch.setattr(llm, "_cooling", {})


def completion(content=None, tool_calls=None, finish_reason="stop", refusal=None):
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
            "model": "x",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        }
    )


def status_error(cls, status, code=None):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com"))
    return cls(str(status), response=response, body={"code": code} if code else None)


class Models:
    """모델별로 응답(또는 예외)을 차례로 준다. 어떤 모델을 불렀는지 남긴다."""

    def __init__(self, monkeypatch, **by_model):
        self.by_model = {m: list(r) for m, r in by_model.items()}
        self.called: list[str] = []
        monkeypatch.setattr(
            llm,
            "_openai",
            lambda: NS(
                chat=NS(completions=NS(create=self.create)), responses=NS(create=self.create)
            ),
        )

    def create(self, **kwargs):
        model = kwargs["model"]
        self.called.append(model)
        item = self.by_model[model].pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"{query}에 대한 발췌"


@pytest.mark.parametrize(
    "error",
    [
        status_error(openai.RateLimitError, 429),
        status_error(openai.InternalServerError, 503),
        openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com")),
    ],
)
def test_한도나_서버_오류면_다음_모델로_넘긴다(monkeypatch, error):
    models = Models(monkeypatch, main=[error], backup=[completion("답")])
    assert llm.ask("?") == "답"
    assert models.called == ["main", "backup"]


@pytest.mark.parametrize(
    "error",
    [
        completion(refusal="안 돼요"),  # 거절은 다른 모델로 바꿔도 같다
        completion("잘림", finish_reason="length"),
        status_error(openai.BadRequestError, 400),
        status_error(openai.RateLimitError, 429, code="insufficient_quota"),  # 결제 문제
    ],
)
def test_요청이나_계정_문제는_넘기지_않는다(monkeypatch, error):
    models = Models(monkeypatch, main=[error], backup=[completion("답")])
    with pytest.raises((llm.LLMError, openai.BadRequestError)) as info:
        llm.ask("?")
    assert not isinstance(info.value, llm.ModelUnavailableError)
    assert models.called == ["main"]


def test_모두_막히면_마지막_오류를_낸다(monkeypatch):
    Models(
        monkeypatch,
        main=[status_error(openai.RateLimitError, 429)],
        backup=[status_error(openai.InternalServerError, 500)],
    )
    with pytest.raises(llm.ModelUnavailableError, match="backup"):
        llm.ask("?")


def test_폴백이_없으면_그대로_낸다(monkeypatch):
    monkeypatch.setattr(llm, "FALLBACK_MODELS", [])
    Models(monkeypatch, main=[status_error(openai.RateLimitError, 429)])
    with pytest.raises(llm.RateLimitError):
        llm.ask("?")


def test_한도에_막힌_모델은_잠시_건너뛴다(monkeypatch):
    models = Models(
        monkeypatch,
        main=[status_error(openai.RateLimitError, 429)],
        backup=[completion("1"), completion("2")],
    )
    assert llm.ask("?") == "1"
    assert llm.ask("?") == "2"  # main은 쉬는 중이라 backup부터
    assert models.called == ["main", "backup", "backup"]

    monkeypatch.setattr(llm, "_cooling", {})  # 쉬는 시간이 지나면 다시 main부터
    models.by_model["main"].append(completion("3"))
    assert llm.ask("?") == "3"


def test_chat은_실제로_답한_모델을_알려준다(monkeypatch):
    Models(monkeypatch, main=[status_error(openai.RateLimitError, 429)], backup=[response("답")])
    turn = llm.chat([llm.user_message("?")], system="", tools=[])
    assert (turn.text, turn.model) == ("답", "backup")


def test_직접_도는_에이전트는_넘긴_모델로_이어_간다(monkeypatch):
    call = response(tool_calls=[("c1", "find", json.dumps({"query": "연차"}))])
    models = Models(
        monkeypatch,
        main=[call, status_error(openai.RateLimitError, 429)],
        backup=[response("15일")],
    )
    seen = []
    answer = llm.run_agent(
        "연차?", system="", tools=[find], on_tool_call=lambda n, a: seen.append(n)
    )
    assert answer == "15일"
    assert seen == ["find"]  # 도구는 한 번만 (처음부터 다시 돌지 않는다)
    assert models.called == ["main", "main", "backup"]


@pytest.mark.parametrize("provider_name", ["gemini", "claude"])
def test_SDK가_도는_에이전트는_도구가_돌기_전에만_다시_돈다(monkeypatch, provider_name):
    monkeypatch.setattr(llm, "PROVIDER", provider_name)
    tried = []

    def fake_agent(*args):
        tools, model = args[2], args[-1]
        tried.append(model)
        if model == "main":
            raise llm.RateLimitError("한도")
        return tools[0]("연차")

    monkeypatch.setattr(llm, f"_{provider_name}_agent", fake_agent)
    assert llm.run_agent("?", system="", tools=[find]) == "연차에 대한 발췌"
    assert tried == ["main", "backup"]

    # 도구가 이미 실행된 뒤 막히면 처음부터 다시 돌지 않는다 (도구가 두 번 실행되므로)
    tried.clear()
    monkeypatch.setattr(llm, "_cooling", {})

    def fails_after_tool(*args):
        tools, model = args[2], args[-1]
        tried.append(model)
        tools[0]("연차")
        raise llm.RateLimitError("한도")

    monkeypatch.setattr(llm, f"_{provider_name}_agent", fails_after_tool)
    with pytest.raises(llm.RateLimitError):
        llm.run_agent("?", system="", tools=[find])
    assert tried == ["main"]


def test_Gemini_서버_오류는_넘길_수_있는_오류다():
    from google.genai import errors

    with pytest.raises(llm.ModelUnavailableError):
        with llm._gemini_errors("m"):
            raise errors.ServerError(503, {"error": {"message": "overloaded"}})
    with pytest.raises(llm.RateLimitError):
        with llm._gemini_errors("m"):
            raise errors.ClientError(429, {"error": {"message": "quota"}})
    with pytest.raises(errors.ClientError):  # 잘못된 요청은 그대로
        with llm._gemini_errors("m"):
            raise errors.ClientError(400, {"error": {"message": "bad"}})


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
    ],
)
def test_Gemini_연결_실패도_넘길_수_있는_오류다(error):
    with pytest.raises(llm.ModelUnavailableError):
        with llm._gemini_errors("m"):
            raise error


def test_넘긴_모델이_막히면_원래_모델로_돌아간다(monkeypatch):
    call = response(tool_calls=[("c1", "find", json.dumps({"query": "연차"}))])
    models = Models(
        monkeypatch,
        main=[status_error(openai.InternalServerError, 503), response("15일")],
        backup=[call, status_error(openai.RateLimitError, 429)],
    )
    assert llm.run_agent("연차?", system="", tools=[find]) == "15일"
    assert models.called == ["main", "backup", "backup", "main"]


def test_평가는_폴백을_끈다(monkeypatch):
    from playground.rag import eval as rag_eval

    seen = []

    def stop(*args, **kwargs):
        seen.append(list(llm.FALLBACK_MODELS))
        raise SystemExit

    monkeypatch.setattr(rag_eval, "evaluate", stop)
    monkeypatch.setattr("sys.argv", ["rag-eval", "--limit", "1"])
    with pytest.raises(SystemExit):
        rag_eval.main()
    assert seen == [[]]  # 다른 모델의 답·채점이 섞이면 점수를 비교할 수 없다


def test_disable_fallbacks는_모든_폴백_경로를_끈다(monkeypatch):
    monkeypatch.setattr(llm, "FALLBACK_PROVIDER", "local")
    monkeypatch.setattr(llm, "SERVER_FALLBACK", True)
    assert llm._fallback_params("claude-opus-5-5")  # 켜져 있으면 서버 측 폴백을 보낸다

    llm.disable_fallbacks()
    assert llm.FALLBACK_MODELS == [] and llm.FALLBACK_PROVIDER == ""
    assert llm._fallback_params("claude-opus-5-5") == {}
