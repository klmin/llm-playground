"""로컬 모델(OpenAI 호환 서버) provider. 가짜 클라이언트로 보낸 요청만 본다 (서버 호출 없음)."""

import pytest

from playground import llm
from test_llm_openai import FakeClient, completion


@pytest.fixture(autouse=True)
def local_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "local")
    monkeypatch.setattr(llm, "MODEL", "qwen-test")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", [])


def find(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return query


def test_로컬은_OpenAI_형식으로_보내되_생각은_끈다(monkeypatch):
    monkeypatch.setattr(llm, "LOCAL_THINKING", False)
    fake = FakeClient(
        completion(content='{"city": "서울"}'),
        completion(tool_calls=[("c1", "find", '{"query": "연차"}')], finish_reason="tool_calls"),
    )
    monkeypatch.setattr(llm, "_openai", lambda: fake)
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}

    assert llm.ask_json("수도", schema, effort="low") == {"city": "서울"}
    tools = [llm.Tool.from_function(find)]
    turn = llm.chat([llm.user_message("연차?")], system="규칙", tools=tools)

    assert turn.tool_calls == [llm.ToolCall("c1", "find", {"query": "연차"})]
    for sent in fake.sent:
        assert sent["model"] == "qwen-test"
        # thinking 모델은 값을 빼면 생각부터 해 CPU에서 몇 배 느리다. effort와 상관없이 끈다
        assert sent["reasoning_effort"] == "none"
        # Ollama는 max_completion_tokens를 무시해 상한 없이 생성한다. max_tokens만 읽는다
        assert "max_tokens" in sent and "max_completion_tokens" not in sent
    assert fake.sent[0]["response_format"]["json_schema"]["schema"] == schema
    assert fake.sent[1]["tools"][0]["function"]["name"] == "find"


@pytest.mark.parametrize(("provider", "thinking"), [("local", True), ("openai", False)])
def test_LOCAL_THINKING이나_OpenAI는_effort를_그대로_보낸다(monkeypatch, provider, thinking):
    monkeypatch.setattr(llm, "PROVIDER", provider)
    monkeypatch.setattr(llm, "LOCAL_THINKING", thinking)
    fake = FakeClient(completion(content="서울"))
    monkeypatch.setattr(llm, "_openai", lambda: fake)

    llm.ask("수도", effort="low")
    assert fake.sent[0]["reasoning_effort"] == "low"


def test_로컬_클라이언트는_로컬_주소로_가고_OpenAI_키를_보내지_않는다(monkeypatch):
    monkeypatch.setattr(llm, "_openai_client", None)  # 끝나면 원래 값으로 돌아간다
    monkeypatch.setattr(llm, "LOCAL_BASE_URL", "http://localhost:9999/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-not-for-local")
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)

    client = llm._openai()

    assert str(client.base_url).startswith("http://localhost:9999/v1")
    assert client.api_key == "local"


def test_로컬_서버가_꺼져_있으면_주소를_알려준다(monkeypatch):
    import httpx
    import openai

    def create(**kwargs):
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://localhost"))

    fake = FakeClient()
    fake.chat.completions.create = create
    monkeypatch.setattr(llm, "_openai", lambda: fake)

    with pytest.raises(llm.ModelUnavailableError, match="로컬 서버"):
        llm.ask("?")
