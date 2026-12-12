"""호출 하나만 다른 회사로 보내기 (llm.ask의 provider): 답은 로컬, 채점은 Gemini처럼."""

import pytest

from playground import llm


@pytest.fixture(autouse=True)
def local_default(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "local")
    monkeypatch.setattr(llm, "MODEL", "qwen-test")
    monkeypatch.setattr(llm, "FALLBACK_MODELS", ["backup"])
    monkeypatch.setattr(llm, "FALLBACK_PROVIDER", "")
    monkeypatch.setattr(llm, "_cooling", {})
    monkeypatch.delenv("GEMINI_MODEL", raising=False)


def test_provider를_주면_그_회사의_기본_모델로_보낸다(monkeypatch):
    sent = []

    def fake_gemini(prompt, system, effort, max_tokens, schema, model, gen):
        sent.append(model)
        return "제미나이 답"

    monkeypatch.setattr(llm, "_gemini_ask", fake_gemini)
    monkeypatch.setattr(llm, "_openai_ask", lambda *a, **kw: pytest.fail("로컬로 가면 안 됨"))

    assert llm.ask("질문", provider="gemini") == "제미나이 답"
    assert sent == ["gemini-3.6-flash"]


def test_다른_회사로_보낸_호출은_PROVIDER의_폴백_모델로_넘기지_않는다(monkeypatch):
    sent = []

    def blocked(prompt, system, effort, max_tokens, schema, model, gen):
        sent.append(model)
        raise llm.RateLimitError("하루 한도")

    monkeypatch.setattr(llm, "_gemini_ask", blocked)
    with pytest.raises(llm.RateLimitError):
        llm.ask("질문", provider="gemini", model="gemini-3.8-flash")
    assert sent == ["gemini-3.8-flash"]


def test_provider가_없으면_지금처럼_PROVIDER로_보낸다(monkeypatch):
    sent = []

    def fake_openai(messages, effort, max_tokens, schema, model, gen, provider=None):
        sent.append((model, provider))
        return "로컬 답"

    monkeypatch.setattr(llm, "_openai_ask", fake_openai)
    assert llm.ask("질문") == "로컬 답"
    assert sent == [("qwen-test", None)]


def test_모르는_provider는_거부한다():
    with pytest.raises(ValueError):
        llm.ask("질문", provider="gpt")


def test_local이_기본이어도_OpenAI로_보내는_호출은_로컬_클라이언트를_쓰지_않는다(monkeypatch):
    monkeypatch.setattr(llm, "_local_client", "local-client")
    monkeypatch.setattr(llm, "_cloud_openai_client", "cloud-client")
    monkeypatch.setattr(llm, "_openai_client", "default-client")
    assert llm._client(None) == "default-client"
    assert llm._client("local") == "default-client"  # PROVIDER가 local
    assert llm._client("openai") == "cloud-client"
