"""토큰·비용 집계: 항목 맞추기, 비용 계산, 겹친 meter, 스레드, llm 연결 (API 호출 없음)."""

import asyncio
from types import SimpleNamespace

import pytest

from playground import llm, usage

OPUS = usage.PRICES["claude-opus-5-5"]


def test_Claude_기본_모델의_단가를_안다():
    assert llm._DEFAULT_MODELS["claude"] in usage.PRICES


def test_회사마다_다른_항목을_같은_이름으로_모아_비용을_매긴다():
    with usage.meter() as m:
        # Claude: 캐시 읽기·쓰기 항목 이름이 다르다
        usage.record(
            "claude",
            "claude-opus-5-5",
            {
                "input": 1_000,
                "cache_read_input_tokens": 10_000,
                "cache_creation_input_tokens": 2_000,
                "output": 500,
            },
        )
        usage.record("claude", "claude-opus-5-5", {"input": 1_000, "output": 500})
    s = m.summary()
    assert (s["calls"], s["input"], s["input_cached"], s["input_cache_write"], s["output"]) == (
        2,
        2_000,
        10_000,
        2_000,
        1_000,
    )
    expected = (2_000 * 4.0 + 10_000 * 0.20 + 2_000 * 5.0 + 1_000 * 20.0) / 1_000_000
    assert s["cost_usd"] == pytest.approx(expected)
    assert usage.tokens(s) == 15_000


def test_생각_토큰은_출력_단가로_센다():
    counts = usage.Counts()
    counts.add({"output": 100, "output_reasoning": 900})
    assert counts.cost(OPUS) == pytest.approx(1_000 * 20.0 / 1_000_000)


def test_로컬은_0원이고_단가를_모르는_모델이_섞이면_비용을_모른다(monkeypatch):
    monkeypatch.delenv("LLM_PRICES", raising=False)
    with usage.meter() as m:
        usage.record("local", "qwen3.5:4b", {"input": 5_000, "output": 300})
    assert m.summary()["cost_usd"] == 0.0

    with usage.meter() as m:
        usage.record("local", "qwen3.5:4b", {"input": 5_000})
        usage.record("gemini", "gemini-3.6-flash", {"input": 5_000})
    s = m.summary(by_model=True)
    assert (s["cost_usd"], s["unpriced"]) == (None, ["gemini-3.6-flash"])
    assert s["by_model"]["qwen3.5:4b"]["cost_usd"] == 0.0
    assert s["by_model"]["gemini-3.6-flash"]["cost_usd"] is None
    assert "단가 없음: gemini-3.6-flash" in usage.describe(s)


def test_LLM_PRICES로_단가를_더하거나_바꾼다(monkeypatch):
    monkeypatch.setenv(
        "LLM_PRICES", '{"gemini-3.6-flash": {"input": 1.0, "output": 2.0, "cached": 0.1}}'
    )
    with usage.meter() as m:
        usage.record("gemini", "gemini-3.6-flash", {"input": 1_000_000, "input_cached": 1_000_000})
    assert m.summary()["cost_usd"] == pytest.approx(1.1)

    monkeypatch.setenv("LLM_PRICES", '{"x": {"input": 1}}')  # output이 없다
    with pytest.raises(ValueError, match="LLM_PRICES"):
        m.summary()


def test_겹친_meter는_모두_세고_밖에서_한_호출은_세지_않는다():
    usage.record("claude", "claude-opus-5-5", {"input": 1})  # 열린 meter 없음: 무시
    with usage.meter() as total:
        for _ in range(2):
            with usage.meter() as one:
                usage.record("claude", "claude-opus-5-5", {"input": 10})
            assert one.summary()["input"] == 10
    assert total.summary()["input"] == 20


def test_asyncio_to_thread에서_부른_호출도_센다():
    async def go():
        await asyncio.gather(
            *(
                asyncio.to_thread(usage.record, "claude", "claude-opus-5-5", {"output": 1})
                for _ in range(50)
            )
        )

    with usage.meter() as m:
        asyncio.run(go())
    assert m.summary()["output"] == 50


def test_평균은_문항당_토큰과_비용이고_비용을_모르는_문항이_있으면_None():
    a = {**usage.Counts(calls=1, input=100).as_dict(), "cost_usd": 0.1}
    b = {**usage.Counts(calls=1, input=300).as_dict(), "cost_usd": 0.3}
    assert usage.average([a, b]) == {"tokens": 200.0, "cost_usd": pytest.approx(0.2)}
    assert usage.average([a, {**b, "cost_usd": None}])["cost_usd"] is None
    assert usage.average([]) == {"tokens": 0.0, "cost_usd": None}


# ---------------------------------------------------------------- llm 연결


class FakeBlock:
    type = "text"
    text = "안녕하세요"

    def model_dump(self, **_):
        return {"type": "text", "text": self.text}


def test_Claude_chat은_캐시를_켜고_토큰을_집계에_남긴다(monkeypatch):
    sent = {}

    def create(**params):
        sent.update(params)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[FakeBlock()],
            usage=SimpleNamespace(
                input_tokens=50,
                output_tokens=20,
                cache_read_input_tokens=3_000,
                cache_creation_input_tokens=0,
            ),
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "MODEL", "claude-opus-5-5")
    monkeypatch.setattr(llm, "_claude", lambda: client)
    with usage.meter() as m:
        turn = llm.chat([llm.user_message("안녕")], system="너는 도우미다", tools=[])
    assert turn.text == "안녕하세요"
    assert sent["cache_control"] == {"type": "ephemeral"}
    s = m.summary(by_model=True)
    assert (s["calls"], s["input"], s["input_cached"], s["output"]) == (1, 50, 3_000, 20)
    assert list(s["by_model"]) == ["claude-opus-5-5"]


def test_OpenAI_호환_호출은_실제_회사로_센다(monkeypatch):
    usage_ = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=30,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    message = SimpleNamespace(content="답", refusal=None, tool_calls=None)
    response = SimpleNamespace(
        usage=usage_, choices=[SimpleNamespace(finish_reason="stop", message=message)]
    )
    completions = SimpleNamespace(create=lambda **_: response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(llm, "PROVIDER", "local")
    monkeypatch.setattr(llm, "MODEL", "qwen3.5:4b")
    monkeypatch.setattr(llm, "_client", lambda provider: client)
    with usage.meter() as m:
        assert llm.ask("?") == "답"
    s = m.summary(by_model=True)
    assert (s["input"], s["output"], s["cost_usd"]) == (120, 30, 0.0)  # 로컬은 0원


def test_비용_표시():
    assert usage.format_cost(0.12345) == "$0.1235"
    assert usage.format_cost(None) == "-"


def test_한_줄_요약의_입력에는_캐시_읽기와_쓰기가_모두_들어간다():
    with usage.meter() as m:
        usage.record(
            "claude",
            "claude-opus-5-5",
            {"input": 50, "cache_read_input_tokens": 300, "cache_creation_input_tokens": 10_000},
        )
    assert "입력 10,350토큰(캐시 읽기 300, 쓰기 10,000)" in usage.describe(m.summary())
