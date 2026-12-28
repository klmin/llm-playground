"""트레이싱: 꺼져 있을 때는 아무것도 안 하고, 켜면 단계·토큰 수·에러가 남는지.

spans 픽스처(conftest.py)가 메모리 exporter로 네트워크 없이 확인한다.
"""

import inspect
import json
from types import SimpleNamespace as NS

import pytest

from playground import llm, tracing
from playground.rag import eval as ev
from playground.rag.store import Hit


def obs_type(attrs: dict) -> str:
    return attrs["langfuse.observation.type"]


def test_키가_없으면_꺼진다(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(tracing, "_client", None)
    assert tracing.client() is None
    with tracing.trace("t") as t, tracing.observe("s") as o:
        t.update(output="무시")
        o.update(output="무시")
    assert tracing.current_trace_id() is None
    tracing.score("hit", 1.0, "없는-트레이스")  # 아무것도 안 한다


def test_꺼져_있어도_예외는_그대로_던진다():
    with pytest.raises(ValueError), tracing.observe("s"):
        raise ValueError("실패")


def test_트레이스_안의_단계가_이름과_유형으로_남는다(spans):
    with tracing.trace("rag-ask", input="질문", session_id="s1") as t:
        with tracing.observe("search", as_type="retriever", input="질문") as o:
            o.update(output=["발췌"])
        t.update(output="답")
    found = spans()
    assert obs_type(found["search"]) == "retriever"
    assert found["search"]["langfuse.trace.name"] == "rag-ask"
    assert found["search"]["session.id"] == "s1"
    assert found["rag-ask"]["langfuse.observation.output"] == "답"


def test_예외가_나면_ERROR로_남기고_다시_던진다(spans):
    with pytest.raises(ValueError), tracing.observe("bad"):
        raise ValueError("실패 이유")
    attrs = spans()["bad"]
    assert attrs["langfuse.observation.level"] == "ERROR"
    assert "실패 이유" in attrs["langfuse.observation.status_message"]


def claude_response(stop_reason="end_turn", text="답"):
    return NS(
        stop_reason=stop_reason,
        content=[NS(type="text", text=text)],
        stop_details=None,
        usage=NS(
            input_tokens=12,
            output_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=None,
        ),
    )


def fake_claude(monkeypatch, response):
    create = lambda **kw: response  # noqa: E731
    client = NS(beta=NS(messages=NS(create=create)))
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    monkeypatch.setattr(llm, "_claude", lambda: client)


def test_LLM_호출은_모델_프롬프트_토큰_수를_남긴다(spans, monkeypatch):
    fake_claude(monkeypatch, claude_response())
    assert llm.ask("질문", system="규칙", model="claude-test") == "답"
    attrs = spans()["llm.ask"]
    assert obs_type(attrs) == "generation"
    assert attrs["langfuse.observation.model.name"] == "claude-test"
    assert json.loads(attrs["langfuse.observation.usage_details"]) == {"input": 12, "output": 5}
    messages = json.loads(attrs["langfuse.observation.input"])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert attrs["langfuse.observation.output"] == "답"


def test_거절돼도_쓴_토큰은_남는다(spans, monkeypatch):
    fake_claude(monkeypatch, claude_response(stop_reason="refusal"))
    with pytest.raises(llm.LLMError):
        llm.ask("질문", model="claude-test")
    attrs = spans()["llm.ask"]
    assert attrs["langfuse.observation.level"] == "ERROR"
    assert json.loads(attrs["langfuse.observation.usage_details"]) == {"input": 12, "output": 5}


def test_도구를_감싸도_SDK가_읽는_이름_설명_인자는_그대로(spans):
    def search_docs(query: str, k: int = 4) -> str:
        """문서를 찾는다.

        Args:
            query: 검색어.
        """
        return f"{query}:{k}"

    wrapped = tracing.traced_tool(search_docs)
    assert wrapped.__name__ == "search_docs"
    assert wrapped.__doc__ == search_docs.__doc__
    assert inspect.signature(wrapped) == inspect.signature(search_docs)
    assert wrapped(query="연차", k=2) == "연차:2"
    attrs = spans()["search_docs"]
    assert obs_type(attrs) == "tool"
    assert json.loads(attrs["langfuse.observation.input"]) == {"query": "연차", "k": 2}


def test_claude_토큰_수에서_0과_None은_뺀다():
    assert llm.claude_usage(claude_response()) == {"input": 12, "output": 5}
    assert llm.claude_usage(NS()) == {}


def test_gemini_토큰_수는_캐시를_두_번_세지_않는다():
    usage = NS(
        prompt_token_count=100,
        cached_content_token_count=30,
        candidates_token_count=20,
        thoughts_token_count=7,
    )
    assert llm.gemini_usage(NS(usage_metadata=usage)) == {
        "input": 70,
        "input_cached": 30,
        "output": 20,
        "output_reasoning": 7,
    }
    assert llm.gemini_usage(NS(usage_metadata=None)) == {}


def test_평가는_질문마다_트레이스를_만들고_검색_점수를_단다(spans, monkeypatch):
    hit = Hit(text="연차는 15일", source="a.md", index=0, distance=0.1)
    monkeypatch.setattr(ev, "search", lambda q, k, mode, rerank=False, follow_refs=False: [hit])
    items = [
        ev.Item("q1", "single", "연차?", "15일", ["연차는 15일"]),
        ev.Item("q2", "single", "병가?", "10일", ["병가"]),
        ev.Item("q3", "unanswerable", "주차?", "없음"),
    ]
    results = ev.evaluate(items, k=1, with_judge=False, session_id="run-1")
    found = spans()
    assert found["rag-eval"]["session.id"] == "run-1"
    assert all(r.trace_id for r in results)
    assert len({r.trace_id for r in results}) == 3
    by_trace = {(s["trace_id"], s["name"]): s["value"] for s in spans.scores}
    assert by_trace[(results[0].trace_id, "hit")] == 1.0
    assert by_trace[(results[0].trace_id, "reciprocal_rank")] == 1.0
    assert by_trace[(results[1].trace_id, "hit")] == 0.0
    assert not any(t == results[2].trace_id for t, _ in by_trace)  # 근거 없는 질문은 점수 없음
