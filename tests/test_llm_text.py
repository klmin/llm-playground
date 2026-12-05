"""응답에서 텍스트를 꺼내기 전에 거절·잘림을 걸러내는지 (가짜 응답 객체로, API 호출 없음)."""

from types import SimpleNamespace as NS

import pytest

from playground.llm import LLMError, _claude_text, _gemini_text


def claude(stop_reason, texts=(), category=None):
    content = [NS(type="text", text=t) for t in texts]
    details = NS(category=category) if category else None
    return NS(stop_reason=stop_reason, content=content, stop_details=details)


def gemini(finish_reason="STOP", text="답", block_reason=None, candidates=True):
    return NS(
        prompt_feedback=NS(block_reason=block_reason) if block_reason else None,
        candidates=[NS(finish_reason=NS(name=finish_reason))] if candidates else [],
        text=text,
    )


def test_claude_정상_응답은_텍스트를_합친다():
    assert _claude_text(claude("end_turn", ["가", "나"])) == "가나"


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_claude_거절과_잘림은_에러(reason):
    with pytest.raises(LLMError):
        _claude_text(claude(reason, ["일부"], category="cyber"))


def test_gemini_정상_응답():
    assert _gemini_text(gemini()) == "답"


def test_gemini_text가_None이면_빈_문자열():
    assert _gemini_text(gemini(text=None)) == ""


@pytest.mark.parametrize(
    "response",
    [
        gemini(finish_reason="MAX_TOKENS"),
        gemini(finish_reason="SAFETY"),
        gemini(block_reason="SAFETY"),
        gemini(candidates=False),
    ],
    ids=["잘림", "안전_중단", "요청_차단", "후보_없음"],
)
def test_gemini_쓸_수_없는_응답은_에러(response):
    with pytest.raises(LLMError):
        _gemini_text(response)
