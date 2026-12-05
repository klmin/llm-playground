"""Claude 호출을 한 곳에 모은 얇은 래퍼.

모델 ID, 거절(refusal) 처리, 서버 측 fallback 설정을 여기서만 다룬다.
"""

from __future__ import annotations

import json
import os
from typing import Any

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

# 안전 분류기가 요청을 거절하면 같은 요청을 다른 모델로 다시 돌려 주는 서버 측 기능.
# 지원하는 모델에서만 켠다.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}

_client: anthropic.Anthropic | None = None


class LLMError(RuntimeError):
    """모델이 쓸 수 있는 답을 주지 못했을 때."""


def client() -> anthropic.Anthropic:
    """인증은 ANTHROPIC_API_KEY 또는 `ant auth login` 프로필에서 자동으로 찾는다."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def ask(
    prompt: str,
    *,
    system: str | None = None,
    effort: str = "medium",
    max_tokens: int = 16000,
    schema: dict[str, Any] | None = None,
) -> str:
    """프롬프트 하나를 보내고 답 텍스트를 돌려준다.

    effort: low | medium | high | xhigh | max. 간단한 분류는 low, 답변은 medium.
    schema: JSON Schema를 주면 그 형식에 맞는 JSON 문자열로만 답한다.
    """
    output_config: dict[str, Any] = {"effort": effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}

    params: dict[str, Any] = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "output_config": output_config,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        params["system"] = system

    response = client().beta.messages.create(**params, **fallback_params())
    return text_of(response)


def fallback_params() -> dict[str, Any]:
    """beta 요청에 붙일 fallback 설정. 지원하지 않는 모델이면 빈 dict."""
    if MODEL not in _FALLBACK_MODELS:
        return {}
    return {"betas": [_FALLBACK_BETA], "fallbacks": "default"}


def ask_json(prompt: str, schema: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """schema 형식의 JSON으로 답을 받아 dict로 돌려준다."""
    return json.loads(ask(prompt, schema=schema, **kwargs))


def text_of(response: Any) -> str:
    """응답에서 텍스트만 꺼낸다. 읽기 전에 stop_reason부터 확인한다."""
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = details.category if details else None
        raise LLMError(f"모델이 응답을 거절했습니다 (category={category})")
    if response.stop_reason == "max_tokens":
        raise LLMError("max_tokens에 걸려 답이 잘렸습니다. max_tokens를 늘려 보세요")
    return "".join(block.text for block in response.content if block.type == "text")
