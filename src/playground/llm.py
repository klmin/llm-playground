"""LLM 호출을 한 곳에 모은 얇은 래퍼. Claude와 Gemini를 `.env`의 LLM_PROVIDER로 고른다.

모델 ID, 거절·잘림 처리, 도구 호출 루프를 여기서만 다룬다. 나머지 코드는
`ask`, `ask_json`, `run_agent`만 부르고 어떤 회사 모델인지 몰라도 된다.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "claude").strip().lower()
_DEFAULT_MODELS = {"claude": "claude-opus-5-5", "gemini": "gemini-3.6-flash"}
if PROVIDER not in _DEFAULT_MODELS:
    raise ValueError(f"LLM_PROVIDER는 claude 또는 gemini여야 합니다 (지금: {PROVIDER!r})")

# CLAUDE_MODEL / GEMINI_MODEL 로 바꿀 수 있다
MODEL = os.getenv(f"{PROVIDER.upper()}_MODEL") or _DEFAULT_MODELS[PROVIDER]

ToolCallback = Callable[[str, dict[str, Any]], None]


class LLMError(RuntimeError):
    """모델이 쓸 수 있는 답을 주지 못했을 때."""


class RateLimitError(LLMError):
    """다시 시도해도 호출 한도(429)에 막혔을 때. 무료 등급의 하루 한도가 대표적이다."""


def ask(
    prompt: str,
    *,
    system: str | None = None,
    effort: str = "medium",
    max_tokens: int = 16000,
    schema: dict[str, Any] | None = None,
    model: str | None = None,
) -> str:
    """프롬프트 하나를 보내고 답 텍스트를 돌려준다.

    effort: low | medium | high | xhigh | max. 간단한 분류는 low, 답변은 medium.
    schema: JSON Schema를 주면 그 형식에 맞는 JSON 문자열로만 답한다.
    model: 이 호출만 다른 모델로 (예: 채점용). 없으면 MODEL. 같은 회사 모델이어야 한다.
    """
    model = model or MODEL
    if PROVIDER == "gemini":
        return _gemini_ask(prompt, system, effort, max_tokens, schema, model)
    return _claude_ask(prompt, system, effort, max_tokens, schema, model)


def ask_json(prompt: str, schema: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """schema 형식의 JSON으로 답을 받아 dict로 돌려준다."""
    return json.loads(ask(prompt, schema=schema, **kwargs))


def run_agent(
    question: str,
    *,
    system: str,
    tools: list[Callable[..., str]],
    max_iterations: int = 6,
    on_tool_call: ToolCallback | None = None,
) -> str:
    """모델이 tools를 필요한 만큼 부르게 두고 최종 답을 돌려준다.

    tools는 타입 힌트와 docstring(Args:)이 있는 평범한 함수. 설명과 인자 형식은 거기서 만든다.
    max_iterations: 도구 호출 반복 상한. 없으면 모델이 도구를 계속 부를 때 비용이 끝없이 는다.
    """
    if PROVIDER == "gemini":
        return _gemini_agent(question, system, tools, max_iterations, on_tool_call)
    return _claude_agent(question, system, tools, max_iterations, on_tool_call)


# ---------------------------------------------------------------- Claude

# 안전 분류기가 요청을 거절하면 같은 요청을 다른 모델로 다시 돌려 주는 서버 측 기능.
# 지원하는 모델에서만 켠다.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}

_claude_client: Any = None


def _claude() -> Any:
    """인증은 ANTHROPIC_API_KEY 또는 `ant auth login` 프로필에서 자동으로 찾는다."""
    global _claude_client
    if _claude_client is None:
        import anthropic

        _claude_client = anthropic.Anthropic()
    return _claude_client


def _fallback_params(model: str = MODEL) -> dict[str, Any]:
    if model not in _FALLBACK_MODELS:
        return {}
    return {"betas": [_FALLBACK_BETA], "fallbacks": "default"}


def _claude_ask(prompt, system, effort, max_tokens, schema, model) -> str:
    import anthropic

    output_config: dict[str, Any] = {"effort": effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": output_config,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        params["system"] = system
    try:
        response = _claude().beta.messages.create(**params, **_fallback_params(model))
    except anthropic.RateLimitError as e:
        raise RateLimitError(f"호출 한도에 걸렸습니다: {e}") from e
    return _claude_text(response)


def _claude_agent(question, system, tools, max_iterations, on_tool_call) -> str:
    from anthropic import beta_tool

    runner = _claude().beta.messages.tool_runner(
        model=MODEL,
        max_tokens=16000,
        system=system,
        tools=[beta_tool(f) for f in tools],
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": question}],
        max_iterations=max_iterations,
        **_fallback_params(),
    )
    last = None
    for message in runner:
        for block in message.content:
            if block.type == "tool_use" and on_tool_call:
                on_tool_call(block.name, dict(block.input))
        last = message
    if last is None:
        raise LLMError("모델 응답이 없습니다")
    if last.stop_reason == "tool_use":
        raise LLMError(f"반복 상한({max_iterations}회)까지 도구만 부르다 끝났습니다")
    return _claude_text(last)


def _claude_text(response: Any) -> str:
    """응답에서 텍스트만 꺼낸다. 읽기 전에 stop_reason부터 확인한다."""
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = details.category if details else None
        raise LLMError(f"모델이 응답을 거절했습니다 (category={category})")
    if response.stop_reason == "max_tokens":
        raise LLMError("max_tokens에 걸려 답이 잘렸습니다. max_tokens를 늘려 보세요")
    return "".join(block.text for block in response.content if block.type == "text")


# ---------------------------------------------------------------- Gemini

_gemini_client: Any = None


def _gemini() -> Any:
    """인증은 GEMINI_API_KEY 환경 변수(.env)에서 자동으로 찾는다."""
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        from google.genai import types

        # 무료 등급은 분당 호출 제한(429)과 혼잡(503)이 잦아 간격을 늘려 가며 다시 시도한다
        # 하루 한도에 걸린 429는 기다려도 풀리지 않으니 시도 횟수는 적게 둔다
        retry = types.HttpRetryOptions(
            attempts=4, initial_delay=2, max_delay=30, http_status_codes=[429, 500, 503, 504]
        )
        _gemini_client = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    return _gemini_client


def _gemini_thinking(effort: str) -> Any:
    from google.genai import types

    level = {"max": "xhigh"}.get(effort, effort).upper()
    return types.ThinkingConfig(thinking_level=level)


def _gemini_ask(prompt, system, effort, max_tokens, schema, model) -> str:
    from google.genai import errors, types

    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=max_tokens,
        thinking_config=_gemini_thinking(effort),
    )
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = schema
    try:
        response = _gemini().models.generate_content(model=model, contents=prompt, config=config)
    except errors.ClientError as e:
        if e.code == 429:
            raise RateLimitError(f"{model} 호출 한도에 걸렸습니다: {e.message}") from e
        raise
    return _gemini_text(response)


def _gemini_agent(question, system, tools, max_iterations, on_tool_call) -> str:
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=16000,
        thinking_config=_gemini_thinking("medium"),
        tools=tools,
        # SDK가 도구 호출 → 실행 → 결과 전달을 대신 반복한다. 상한을 넘으면 호출 상태로 멈춘다
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=max_iterations
        ),
    )
    chat = _gemini().chats.create(model=MODEL, config=config)
    response = chat.send_message(question)
    if on_tool_call:
        for content in chat.get_history():
            for part in content.parts or []:
                if part.function_call:
                    on_tool_call(part.function_call.name, dict(part.function_call.args or {}))
    if response.function_calls:
        raise LLMError(f"반복 상한({max_iterations}회)까지 도구만 부르다 끝났습니다")
    return _gemini_text(response)


def _gemini_text(response: Any) -> str:
    """응답에서 텍스트만 꺼낸다. 읽기 전에 차단 여부와 finish_reason부터 확인한다."""
    feedback = response.prompt_feedback
    if feedback and feedback.block_reason:
        raise LLMError(f"모델이 요청을 차단했습니다 (block_reason={feedback.block_reason})")
    if not response.candidates:
        raise LLMError("모델 응답이 비어 있습니다")
    reason = response.candidates[0].finish_reason
    name = getattr(reason, "name", reason)
    if name == "MAX_TOKENS":
        raise LLMError("max_tokens에 걸려 답이 잘렸습니다. max_tokens를 늘려 보세요")
    if name not in (None, "STOP"):
        raise LLMError(f"모델이 답을 끝내지 못했습니다 (finish_reason={name})")
    return response.text or ""
