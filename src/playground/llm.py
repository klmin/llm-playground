"""LLM 호출을 한 곳에 모은 얇은 래퍼. `.env`의 LLM_PROVIDER로 회사를 고른다.

Claude, Gemini, OpenAI, 그리고 내 PC의 OpenAI 호환 서버(local)를 쓸 수 있다.

모델 ID, 거절·잘림 처리, 도구 호출 루프를 여기서만 다룬다. 나머지 코드는
`ask`, `ask_json`, `run_agent`만 부르고 어떤 회사 모델인지 몰라도 된다.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

from playground import tracing
from playground.usage import record as record_usage

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "claude").strip().lower()
# 회사마다 가장 싼 축의 모델을 기본으로 둔다. 키만 넣고 돌려 보다가 큰 비용이 나오지 않게 한다
_DEFAULT_MODELS = {
    "claude": "claude-haiku-5-5",
    "gemini": "gemini-3.6-flash",
    "openai": "gpt-6-luna",
    # 내 PC에서 도는 OpenAI 호환 서버(Ollama, Msty Studio 등)에 받아 둔 모델
    "local": "qwen3.5:4b",
}
if PROVIDER not in _DEFAULT_MODELS:
    raise ValueError(
        f"LLM_PROVIDER는 claude, gemini, openai, local 중 하나여야 합니다 (지금: {PROVIDER!r})"
    )
# local은 OpenAI Chat Completions 형식을 그대로 쓴다(주소만 다르다)
_OPENAI_COMPATIBLE = ("openai", "local")
LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL") or "http://localhost:11434/v1"  # Ollama 기본 포트
# 로컬 thinking 모델은 보내지 않아도 생각부터 해서 CPU에서는 몇 배 느리다. 기본은 끈다
LOCAL_THINKING = os.getenv("LOCAL_THINKING", "").strip().lower() in ("1", "true", "yes", "on")

PROVIDERS = tuple(_DEFAULT_MODELS)


def default_model(provider: str) -> str:
    """provider의 모델. CLAUDE_MODEL / GEMINI_MODEL / OPENAI_MODEL / LOCAL_MODEL 로 바꿀 수 있다."""
    return os.getenv(f"{provider.upper()}_MODEL") or _DEFAULT_MODELS[provider]


MODEL = default_model(PROVIDER)

# 모델이 한도·서버 오류로 막히면 같은 회사의 이 모델들로 차례로 넘긴다.
# GEMINI_FALLBACK_MODELS 처럼 쉼표로 적고, 빈 값이면 넘기지 않는다.
# Claude는 API가 서버에서 대신 넘겨 주므로(fallbacks 베타) 기본값이 없다.
# Gemini 무료 등급은 한도가 모델마다 따로라 가벼운 모델로 넘기면 이어서 쓸 수 있다
_DEFAULT_FALLBACKS = {"claude": "", "gemini": "gemini-3.1-flash-lite", "openai": "", "local": ""}
_fallbacks = os.getenv(f"{PROVIDER.upper()}_FALLBACK_MODELS", _DEFAULT_FALLBACKS[PROVIDER])
FALLBACK_MODELS = [m.strip() for m in _fallbacks.split(",") if m.strip()]

# 같은 회사 모델이 모두 막히면(무료 등급 하루 한도 등) 마지막으로 넘길 회사. 지금은 local만 된다.
# 로컬 모델은 LOCAL_MODEL(기본 qwen3.5:4b)이고, 주소·생각 설정도 LOCAL_* 그대로 쓴다
FALLBACK_PROVIDER = os.getenv("FALLBACK_PROVIDER", "").strip().lower()
if FALLBACK_PROVIDER not in ("", "local"):
    raise ValueError(
        f"FALLBACK_PROVIDER는 비우거나 local이어야 합니다 (지금: {FALLBACK_PROVIDER!r})"
    )
if PROVIDER == "local":
    FALLBACK_PROVIDER = ""  # 이미 로컬이다
# Claude 서버 측 폴백(_fallback_params). 평가처럼 한 모델만 재야 할 때 disable_fallbacks로 끈다
SERVER_FALLBACK = True


def disable_fallbacks() -> None:
    """다른 모델로 넘기는 길을 모두 끈다: 같은 회사 모델, 로컬, Claude 서버 측 폴백.

    점수를 모델끼리 비교하는 평가(rag-eval, shop-eval)에서 다른 모델의 답이 섞이지 않게 쓴다.
    막히면 넘기지 않고 오류(RateLimitError 등)가 그대로 난다.
    """
    global FALLBACK_MODELS, FALLBACK_PROVIDER, SERVER_FALLBACK
    FALLBACK_MODELS = []
    FALLBACK_PROVIDER = ""
    SERVER_FALLBACK = False


LOCAL_FALLBACK_MODEL = default_model("local")

log = logging.getLogger(__name__)

ToolCallback = Callable[[str, dict[str, Any]], None]
TextCallback = Callable[[str], None]


class LLMError(RuntimeError):
    """모델이 쓸 수 있는 답을 주지 못했을 때."""


class BillingError(LLMError):
    """결제가 안 됐거나 지출 한도에 닿음. 기다려도 풀리지 않고, 다른 모델로도 넘기지 않는다."""


class ModelUnavailableError(LLMError):
    """SDK가 다시 시도해도 모델을 쓸 수 없을 때(호출 한도, 서버 오류·혼잡).

    요청 내용의 문제가 아니라서 다른 모델(FALLBACK_MODELS)로 넘길 수 있다.
    """


class RateLimitError(ModelUnavailableError):
    """다시 시도해도 호출 한도(429)에 막혔을 때. 무료 등급의 하루 한도가 대표적이다."""


# 한도에 막힌 모델은 잠시 건너뛴다. 하루 한도라면 매번 SDK 재시도(수십 초)를 기다리게 된다
_COOLDOWN = 60.0
_cooling: dict[str, float] = {}  # 모델 → 다시 써 볼 시각(time.monotonic)


def _models(first: str, also: tuple[str, ...] = ()) -> list[str]:
    """first, also, FALLBACK_MODELS를 시도할 순서로(겹치면 한 번만).

    잠시 쉬는 모델은 뒤로 미룬다(모두 쉬어도 시도).
    """
    models = list(dict.fromkeys([first, *also, *FALLBACK_MODELS]))
    now = time.monotonic()
    return sorted(models, key=lambda m: _cooling.get(m, 0.0) > now)


def _with_fallback(
    first: str,
    obs: Any,
    call: Callable[[str], Any],
    *,
    can_retry: Callable[[], bool] = lambda: True,
    also: tuple[str, ...] = (),
    local: Callable[[str], Any] | None = None,
) -> tuple[Any, str]:
    """call(모델)을 부르고, 모델을 쓸 수 없으면 다음 모델로 같은 요청을 다시 보낸다.

    거절·잘림·잘못된 요청은 다른 모델로 바꿔도 같으니 넘기지 않는다.
    can_retry: 다시 보내도 되는지. 도구가 이미 실행된 에이전트를 처음부터 다시 돌리면
               도구도 다시 실행되므로(부작용이 두 번) False를 돌려 멈춘다.
    also: first 다음에 해 볼 모델 (넘긴 뒤에도 원래 모델을 후보로 남길 때)
    local: 같은 회사 모델이 모두 막혔을 때 로컬 모델로 같은 요청을 보내는 함수.
           FALLBACK_PROVIDER=local일 때만 쓴다. 회사마다 요청 형식이 달라 따로 받는다
    돌려주는 값: (결과, 실제로 답한 모델)
    """
    models = _models(first, also)
    to_local = local is not None and FALLBACK_PROVIDER == "local"
    now = time.monotonic()
    if to_local and all(_cooling.get(m, 0.0) > now for m in models):
        # 모두 한도로 쉬는 중이면 SDK 재시도(수십 초)를 기다리지 않고 바로 넘긴다
        log.warning("%s이(가) 모두 한도에 걸려 쉬는 중이라 로컬 모델로 넘깁니다", ", ".join(models))
        return _call_local(first, obs, local)  # type: ignore[arg-type]
    for i, model in enumerate(models):
        try:
            result = call(model)
        except ModelUnavailableError as e:
            if isinstance(e, RateLimitError):
                _cooling[model] = time.monotonic() + _COOLDOWN
            if not can_retry():
                raise
            if i + 1 == len(models):
                if not to_local:
                    raise
                log.warning("%s을(를) 쓸 수 없어 로컬 모델로 넘깁니다: %s", model, e)
                return _call_local(first, obs, local)  # type: ignore[arg-type]
            log.warning("%s을(를) 쓸 수 없어 %s(으)로 넘깁니다: %s", model, models[i + 1], e)
            continue
        _cooling.pop(model, None)
        if model != first:
            obs.update(model=model, metadata={"provider": PROVIDER, "fallback_from": first})
        return result, model
    raise AssertionError("models는 비어 있지 않다")


def _call_local(first: str, obs: Any, local: Callable[[str], Any]) -> tuple[Any, str]:
    """로컬 모델(LOCAL_FALLBACK_MODEL)로 보낸다. 로컬 서버도 꺼져 있으면 그 오류가 그대로 난다."""
    model = LOCAL_FALLBACK_MODEL
    result = local(model)
    obs.update(model=model, metadata={"provider": "local", "fallback_from": first})
    return result, model


def ask(
    prompt: str,
    *,
    system: str | None = None,
    effort: str = "medium",
    max_tokens: int = 16000,
    schema: dict[str, Any] | None = None,
    model: str | None = None,
    provider: str | None = None,
    local_fallback: bool = True,
) -> str:
    """프롬프트 하나를 보내고 답 텍스트를 돌려준다.

    effort: low | medium | high | xhigh | max. 간단한 분류는 low, 답변은 medium.
    schema: JSON Schema를 주면 그 형식에 맞는 JSON 문자열로만 답한다.
    model: 이 호출만 다른 모델로 (예: 채점용). 없으면 MODEL, 다른 회사면 그 회사의 default_model.
    provider: 이 호출만 다른 회사로 (예: 답은 로컬, 채점은 Gemini). 없으면 PROVIDER.
              다른 회사로 보낸 호출은 FALLBACK_MODELS(PROVIDER의 모델)로 넘기지 않는다.
    local_fallback: False면 막혀도 로컬 모델로 넘기지 않고 오류를 낸다. 로컬 서버는 입력 상한을
              넘은 글의 앞을 알리지 않고 자르므로, 긴 글을 보낼 때 끈다.
    """
    provider = provider or PROVIDER
    if provider not in PROVIDERS:
        raise ValueError(f"provider는 {', '.join(PROVIDERS)} 중 하나여야 합니다: {provider!r}")
    other = provider != PROVIDER  # 이 호출만 다른 회사로
    model = model or (default_model(provider) if other else MODEL)
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    with tracing.observe(
        "llm.ask",
        as_type="generation",
        model=model,
        model_parameters={"effort": effort, "max_tokens": max_tokens, "json": schema is not None},
        input=messages,
        metadata={"provider": provider},
    ) as gen:

        def once(m: str) -> str:
            if provider == "gemini":
                return _gemini_ask(prompt, system, effort, max_tokens, schema, m, gen)
            if provider in _OPENAI_COMPATIBLE:
                target = provider if other else None
                return _openai_ask(messages, effort, max_tokens, schema, m, gen, provider=target)
            return _claude_ask(prompt, system, effort, max_tokens, schema, m, gen)

        if other:
            return once(model)

        def local(m: str) -> str:
            return _openai_ask(messages, effort, max_tokens, schema, m, gen, provider="local")

        return _with_fallback(model, gen, once, local=local if local_fallback else None)[0]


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
    ran: list[str] = []  # 실행된 도구. 하나라도 있으면 다른 모델로 처음부터 다시 돌리지 않는다
    tools = [_count_runs(tracing.traced_tool(f), ran) for f in tools]
    with tracing.observe(
        "llm.agent",
        as_type="agent",
        model=MODEL,
        input=question,
        metadata={"provider": PROVIDER, "max_iterations": max_iterations},
    ) as obs:
        if PROVIDER in _OPENAI_COMPATIBLE:
            # 루프를 직접 도니 모델 호출 한 번마다 넘길 수 있다
            text = _openai_agent(question, system, tools, max_iterations, on_tool_call, obs)
        else:
            # SDK가 루프를 돈다. 도구가 실행되기 전에 막혔을 때만 다른 모델로 처음부터 다시 돈다
            def once(m: str) -> str:
                if PROVIDER == "gemini":
                    # 자동 함수 호출(AFC)은 중간 호출의 토큰 수를 돌려주지 않아 도구 호출만 남는다
                    return _gemini_agent(question, system, tools, max_iterations, on_tool_call, m)
                return _claude_agent(question, system, tools, max_iterations, on_tool_call, obs, m)

            def local(m: str) -> str:
                # 로컬은 OpenAI 형식이라 같은 질문으로 루프를 처음부터 돈다 (도구가 실행되기 전에만)
                return _openai_agent(
                    question, system, tools, max_iterations, on_tool_call, obs, provider="local"
                )

            text = _with_fallback(MODEL, obs, once, can_retry=lambda: not ran, local=local)[0]
        obs.update(output=text)
        return text


def _count_runs(func: Callable[..., str], ran: list[str]) -> Callable[..., str]:
    """실행될 때마다 ran에 이름을 남긴다. SDK가 설명을 만들 수 있게 시그니처는 그대로 둔다."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        ran.append(func.__name__)
        return func(*args, **kwargs)

    return wrapper


# ---------------------------------------------------------------- 한 턴씩 (그래프용)
# run_agent는 SDK가 도구 루프를 대신 돈다. LangGraph처럼 흐름을 코드(그래프)가 쥐려면
# 모델을 한 번만 부르고 "답 또는 도구 호출"을 돌려받아야 한다. 그 한 턴이 chat이다.
# 대화 기록(messages)은 회사마다 형식이 달라 그대로 쌓고, 호출하는 쪽은 안을 들여다보지 않는다.
# 모델이 보낸 메시지(thinking 서명 포함)는 다음 요청에 손대지 않고 돌려줘야 하므로 통째로 둔다.


@dataclass(frozen=True)
class Tool:
    """모델에 알려 줄 도구 설명. input_schema는 JSON Schema."""

    name: str
    description: str
    input_schema: dict[str, Any]

    @classmethod
    def from_function(cls, func: Callable[..., Any]) -> Tool:
        """타입 힌트와 docstring(Args:)으로 설명을 만든다 (run_agent와 같은 방식)."""
        from anthropic import beta_tool

        spec = beta_tool(func)
        return cls(spec.name, spec.description, spec.input_schema)


@dataclass(frozen=True)
class ToolCall:
    id: str  # 결과를 돌려줄 때 짝을 맞추는 ID
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Turn:
    """모델 한 번의 응답. tool_calls가 비어 있으면 text가 최종 답이다."""

    text: str
    tool_calls: list[ToolCall]
    message: dict[str, Any]  # messages에 그대로 붙일 모델 메시지
    model: str = ""  # 실제로 답한 모델 (막혀서 FALLBACK_MODELS로 넘겼으면 그 모델)


def user_message(text: str) -> dict[str, Any]:
    if PROVIDER == "gemini":
        return {"role": "user", "parts": [{"text": text}]}
    return {"role": "user", "content": text}


def tool_results_message(results: list[tuple[ToolCall, str, bool]]) -> dict[str, Any]:
    """도구 실행 결과들을 한 메시지로. results: (호출, 결과 텍스트, 실패 여부).

    모델이 한 턴에 부른 도구마다 결과가 하나씩 있어야 한다 (ID로 짝을 맞춘다).
    """
    if PROVIDER == "gemini":
        parts = []
        for call, text, failed in results:
            response = {"name": call.name, "response": {"error" if failed else "result": text}}
            if call.id:  # Gemini는 ID를 주지 않을 때가 있다. 그때는 이름과 순서로 짝을 맞춘다
                response["id"] = call.id
            parts.append({"function_response": response})
        return {"role": "user", "parts": parts}
    if PROVIDER in _OPENAI_COMPATIBLE:
        # OpenAI는 결과마다 tool 메시지가 따로다. 기록에는 한 덩어리로 두고 보낼 때 펼친다
        tool_messages = [_openai_result(call.id, text, failed) for call, text, failed in results]
        return {"role": _TOOL_RESULTS, "messages": tool_messages}
    blocks = [
        {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": failed}
        for call, text, failed in results
    ]
    return {"role": "user", "content": blocks}


_FROM = "_from"  # 로컬로 넘겨 받은 모델 메시지 표시. 보낼 때는 뺀다
_ITEMS = "_items"  # OpenAI Responses가 준 출력 그대로(추론 포함). OpenAI에 돌려보낼 때만 쓴다


def used_tools(messages: list[dict[str, Any]]) -> bool:
    """기록에 도구 결과가 있는지 (OpenAI와 로컬의 형식)."""
    return any(m.get("role") == _TOOL_RESULTS for m in messages)


def _as_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Claude·Gemini 형식이 섞인 대화 기록을 OpenAI Chat Completions 형식으로 바꾼다.

    텍스트, 도구 호출, 도구 결과만 옮긴다. 생각(thinking)과 서명은 그 회사 모델만 읽으니 버린다.
    도구 호출과 결과는 ID로 짝을 맞춘다. Gemini가 ID를 주지 않았으면 순서대로 붙여 준다.
    """
    out: list[dict[str, Any]] = []
    pending: list[str] = []  # ID 없이 온 Gemini 도구 호출에 붙인 ID (결과에 차례로 쓴다)
    for message in messages:
        if message.get(_FROM) == "local" or message.get("role") == "tool":
            out.append({k: v for k, v in message.items() if k != _FROM})
        elif message.get("role") == _TOOL_RESULTS:
            out.extend(message["messages"])
        elif "parts" in message:
            out.extend(_gemini_as_openai(message, pending, len(out)))
        else:
            out.extend(_claude_as_openai(message))
    return out


def _claude_as_openai(message: dict[str, Any]) -> list[dict[str, Any]]:
    role, content = message["role"], message.get("content")
    if isinstance(content, str) or content is None:
        # 글만 있는 메시지이거나 이미 OpenAI 형식(LLM_PROVIDER=openai의 tool_calls 포함)이다.
        # tool_calls를 버리면 뒤의 도구 결과가 짝 없는 tool_call_id가 되므로 그대로 둔다
        return [{k: v for k, v in message.items() if k != _FROM}]
    texts = [b["text"] for b in content if b.get("type") == "text"]
    if role == "assistant":
        record: dict[str, Any] = {"role": "assistant", "content": "".join(texts) or None}
        calls = [
            _openai_call(b["id"], b["name"], b.get("input") or {})
            for b in content
            if b.get("type") == "tool_use"
        ]
        if calls:
            record["tool_calls"] = calls
        return [record]
    # 사용자 메시지: 도구 결과는 tool 메시지로 (도구 호출 바로 뒤에 와야 한다), 글은 그 뒤에
    out = [
        _openai_result(b["tool_use_id"], _block_text(b.get("content")), b.get("is_error", False))
        for b in content
        if b.get("type") == "tool_result"
    ]
    if texts:
        out.append({"role": "user", "content": "\n".join(texts)})
    return out


def _gemini_as_openai(
    message: dict[str, Any], pending: list[str], position: int
) -> list[dict[str, Any]]:
    parts = message.get("parts") or []
    texts = [p["text"] for p in parts if p.get("text") and not p.get("thought")]
    if message.get("role") == "model":
        record: dict[str, Any] = {"role": "assistant", "content": "".join(texts) or None}
        calls = []
        for i, part in enumerate(p for p in parts if p.get("function_call")):
            call = part["function_call"]
            id_ = call.get("id")
            if not id_:
                id_ = f"call_{position}_{i}"
                pending.append(id_)
            calls.append(_openai_call(id_, call.get("name") or "", call.get("args") or {}))
        if calls:
            record["tool_calls"] = calls
        return [record]
    out = []
    for part in parts:
        response = part.get("function_response")
        if not response:
            continue
        id_ = response.get("id") or (pending.pop(0) if pending else "")
        body = response.get("response") or {}
        if "error" in body:
            out.append(_openai_result(id_, str(body["error"]), True))
        elif "result" in body:
            out.append(_openai_result(id_, str(body["result"]), False))
        else:
            out.append(_openai_result(id_, json.dumps(body, ensure_ascii=False), False))
    if texts:
        out.append({"role": "user", "content": "\n".join(texts)})
    return out


def _openai_call(id_: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    arguments = json.dumps(args, ensure_ascii=False)
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def local_call(name: str, args: dict[str, Any]) -> Turn:
    """로컬 모델이 도구를 부른 것처럼 만든 한 턴. 모델이 부르지 않은 도구를 코드가 부를 때 쓴다."""
    id_ = f"call_{uuid.uuid4().hex[:8]}"
    message = {"role": "assistant", "content": None, "tool_calls": [_openai_call(id_, name, args)]}
    return Turn("", [ToolCall(id_, name, args)], message)


def _openai_result(id_: str, text: str, failed: bool) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": id_, "content": f"오류: {text}" if failed else text}


def _block_text(content: Any) -> str:
    """Claude tool_result의 content (문자열 또는 블록 목록)를 글로."""
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return "" if content is None else str(content)


def chat(
    messages: list[dict[str, Any]],
    *,
    system: str,
    tools: list[Tool],
    effort: str = "medium",
    max_tokens: int = 16000,
    on_text: TextCallback | None = None,
) -> Turn:
    """대화 기록을 보내고 모델의 다음 한 턴(답 또는 도구 호출)을 받는다.

    on_text: 주면 스트리밍으로 받아 텍스트 조각이 생길 때마다 부른다(생각 내용은 빼고).
             다 받은 뒤 돌려주는 Turn은 스트리밍하지 않을 때와 같다.
    """
    with tracing.observe(
        "llm.chat",
        as_type="generation",
        model=MODEL,
        model_parameters={"effort": effort, "max_tokens": max_tokens},
        input=messages,
        metadata={"provider": PROVIDER, "tools": [t.name for t in tools]},
    ) as gen:
        sent: list[
            str
        ] = []  # 이미 내보낸 조각. 있으면 다른 모델로 다시 보내지 않는다(같은 글이 두 번)

        def emit(text: str) -> None:
            sent.append(text)
            on_text(text)  # type: ignore[misc]

        stream = emit if on_text else None

        def once(m: str) -> Turn:
            if PROVIDER == "gemini":
                return _gemini_chat(messages, system, tools, effort, max_tokens, gen, m, stream)
            if PROVIDER in _OPENAI_COMPATIBLE:
                return _openai_chat(messages, system, tools, effort, max_tokens, gen, m, stream)
            return _claude_chat(messages, system, tools, effort, max_tokens, gen, m, stream)

        def local(m: str) -> Turn:
            history = _as_openai(messages)  # 기록을 OpenAI 형식으로 바꿔 보낸다
            turn = _openai_chat(
                history, system, tools, effort, max_tokens, gen, m, stream, provider="local"
            )
            # 로컬이 쓴 메시지라고 표시한다. 다음 턴에 원래 회사가 이 형식을 읽지 못한다
            return dataclasses.replace(turn, message={**turn.message, _FROM: "local"})

        if PROVIDER != "local" and any(m.get(_FROM) == "local" for m in messages):
            # 이 대화는 이미 로컬로 넘어갔다. 원래 회사로 돌아가려면 로컬 메시지를 되바꿔야 해서
            # 기록에 로컬 메시지가 남아 있는 동안은 로컬로 계속 간다
            turn, model = _call_local(MODEL, gen, local)
        else:
            turn, model = _with_fallback(MODEL, gen, once, can_retry=lambda: not sent, local=local)
        gen.update(output=turn.message)
        return dataclasses.replace(turn, model=model)


def claude_usage(response: Any) -> dict[str, int]:
    """Claude 응답의 토큰 수. Langfuse의 usage_details 형식 (input, output, 캐시)."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    fields = {
        "input": "input_tokens",
        "output": "output_tokens",
        "cache_read_input_tokens": "cache_read_input_tokens",
        "cache_creation_input_tokens": "cache_creation_input_tokens",
    }
    return {k: n for k, attr in fields.items() if (n := getattr(usage, attr, None))}


def gemini_usage(response: Any) -> dict[str, int]:
    """Gemini 응답의 토큰 수. 생각(thinking) 토큰도 출력 요금으로 매겨지므로 따로 남긴다.

    Langfuse는 항목을 모두 더해 total을 만든다. Gemini의 prompt_token_count에는 캐시된 토큰이
    들어 있어서, 두 번 세지 않게 캐시분을 빼고 input에 둔다.
    """
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {}
    cached = usage.cached_content_token_count or 0
    counts = {
        "input": (usage.prompt_token_count or 0) - cached,
        "input_cached": cached,
        "output": usage.candidates_token_count or 0,
        "output_reasoning": usage.thoughts_token_count or 0,
    }
    return {k: n for k, n in counts.items() if n}


def openai_usage(response: Any) -> dict[str, int]:
    """OpenAI 응답의 토큰 수. 입력에는 캐시분이, 출력에는 추론 토큰이 들어 있어서 Langfuse가
    더할 때 두 번 세지 않게 나눠 둔다. Chat Completions와 Responses는 필드 이름이 다르다."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    asked, answered = (
        ("input_tokens", "output_tokens")
        if hasattr(usage, "input_tokens")
        else ("prompt_tokens", "completion_tokens")
    )
    cached = getattr(getattr(usage, f"{asked}_details", None), "cached_tokens", None) or 0
    details = getattr(usage, f"{answered}_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) or 0
    counts = {
        "input": (getattr(usage, asked) or 0) - cached,
        "input_cached": cached,
        "output": (getattr(usage, answered) or 0) - reasoning,
        "output_reasoning": reasoning,
    }
    return {k: n for k, n in counts.items() if n}


# ---------------------------------------------------------------- Claude

# 안전 분류기가 요청을 거절하면 같은 요청을 다른 모델로 다시 돌려 주는 서버 측 기능.
# 지원하는 모델에서만 켠다. 기본 모델인 Haiku는 지원하지 않아 거절이 그대로 LLMError가 된다.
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


def _fallback_params(model: str) -> dict[str, Any]:
    if not SERVER_FALLBACK or model not in _FALLBACK_MODELS:
        return {}
    return {"betas": [_FALLBACK_BETA], "fallbacks": "default"}


def _claude_ask(prompt, system, effort, max_tokens, schema, model, gen) -> str:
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
    with _claude_errors(model):
        response = _claude().beta.messages.create(**params, **_fallback_params(model))
    return _finish(gen, response, claude_usage, _claude_text, "claude", model)


@contextlib.contextmanager
def _claude_errors(model: str) -> Iterator[None]:
    """SDK가 다시 시도하고도 실패한 한도·서버 오류를 ModelUnavailableError로 바꾼다."""
    import anthropic

    try:
        yield
    except anthropic.RateLimitError as e:
        raise RateLimitError(f"{model} 호출 한도에 걸렸습니다: {e}") from e
    except (anthropic.InternalServerError, anthropic.APIConnectionError) as e:
        raise ModelUnavailableError(f"{model}을(를) 쓸 수 없습니다: {e}") from e
    except _transport_errors() as e:  # 스트림 본문을 읽다 끊기면 SDK가 httpx 예외를 그대로 낸다
        raise ModelUnavailableError(f"{model}의 응답을 읽다 끊겼습니다: {type(e).__name__}") from e


def _used(gen: Any, provider: str | None, model: str, details: dict[str, int]) -> None:
    """모델 호출 한 번의 토큰 수를 트레이스(Langfuse)와 집계(usage.meter)에 남긴다."""
    gen.update(usage_details=details)
    record_usage(provider or PROVIDER, model, details)


def _finish(gen, response, counts, text, provider: str, model: str) -> str:
    """토큰 수를 남긴 뒤 텍스트를 꺼낸다. 거절·잘림으로 예외가 나도 쓴 토큰은 기록된다."""
    _used(gen, provider, model, counts(response))
    result = text(response)
    gen.update(output=result)
    return result


def _claude_agent(question, system, tools, max_iterations, on_tool_call, obs, model) -> str:
    from anthropic import beta_tool

    runner = _claude().beta.messages.tool_runner(
        model=model,
        max_tokens=16000,
        system=system,
        tools=[beta_tool(f) for f in tools],
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": question}],
        max_iterations=max_iterations,
        **_fallback_params(model),
    )
    last = None
    total: dict[str, int] = {}
    turns = 0
    with _claude_errors(model):  # 모델 호출은 반복할 때 일어난다
        for message in runner:
            for block in message.content:
                if block.type == "tool_use" and on_tool_call:
                    on_tool_call(block.name, dict(block.input))
            # 모델 호출 한 번에 응답 하나. 토큰은 더해서 에이전트 단위로 남긴다
            counts = claude_usage(message)
            record_usage("claude", model, counts)
            for key, n in counts.items():
                total[key] = total.get(key, 0) + n
            turns += 1
            last = message
    obs.update(metadata={"usage": total, "turns": turns})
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


def _gemini_ask(prompt, system, effort, max_tokens, schema, model, gen) -> str:
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=max_tokens,
        thinking_config=_gemini_thinking(effort),
    )
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = schema
    with _gemini_errors(model):
        response = _gemini().models.generate_content(model=model, contents=prompt, config=config)
    return _finish(gen, response, gemini_usage, _gemini_text, "gemini", model)


@contextlib.contextmanager
def _gemini_errors(model: str) -> Iterator[None]:
    """SDK가 다시 시도하고도 실패한 한도·서버 오류를 ModelUnavailableError로 바꾼다."""
    from google.genai import errors

    try:
        yield
    except errors.ClientError as e:
        if e.code == 429:
            raise RateLimitError(f"{model} 호출 한도에 걸렸습니다: {e.message}") from e
        raise
    except errors.ServerError as e:
        raise ModelUnavailableError(f"{model}을(를) 쓸 수 없습니다: {e.message}") from e
    except _transport_errors() as e:  # 연결 실패, 시간 초과는 HTTP 응답 없이 전송 계층에서 난다
        raise ModelUnavailableError(f"{model}에 연결하지 못했습니다: {type(e).__name__}") from e


def _transport_errors() -> tuple[type[BaseException], ...]:
    """google-genai가 쓰는 HTTP 라이브러리(httpx, 있으면 httpx2)의 전송 오류."""
    import httpx

    found: list[type[BaseException]] = [httpx.TransportError]
    try:
        import httpx2

        found.append(httpx2.TransportError)
    except ImportError:
        pass
    return tuple(found)


def _gemini_agent(question, system, tools, max_iterations, on_tool_call, model) -> str:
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
    chat = _gemini().chats.create(model=model, config=config)
    with _gemini_errors(model):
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
    _gemini_check(response)
    return response.text or ""


def _gemini_check(response: Any) -> None:
    """차단, 빈 응답, 잘림이면 LLMError."""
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


# ---------------------------------------------------------------- chat (한 턴)


def _claude_chat(messages, system, tools, effort, max_tokens, gen, model, on_text=None) -> Turn:
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "tools": [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ],
        "output_config": {"effort": effort},
        "messages": messages,
        # 도구 정의·시스템 프롬프트·지난 기록은 턴마다 그대로 다시 보내니 캐시한다. 마지막 블록까지
        # 캐시에 쓰고, 다음 턴은 그 앞부분을 캐시에서 읽는다(캐시 읽기는 입력 단가의 1/10~1/20)
        "cache_control": {"type": "ephemeral"},
        **_fallback_params(model),
    }
    with _claude_errors(model):
        if on_text is None:
            response = _claude().beta.messages.create(**params)
        else:
            # SDK가 조각을 모아 끝나면 create와 같은 메시지(thinking 서명 포함)를 만들어 준다
            with _claude().beta.messages.stream(**params) as stream:
                for text in stream.text_stream:
                    on_text(text)
                response = stream.get_final_message()
            if response.stop_reason is None:
                # 종료 사유는 마지막 message_delta에 온다. 없으면 중간에 끊긴 것이라
                # 받은 만큼을 답으로 쓰지 않는다 (get_final_message는 끝났는지 확인하지 않는다)
                raise ModelUnavailableError(f"{model}의 응답 스트림이 끝나지 않고 끊겼습니다")
    _used(gen, "claude", model, claude_usage(response))
    text = _claude_text(response)  # 거절·잘림이면 여기서 LLMError
    calls = [
        ToolCall(block.id, block.name, dict(block.input))
        for block in response.content
        if block.type == "tool_use"
    ]
    content = [block.model_dump(mode="json", exclude_none=True) for block in response.content]
    return Turn(text, calls, {"role": "assistant", "content": content})


def _gemini_chat(messages, system, tools, effort, max_tokens, gen, model, on_text=None) -> Turn:
    from google.genai import types

    declarations = [
        types.FunctionDeclaration(
            name=t.name, description=t.description, parameters_json_schema=t.input_schema
        )
        for t in tools
    ]
    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=max_tokens,
        thinking_config=_gemini_thinking(effort),
        tools=[types.Tool(function_declarations=declarations)] if declarations else None,
    )
    with _gemini_errors(model):  # 스트리밍은 조각을 읽는 중에도 끊길 수 있어 다 읽을 때까지
        if on_text is None:
            response = _gemini().models.generate_content(
                model=model, contents=messages, config=config
            )
        else:
            chunks = _gemini().models.generate_content_stream(
                model=model, contents=messages, config=config
            )
            response = _gemini_collect(chunks, on_text)
    _used(gen, "gemini", model, gemini_usage(response))
    _gemini_check(response)  # 차단·잘림이면 여기서 LLMError
    content = response.candidates[0].content
    if content is None:
        raise LLMError("모델 응답이 비어 있습니다")
    # response.text는 도구 호출이 섞이면 경고를 내므로 텍스트 조각만 직접 모은다
    text = "".join(p.text for p in content.parts or [] if p.text and not p.thought)
    calls = [
        ToolCall(call.id or "", call.name or "", dict(call.args or {}))
        for call in response.function_calls or []
    ]
    # thought_signature 같은 bytes는 base64 문자열이 된다. 다시 보낼 때 SDK가 bytes로 되돌린다
    return Turn(text, calls, content.model_dump(mode="json", exclude_none=True))


def _gemini_collect(chunks: Any, on_text: TextCallback) -> Any:
    """스트리밍 조각들을 generate_content와 같은 응답 하나로 모은다.

    조각마다 parts를 그대로 이어 붙인다. thought_signature는 빈 텍스트 조각에 따로 올 수 있어
    조각을 고치지 않고, 서명도 생각 표시도 없는 텍스트끼리만 합쳐 기록을 줄인다.
    차단 이유(prompt_feedback), 종료 사유, 토큰 수는 마지막으로 받은 값을 쓴다.
    """
    from google.genai import types

    parts: list[Any] = []
    finish = usage = feedback = None
    for chunk in chunks:
        feedback = chunk.prompt_feedback or feedback
        usage = chunk.usage_metadata or usage
        if not chunk.candidates:
            continue
        candidate = chunk.candidates[0]
        finish = candidate.finish_reason or finish
        for part in (candidate.content.parts if candidate.content else None) or []:
            if part.text and not part.thought:
                on_text(part.text)
            if parts and _plain_text(part) and _plain_text(parts[-1]):
                parts[-1] = types.Part(text=parts[-1].text + part.text)
            else:
                parts.append(part)
    if finish is None and not (feedback and feedback.block_reason):
        # 종료 사유는 마지막 조각에 온다. 없으면 중간에 끊긴 것이라 받은 만큼을 답으로 쓰지 않는다
        # (차단은 종료 사유 없이 prompt_feedback으로만 오므로 아래 확인에서 차단으로 알린다)
        raise ModelUnavailableError("Gemini 응답 스트림이 끝나지 않고 끊겼습니다")
    candidates = []
    if parts or finish:
        content = types.Content(role="model", parts=parts)
        candidates.append(types.Candidate(content=content, finish_reason=finish))
    return types.GenerateContentResponse(
        candidates=candidates, usage_metadata=usage, prompt_feedback=feedback
    )


def _plain_text(part: Any) -> bool:
    """텍스트만 있는 조각 (생각, 서명, 도구 호출이 없음)."""
    rest = part.model_dump(exclude_none=True, exclude={"text"})
    return part.text is not None and not rest


# ---------------------------------------------------------------- OpenAI (Chat Completions)

_TOOL_RESULTS = "tool_results"  # tool_results_message가 만든 묶음. 보낼 때 tool 메시지들로 펼친다

# 기다려도 풀리지 않는 결제 문제. 선불 크레딧을 다 쓰면 code는 credit_balance_exhausted,
# type은 insufficient_quota로 오는 등 둘이 다를 수 있어 둘 다 본다
_OPENAI_BILLING_CODES = {"billing_not_active", "insufficient_quota", "credit_balance_exhausted"}

_openai_client: Any = None


def _openai() -> Any:
    """인증은 OPENAI_API_KEY 환경 변수(.env)에서 자동으로 찾는다.

    local이면 LOCAL_BASE_URL의 서버로 보낸다. 로컬 서버는 보통 키를 보지 않지만 SDK가 키를
    요구하므로 LOCAL_API_KEY(없으면 아무 값)를 넣는다. OpenAI 키가 로컬 서버로 가지 않게 한다.
    SDK가 429·5xx를 간격을 늘려 가며 다시 시도한다(max_retries).
    """
    global _openai_client
    if _openai_client is None:
        import openai

        if PROVIDER == "local":
            _openai_client = _new_local_client()
        else:
            _openai_client = openai.OpenAI(max_retries=3)
    return _openai_client


def _new_local_client() -> Any:
    import openai

    return openai.OpenAI(
        base_url=LOCAL_BASE_URL,
        api_key=os.getenv("LOCAL_API_KEY") or "local",
        max_retries=1,  # 꺼진 서버에 여러 번 붙어 볼 필요가 없다
    )


_local_client: Any = None
_cloud_openai_client: Any = None


def _client(provider: str | None) -> Any:
    """provider(없으면 PROVIDER)의 OpenAI 호환 클라이언트.

    클라우드 회사에서 로컬로 넘겼거나, 호출 하나만 다른 회사로 보낼 때(ask의 provider)는
    PROVIDER와 다른 클라이언트가 따로 필요하다.
    """
    global _local_client, _cloud_openai_client
    if provider in (None, PROVIDER):
        return _openai()
    if provider == "local":
        if _local_client is None:
            _local_client = _new_local_client()
        return _local_client
    if _cloud_openai_client is None:  # PROVIDER가 local인데 이 호출만 OpenAI로
        import openai

        _cloud_openai_client = openai.OpenAI(max_retries=3)
    return _cloud_openai_client


def _is_local(provider: str | None) -> bool:
    return (provider or PROVIDER) == "local"


def _openai_limit(max_tokens: int, provider: str | None = None) -> dict[str, Any]:
    """출력 상한. OpenAI는 max_completion_tokens를 쓰지만 Ollama는 max_tokens만 읽고
    max_completion_tokens는 무시해(상한 없이 끝까지 생성) local이면 max_tokens로 보낸다."""
    if _is_local(provider):
        return {"max_tokens": max_tokens}
    return {"max_completion_tokens": max_tokens}


def _openai_effort(effort: str, provider: str | None = None) -> dict[str, Any]:
    """OpenAI는 reasoning_effort로 생각 정도를 정한다.

    local은 LOCAL_THINKING이 아니면 none을 보내 생각을 끈다. Ollama의 thinking 모델(qwen3.5,
    gemma4 등)은 값을 빼면 생각을 켠 채로 답해 CPU에서는 몇 배 느리다.
    생각을 지원하지 않는 모델(llama3.2 등)도 none은 받지만, 생각을 켜는 값(low 등)은
    400(does not support thinking)으로 거절하므로 LOCAL_THINKING은 thinking 모델에만 켠다.
    """
    if _is_local(provider) and not LOCAL_THINKING:
        return {"reasoning_effort": "none"}
    return {"reasoning_effort": effort}


def _openai_messages(system: str | None, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [{"role": "system", "content": system}] if system else []
    for message in messages:
        if message.get("role") == _TOOL_RESULTS:
            out.extend(message["messages"])
        else:
            out.append({k: v for k, v in message.items() if k not in (_FROM, _ITEMS)})
    return out


def _openai_create(gen: Any, *, provider: str | None = None, **params: Any) -> Any:
    with _openai_errors(params["model"], provider):
        response = _client(provider).chat.completions.create(**params)
    _used(gen, provider, params["model"], openai_usage(response))
    return response


@contextlib.contextmanager
def _openai_errors(model: str, provider: str | None = None) -> Iterator[None]:
    """SDK가 다시 시도하고도 실패한 한도·서버 오류를 ModelUnavailableError로 바꾼다."""
    import openai

    try:
        yield
    except openai.RateLimitError as e:
        # 결제가 안 됐거나 크레딧이 없어도 429로 온다. 기다려도 풀리지 않으니 따로 알린다
        if e.code in _OPENAI_BILLING_CODES or e.type in _OPENAI_BILLING_CODES:
            raise BillingError(
                f"OpenAI 결제가 활성화되지 않았거나 크레딧이 없습니다 ({e.code}). "
                "https://platform.openai.com/settings/organization/billing 에서 확인하세요"
            ) from e
        raise RateLimitError(f"{model} 호출 한도에 걸렸습니다: {e}") from e
    except (openai.InternalServerError, openai.APIConnectionError) as e:
        hint = ""
        if _is_local(provider):
            hint = f" (로컬 서버 {LOCAL_BASE_URL}가 켜져 있는지 확인하세요)"
        raise ModelUnavailableError(f"{model}을(를) 쓸 수 없습니다: {e}{hint}") from e
    except _transport_errors() as e:  # 스트림 본문을 읽다 끊기면 SDK가 httpx 예외를 그대로 낸다
        raise ModelUnavailableError(f"{model}의 응답을 읽다 끊겼습니다: {type(e).__name__}") from e


def _openai_stream(
    gen: Any, on_text: TextCallback, *, provider: str | None = None, **params: Any
) -> Any:
    """스트리밍으로 받아 조각을 모아 create와 같은 ChatCompletion 하나로 만든다.

    도구 호출은 index별로 id·이름·인자(JSON 문자열)가 나눠 오므로 이어 붙인다.
    """
    from openai.types.chat import ChatCompletion

    content: list[str] = []
    refusal: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finish = usage = None
    with _openai_errors(params["model"], provider):  # 조각을 읽는 중에도 끊길 수 있다
        stream = _client(provider).chat.completions.create(
            **params, stream=True, stream_options={"include_usage": True}
        )
        for chunk in stream:
            if chunk.usage:  # 토큰 수는 choices가 빈 마지막 조각에 온다
                usage = chunk.usage.model_dump()
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish = choice.finish_reason or finish
            delta = choice.delta
            if delta.content:
                content.append(delta.content)
                on_text(delta.content)
            if delta.refusal:
                refusal.append(delta.refusal)
            for part in delta.tool_calls or []:
                call = calls.setdefault(
                    part.index,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] = part.id or call["id"]
                if part.function:
                    call["function"]["name"] += part.function.name or ""
                    call["function"]["arguments"] += part.function.arguments or ""
    if finish is None:
        raise ModelUnavailableError(f"{params['model']}의 응답 스트림이 끝나지 않고 끊겼습니다")
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content) or None,
        "refusal": "".join(refusal) or None,
    }
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    response = ChatCompletion.model_validate(
        {
            "id": "stream",
            "object": "chat.completion",
            "created": 0,
            "model": params["model"],
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": usage,
        }
    )
    _used(gen, provider, params["model"], openai_usage(response))
    return response


def _openai_check(response: Any) -> Any:
    """거절, 빈 응답, 잘림, 필터면 LLMError. 아니면 첫 choice의 message."""
    if not response.choices:
        raise LLMError("모델 응답이 비어 있습니다")
    choice = response.choices[0]
    message = choice.message
    if getattr(message, "refusal", None):
        raise LLMError("모델이 응답을 거절했습니다")
    reason = choice.finish_reason
    if reason == "length":
        raise LLMError("max_tokens에 걸려 답이 잘렸습니다. max_tokens를 늘려 보세요")
    if reason == "content_filter":
        raise LLMError("콘텐츠 필터에 걸려 답이 막혔습니다 (finish_reason=content_filter)")
    if reason not in ("stop", "tool_calls"):
        raise LLMError(f"모델이 답을 끝내지 못했습니다 (finish_reason={reason})")
    return message


def _openai_ask(messages, effort, max_tokens, schema, model, gen, provider=None) -> str:
    params: dict[str, Any] = {
        "model": model,
        "messages": messages,
        **_openai_limit(max_tokens, provider),
        **_openai_effort(effort, provider),
    }
    if schema is not None:
        # strict가 아니면 모델이 required 속성을 빠뜨리기도 한다
        params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema, "strict": _can_be_strict(schema)},
        }
    response = _openai_create(gen, provider=provider, **params)
    text = _openai_check(response).content or ""
    gen.update(output=text)
    return text


def _can_be_strict(schema: Any) -> bool:
    """OpenAI의 strict는 모든 속성이 required이고 additionalProperties가 false여야 받는다"""
    if isinstance(schema, list):
        return all(map(_can_be_strict, schema))
    if not isinstance(schema, dict):
        return True
    if schema.get("type") == "object" and not (
        schema.get("additionalProperties") is False
        and set(schema.get("required", [])) == set(schema.get("properties", {}))
    ):
        return False
    return all(map(_can_be_strict, schema.values()))


def _openai_chat(
    messages, system, tools, effort, max_tokens, gen, model, on_text=None, provider=None
) -> Turn:
    """OpenAI는 Responses로, 로컬 서버는 Chat Completions로 한 턴을 받는다"""
    if not _is_local(provider):
        return _responses_chat(messages, system, tools, effort, max_tokens, gen, model, on_text)
    params: dict[str, Any] = {
        "model": model,
        "messages": _openai_messages(system, messages),
        **_openai_limit(max_tokens, provider),
        **_openai_effort(effort, provider),
    }
    if tools:
        params["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
    if on_text is None:
        response = _openai_create(gen, provider=provider, **params)
    else:
        response = _openai_stream(gen, on_text, provider=provider, **params)
    message = _openai_check(response)  # 거절·잘림이면 여기서 LLMError
    calls = []
    for call in message.tool_calls or []:
        if call.type != "function":
            raise LLMError(f"모르는 도구 호출 종류입니다 ({call.type})")
        calls.append(_tool_call(call.id, call.function.name, call.function.arguments))
    record: dict[str, Any] = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        record["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ]
    return Turn(message.content or "", calls, record)


def _tool_call(id_: str, name: str, arguments: str) -> ToolCall:
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        args = None
    if not isinstance(args, dict):
        # 모델이 늘 올바른 JSON을 만들지는 않는다. 엉뚱한 인자로 도구를 부르지 않는다
        raise LLMError(f"도구 {name}의 인자가 JSON 객체가 아닙니다")
    return ToolCall(id_, name, args)


# OpenAI의 새 모델은 Chat Completions에서 추론과 도구를 함께 쓰지 못한다(400). 기록은 로컬로 넘길 수
# 있게 Chat Completions 형식으로 두고, Responses의 출력은 _ITEMS에 함께 남긴다


def _responses_chat(messages, system, tools, effort, max_tokens, gen, model, on_text) -> Turn:
    params: dict[str, Any] = {
        "model": model,
        "input": _responses_input(messages),
        "max_output_tokens": max_tokens,
        "reasoning": {"effort": effort},
        # 대화를 OpenAI에 저장하지 않는다. 추론은 암호화된 채로 받아 다음 턴에 돌려준다
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    if system:
        params["instructions"] = system
    if tools:
        params["tools"] = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
                "strict": False,  # 선택 인자가 있는 도구도 받게
            }
            for t in tools
        ]
    with _openai_errors(model):
        if on_text is None:
            response = _client("openai").responses.create(**params)
        else:
            stream = _client("openai").responses.create(**params, stream=True)
            response = _responses_collect(stream, on_text, model)
    _used(gen, "openai", model, openai_usage(response))
    text = _responses_text(response, model)
    calls = [
        _tool_call(item.call_id, item.name, item.arguments)
        for item in response.output
        if item.type == "function_call"
    ]
    record: dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        record["tool_calls"] = [_openai_call(c.id, c.name, c.args) for c in calls]
    record[_ITEMS] = [item.model_dump(mode="json", exclude_none=True) for item in response.output]
    return Turn(text, calls, record)


def _responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """대화 기록을 Responses의 입력으로. 모델이 쓴 것은 받은 그대로 돌려준다"""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == _TOOL_RESULTS:
            out.extend(
                {
                    "type": "function_call_output",
                    "call_id": result["tool_call_id"],
                    "output": result["content"],
                }
                for result in message["messages"]
            )
        elif _ITEMS in message:
            out.extend(message[_ITEMS])
        else:  # 사용자 메시지이거나, Chat Completions로 받던 때의 기록
            if message.get("content"):
                out.append({"role": message["role"], "content": message["content"]})
            out.extend(
                {"type": "function_call", "call_id": call["id"], **call["function"]}
                for call in message.get("tool_calls", [])
            )
    return out


def _responses_collect(stream: Any, on_text: TextCallback, model: str) -> Any:
    """글 조각은 on_text로 넘기고, 마지막에 오는 완성된 응답을 돌려준다"""
    for event in stream:
        if event.type == "response.output_text.delta":
            on_text(event.delta)
        elif event.type in ("response.completed", "response.incomplete", "response.failed"):
            return event.response
        elif event.type == "error":
            raise ModelUnavailableError(f"{model}을(를) 쓸 수 없습니다: {event.message}")
    raise ModelUnavailableError(f"{model}의 응답 스트림이 끝나지 않고 끊겼습니다")


def _responses_text(response: Any, model: str) -> str:
    """거절, 잘림, 필터, 실패면 LLMError. 아니면 답의 글"""
    if error := response.error:
        message = f"{model}이(가) 답하지 못했습니다 ({error.code}): {error.message}"
        if error.code == "rate_limit_exceeded":
            raise RateLimitError(message)
        raise (ModelUnavailableError if error.code == "server_error" else LLMError)(message)
    parts = [p for item in response.output if item.type == "message" for p in item.content]
    if any(part.type == "refusal" for part in parts):
        raise LLMError("모델이 응답을 거절했습니다")
    if response.status == "incomplete":
        reason = response.incomplete_details and response.incomplete_details.reason
        if reason == "max_output_tokens":
            raise LLMError("max_tokens에 걸려 답이 잘렸습니다. max_tokens를 늘려 보세요")
        raise LLMError(f"모델이 답을 끝내지 못했습니다 ({reason})")
    if response.status != "completed" or not response.output:
        raise LLMError(f"모델 응답이 비어 있습니다 (status={response.status})")
    return "".join(part.text for part in parts)


class _UsageSum:
    """에이전트 루프의 턴마다 토큰을 더한다 (_used가 gen.update로 넘긴다)."""

    def __init__(self) -> None:
        self.usage: dict[str, int] = {}

    def update(self, usage_details: dict[str, int] | None = None, **_: Any) -> None:
        for key, n in (usage_details or {}).items():
            self.usage[key] = self.usage.get(key, 0) + n


def _openai_agent(question, system, tools, max_iterations, on_tool_call, obs, provider=None) -> str:
    """도구 루프를 직접 돈다 (OpenAI SDK에는 Claude의 tool_runner 같은 것이 없다).

    provider: local이면 처음부터 로컬 모델로 돈다 (Claude·Gemini가 막혀 넘겨 받았을 때).
    """
    specs = [Tool.from_function(f) for f in tools]
    funcs = {spec.name: f for spec, f in zip(specs, tools, strict=True)}
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    total = _UsageSum()
    on_local = provider not in (None, PROVIDER)

    def step(m: str, target: str | None = None) -> Turn:
        return _openai_chat(messages, system, specs, "medium", 16000, total, m, provider=target)

    def local(m: str) -> Turn:
        nonlocal on_local
        on_local = True  # 기록이 같은 형식이라 이어서 돌 수 있다. 넘긴 뒤에는 로컬로 계속 간다
        return step(m, "local")

    try:
        model = MODEL
        for i in range(max_iterations + 1):  # 도구를 부르는 턴 max_iterations번 + 마지막 답
            if on_local:
                turn = step(LOCAL_FALLBACK_MODEL, "local")
            else:
                # 턴마다 넘길 수 있다. 한 번 넘긴 뒤에는 그 모델로 계속 간다
                turn, model = _with_fallback(
                    model,
                    obs,
                    step,
                    also=(MODEL,),  # 넘긴 모델마저 막히면 원래 모델이 풀렸을 수 있다
                    local=local,
                )
            messages.append(turn.message)
            if not turn.tool_calls:
                return turn.text
            if i == max_iterations:  # 답만 받을 턴인데 또 도구를 부르면 실행하지 않고 멈춘다
                break
            results = []
            for call in turn.tool_calls:
                if on_tool_call:
                    on_tool_call(call.name, call.args)
                func = funcs.get(call.name)
                if func is None:
                    results.append((call, f"모르는 도구입니다: {call.name}", True))
                    continue
                try:
                    results.append((call, str(func(**call.args)), False))
                except Exception as e:  # 도구 실패는 모델에 알려 다른 방법을 찾게 한다
                    results.append((call, f"{type(e).__name__}", True))
            # tool_results_message는 PROVIDER 형식이라, 로컬로 도는 Claude·Gemini에서도
            # 맞도록 OpenAI 형식으로 직접 만든다
            tool_messages = [_openai_result(c.id, text, failed) for c, text, failed in results]
            messages.append({"role": _TOOL_RESULTS, "messages": tool_messages})
        raise LLMError(f"반복 상한({max_iterations}회)까지 도구만 부르다 끝났습니다")
    finally:
        obs.update(metadata={"usage": total.usage})
