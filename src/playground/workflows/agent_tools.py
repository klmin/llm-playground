"""그래프 에이전트가 쓰는 도구 묶음. 파이썬 함수와 MCP 서버의 도구를 같은 모양으로 맞춘다.

read_only가 아닌 도구(쓰기)는 그래프가 실행 전에 사람 승인을 받는다(graph_agent.approve).
MCP 도구는 서버가 붙인 readOnlyHint를 따른다. 표시가 없으면 쓰기로 본다(안전한 쪽).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from playground import guardrails, llm, telemetry, tracing

# 도구 결과 최대 길이. 결과는 대화 기록에 쌓여 이후 매 턴 다시 보내지므로 비용을 막는다
MAX_RESULT_CHARS = 4000

Runner = Callable[[dict[str, Any]], Awaitable[tuple[str, bool]]]  # 인자 → (결과, 실패 여부)


@dataclass(frozen=True)
class AgentTool:
    spec: llm.Tool
    run: Runner
    read_only: bool = True


def local_tool(func: Callable[..., str], *, read_only: bool = True) -> AgentTool:
    """파이썬 함수를 도구로. 설명은 타입 힌트와 docstring에서 만든다."""
    traced = tracing.traced_tool(func)

    async def run(args: dict[str, Any]) -> tuple[str, bool]:
        try:
            # 검색처럼 막히는 함수가 이벤트 루프를 붙잡지 않게 스레드에서 돌린다
            return await asyncio.to_thread(traced, **args), False
        except Exception as e:  # 잘못된 인자(TypeError)나 도구 안의 오류
            return f"도구 실행 실패: {type(e).__name__}: {e}", True

    return AgentTool(llm.Tool.from_function(func), run, read_only)


async def mcp_tools(client: Any, allow: Iterable[str] | None = None) -> list[AgentTool]:
    """연결된 MCP 서버의 도구들. allow를 주면 그 이름만 쓴다(허용 목록).

    client: mcp.Client (async with로 연결된 상태)
    """
    allowed = set(allow) if allow is not None else None
    listed = (await client.list_tools()).tools
    return [_mcp_tool(client, tool) for tool in listed if allowed is None or tool.name in allowed]


def _mcp_tool(client: Any, tool: Any) -> AgentTool:
    name = tool.name

    async def run(args: dict[str, Any]) -> tuple[str, bool]:
        with tracing.observe(name, as_type="tool", input=args, metadata={"via": "mcp"}) as obs:
            try:
                result = await client.call_tool(name, args)
            except Exception as e:  # 연결 끊김, 시간 초과 등
                obs.update(level="ERROR", status_message=str(e))
                return f"MCP 호출 실패: {type(e).__name__}: {e}", True
            text = "\n".join(getattr(c, "text", "") for c in result.content)
            obs.update(output=text, level="ERROR" if result.is_error else None)
            return text, bool(result.is_error)

    annotations = tool.annotations
    read_only = bool(annotations and annotations.read_only_hint)
    spec = llm.Tool(name, tool.description or "", tool.input_schema)
    return AgentTool(spec, run, read_only)


async def call(tools: dict[str, AgentTool], tool_call: dict[str, Any]) -> tuple[str, bool]:
    """도구 하나를 실행한다. 실패해도 멈추지 않고 실패 내용을 모델에 돌려준다 (고쳐 부르게)."""
    name = tool_call["name"]
    attributes = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.call.id": tool_call.get("id") or None,
    }
    # 인자와 결과는 스팬에 넣지 않는다(내용은 Langfuse 쪽에서 본다)
    with telemetry.span(f"execute_tool {name}", attributes) as current:
        tool = tools.get(name)
        if tool is None:
            telemetry.fail(current, "unknown_tool")
            return f"없는 도구입니다: {name}. 있는 도구: {', '.join(tools)}", True
        text, failed = await tool.run(tool_call["args"])
        if failed:
            telemetry.fail(current, "tool_error")
        return guardrails.clip(text, MAX_RESULT_CHARS), failed
