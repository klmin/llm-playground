"""LangGraph로 만든 도구 호출 에이전트. wf-agent와 같은 일을 하지만 루프를 그래프가 쥔다.

wf-agent는 SDK(tool_runner, 자동 함수 호출)가 "모델 → 도구 → 모델" 루프를 대신 돌아서
중간에 끼어들 곳이 없다. 여기서는 그 루프를 노드와 엣지로 직접 그린다.

    START → model ─(도구 호출 있음)→ tools → model → ... ─(답)→ END

노드마다 상태(대화 기록, 턴 수)가 남아서 다음 단계(사람 승인, MCP 도구, 가드레일)를
노드나 엣지 하나로 끼워 넣을 수 있다. 모델 호출은 playground.llm.chat을 거친다.

    uv run wf-graph "연차랑 병가 규정을 비교해줘"
"""

from __future__ import annotations

import argparse
import operator
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from playground import llm, tracing
from playground.workflows.agent import SYSTEM, search_docs

Chat = Callable[..., llm.Turn]


class State(TypedDict):
    # 노드가 돌려준 메시지를 덮어쓰지 않고 뒤에 붙인다 (operator.add)
    messages: Annotated[list[dict[str, Any]], operator.add]
    pending: list[llm.ToolCall]  # 모델이 방금 요청한 도구 호출. 비면 답이 나온 것
    turns: int  # 모델을 부른 횟수
    answer: str


def build(
    tools: list[Callable[..., str]],
    *,
    system: str = SYSTEM,
    max_turns: int = 6,
    chat: Chat | None = None,
) -> Any:
    """에이전트 그래프를 만든다.

    max_turns: 모델 호출 상한. 넘기면 LLMError.
               없으면 모델이 도구를 계속 부를 때 비용이 끝없이 는다.
    chat: 모델 한 턴 (테스트에서 가짜로 바꾼다). 기본 llm.chat
    """
    chat = chat or llm.chat
    specs = [llm.Tool.from_function(f) for f in tools]
    by_name = {f.__name__: tracing.traced_tool(f) for f in tools}

    def model(state: State) -> dict[str, Any]:
        if state["turns"] >= max_turns:
            raise llm.LLMError(f"반복 상한({max_turns}회)까지 도구만 부르다 끝났습니다")
        turn = chat(state["messages"], system=system, tools=specs)
        return {
            "messages": [turn.message],
            "pending": turn.tool_calls,
            "turns": state["turns"] + 1,
            "answer": turn.text,
        }

    def run_tools(state: State) -> dict[str, Any]:
        results = [_run(by_name, call) for call in state["pending"]]
        return {"messages": [llm.tool_results_message(results)], "pending": []}

    def after_model(state: State) -> str:
        return "tools" if state["pending"] else END

    graph = StateGraph(State)
    graph.add_node("model", model)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model, ["tools", END])
    graph.add_edge("tools", "model")
    # LangGraph의 자체 상한(recursion_limit, 기본 25단계)에 먼저 걸리지 않게 max_turns에 맞춘다.
    # 모델·도구가 번갈아 max_turns번씩 + 상한을 알리는 마지막 model 노드
    return graph.compile().with_config(recursion_limit=2 * max_turns + 2)


def _run(
    by_name: dict[str, Callable[..., str]], call: llm.ToolCall
) -> tuple[llm.ToolCall, str, bool]:
    """도구 하나를 실행한다. 실패해도 멈추지 않고 실패 내용을 모델에 돌려준다 (고쳐 부르게)."""
    func = by_name.get(call.name)
    if func is None:
        return call, f"없는 도구입니다: {call.name}. 있는 도구: {', '.join(by_name)}", True
    try:
        return call, func(**call.args), False
    except Exception as e:  # 잘못된 인자(TypeError)나 도구 안의 오류
        return call, f"도구 실행 실패: {type(e).__name__}: {e}", True


def initial_state(question: str) -> State:
    return {"messages": [llm.user_message(question)], "pending": [], "turns": 0, "answer": ""}


def run(question: str, graph: Any = None, on_tool_call: llm.ToolCallback | None = None) -> str:
    """질문 하나를 끝까지 돌려 최종 답을 돌려준다. on_tool_call: 도구 호출마다 (이름, 인자)."""
    graph = graph or build([search_docs])
    answer = ""
    # stream은 노드가 끝날 때마다 그 노드가 바꾼 값을 준다. 도구 호출을 바로 보여 줄 수 있다
    for update in graph.stream(initial_state(question), stream_mode="updates"):
        for node, changes in update.items():
            if node != "model":
                continue
            answer = changes["answer"]
            for call in changes["pending"]:
                if on_tool_call:
                    on_tool_call(call.name, call.args)
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--max-turns", type=int, default=6, help="모델 호출 상한")
    args = parser.parse_args()

    graph = build([search_docs], max_turns=args.max_turns)
    with tracing.trace("wf-graph", input=args.question) as trace:
        text = run(args.question, graph, lambda name, a: print(f"  -> {name}({a})"))
        trace.update(output=text)
    print(text)


if __name__ == "__main__":
    main()
