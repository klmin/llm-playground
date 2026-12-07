"""라우팅 체인: 요청을 먼저 분류하고, 분류에 따라 다른 처리로 보낸다.

흐름은 코드가 정하고 모델은 각 단계만 맡는다. 단계가 예측 가능할 때는 에이전트보다 이쪽이
싸고 디버깅하기 쉽다.

    uv run wf-chain "연차는 며칠이야?"
    uv run wf-chain "회의록: ... 이거 할 일만 뽑아줘"
"""

from __future__ import annotations

import argparse

from playground import tracing
from playground.llm import ask, ask_json
from playground.rag.ask import answer, format_sources

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["question", "summary", "todo"]},
        "reason": {"type": "string"},
    },
    "required": ["category", "reason"],
    "additionalProperties": False,
}

ROUTE_PROMPT = """다음 요청을 하나로 분류해라.
- question: 내 문서에서 답을 찾아야 하는 질문
- summary: 함께 준 글을 요약해 달라는 요청
- todo: 함께 준 글에서 할 일을 뽑아 달라는 요청

<request>
{text}
</request>"""

SUMMARY_PROMPT = """아래 글을 핵심만 3줄 이내로 요약해라.

<text>
{text}
</text>"""

TODO_PROMPT = """아래 글에서 할 일만 뽑아 "- [ ] 할 일 (담당자, 기한)" 형식의 목록으로 써라.
담당자나 기한이 없으면 생략한다. 할 일이 없으면 "할 일 없음"이라고 쓴다.

<text>
{text}
</text>"""


def route(text: str) -> dict[str, str]:
    # 분류는 쉬운 일이라 effort를 낮춰 빠르고 싸게 한다
    return ask_json(ROUTE_PROMPT.format(text=text), ROUTE_SCHEMA, effort="low")


def run(text: str) -> tuple[dict[str, str], str]:
    decision = route(text)
    match decision["category"]:
        case "question":
            # 답 속 인용 번호 [n]과 출처의 짝이 끊기지 않게 출처 목록을 붙인다
            result, hits = answer(text)
            if hits:
                result = f"{result}\n\n{format_sources(hits)}"
        case "summary":
            result = ask(SUMMARY_PROMPT.format(text=text))
        case "todo":
            result = ask(TODO_PROMPT.format(text=text))
        case other:
            raise ValueError(f"알 수 없는 분류: {other}")
    return decision, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text")
    args = parser.parse_args()

    with tracing.trace("wf-chain", input=args.text) as trace:
        decision, result = run(args.text)
        trace.update(output=result, metadata={"category": decision["category"]})
    print(f"[분류] {decision['category']} - {decision['reason']}\n")
    print(result)


if __name__ == "__main__":
    main()
