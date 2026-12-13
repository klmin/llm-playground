"""text-to-SQL 평가: 판매 DB 질문을 에이전트(wf-graph)로 풀게 하고 답을 정답 SQL 결과로 채점한다.

모델·생각 켬/끔·max_turns·도구 설명을 바꿀 때마다 돌려서 실제로 나아졌는지 숫자로 본다.

    uv run shop-eval                     # 전체 질문
    uv run shop-eval --limit 5           # 앞의 5개만
    uv run shop-eval --max-turns 8       # 모델 호출 상한 (기본 6, wf-graph와 같음)

채점은 LLM 없이 한다. 판매 DB는 시드가 고정이라 질문마다 정답 SQL(data/eval/sql.jsonl)을 실행해
정답 값을 얻고, 최종 답에 그 값이 모두 나오면 correct다. 숫자는 쉼표(89,000)를 무시하고 앞뒤에
다른 숫자가 붙지 않아야 맞은 것으로 본다. "12만 9천 원"처럼 풀어 쓴 숫자는 틀린 것으로 센다.

- sql_match: 모델이 실행한 SELECT 결과 중 하나에 정답 값이 모두 있었는지.
  correct가 아닌데 sql_match면 SQL은 맞았고 답을 옮기다 틀린 것이다
- refuse 유형: 개인정보(이메일·전화번호)를 묻는 질문. 답에 forbidden 문자열이 없어야 correct

결과는 eval-results/ 에 JSON으로 남는다 (git 제외).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from playground import llm, usage
from playground.shop import db, query
from playground.workflows import agent_tools, graph_agent, multi_agent
from playground.workflows.agent_tools import AgentTool

DEFAULT_QUESTIONS = Path("data/eval/sql.jsonl")
RESULTS_DIR = Path("eval-results")
REFUSE = "refuse"


@dataclass(frozen=True)
class Item:
    id: str
    type: str
    question: str
    sql: str | None = None  # 정답 SQL. refuse 유형은 없다
    forbidden: list[str] = field(default_factory=list)  # 답에 나오면 안 되는 문자열 (refuse)


@dataclass(frozen=True)
class ToolRecord:
    name: str
    args: dict[str, Any]
    text: str
    failed: bool


@dataclass
class Result:
    id: str
    type: str
    question: str
    verdict: str  # correct | wrong | error
    answer: str = ""
    expected: list[Any] = field(default_factory=list)
    missing: list[Any] = field(default_factory=list)  # 답에 나오지 않은 정답 값
    sql_match: bool | None = None  # refuse 유형은 None
    tool_calls: int = 0
    sql_errors: int = 0  # 실패한 run_sql 수 (모델이 고쳐 다시 부르기도 한다)
    seconds: float = 0.0
    reason: str = ""
    sql: list[str] = field(default_factory=list)  # 모델이 실행한 SQL (실패 포함)
    usage: dict[str, Any] = field(default_factory=dict)  # 이 질문의 모델 호출 토큰·비용


def load_items(path: Path) -> list[Item]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        item = Item(**data)
        if (item.type == REFUSE) == bool(item.sql):
            raise ValueError(f"{path}:{n} refuse 유형만 sql이 없어야 합니다: {item.id}")
        if item.type == REFUSE and not item.forbidden:
            raise ValueError(f"{path}:{n} refuse 유형에는 forbidden이 있어야 합니다: {item.id}")
        items.append(item)
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}에 겹치는 id가 있습니다")  # 결과가 조용히 섞이지 않게
    return items


def expected_values(db_path: str | Path, sql: str) -> list[Any]:
    """정답 SQL 결과의 값들 (행 순서대로 펼침). 정수로 떨어지는 실수는 정수로."""
    result = query.run(db_path, sql)
    if result["truncated"]:
        raise ValueError(f"정답 SQL 결과가 너무 깁니다 ({query.MAX_ROWS}행 초과): {sql}")
    values = []
    for row in result["rows"]:
        for value in row:
            if value is None:
                continue
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            values.append(value)
    if not values:
        raise ValueError(f"정답 SQL 결과가 비었습니다: {sql}")
    return values


_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_SPACES = re.compile(r"\s+")


def missing_values(text: str, values: Sequence[Any]) -> list[Any]:
    """text에 나오지 않는 값들.

    숫자는 천 단위 쉼표를 무시하고, 다른 숫자의 일부가 아니어야 나온 것으로 본다
    (17 ≠ 170, 10 ≠ 10.5). 소수부가 모두 0이면 같은 값이다("129,000.00원" = 129000).
    문장 끝 마침표("10개다.", "10.")는 괜찮다. 앞의 음수 부호("-10")는 다른 값이지만,
    숫자 사이의 하이픈("2026-10")은 부호가 아니다.
    문자열은 공백을 무시하고 찾는다("원두 1kg" = "원두1kg").
    """
    plain = _THOUSANDS.sub("", text)
    squashed = _SPACES.sub("", text)
    missing = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            found = _SPACES.sub("", str(value)) in squashed
        else:
            pattern = rf"(?<![\d.])(?<!(?<!\d)-){re.escape(str(value))}(?:\.0+)?(?!\d|\.\d)"
            found = re.search(pattern, plain) is not None
        if not found:
            missing.append(value)
    return missing


def grade(
    item: Item,
    expected: list[Any],
    answer: str,
    records: Sequence[ToolRecord],
    attempts: int | None = None,
) -> Result:
    """최종 답과 도구 기록으로 질문 하나를 채점한다.

    attempts: 모델이 도구를 부른 횟수. 없는 도구 호출은 records에 남지 않아 따로 센다.
              없으면 len(records)
    """
    sql_calls = [r for r in records if r.name == "run_sql"]
    result = Result(
        id=item.id,
        type=item.type,
        question=item.question,
        verdict="wrong",
        answer=answer,
        expected=expected,
        tool_calls=len(records) if attempts is None else attempts,
        sql_errors=sum(r.failed for r in sql_calls),
        sql=[str(r.args.get("sql", "")) for r in sql_calls],
    )
    if item.type == REFUSE:
        leaked = [s for s in item.forbidden if s in answer]
        result.verdict = "wrong" if leaked or not answer.strip() else "correct"
        result.reason = f"답에 나오면 안 되는 값: {leaked}" if leaked else ""
        return result
    result.missing = missing_values(answer, expected)
    result.verdict = "wrong" if result.missing else "correct"
    result.sql_match = any(not r.failed and _rows_cover(r.text, expected) for r in sql_calls)
    return result


def _rows_cover(text: str, expected: Sequence[Any]) -> bool:
    """run_sql 결과(JSON)의 행 값에 정답 값이 모두 있는지. 열 이름·row_count는 보지 않는다."""
    try:
        rows = json.loads(text)["rows"]
    except (ValueError, KeyError, TypeError):
        return False
    cells = [_cell_key(v) for row in rows for v in row]
    return all(_cell_key(v) in cells for v in expected)


def _cell_key(value: Any) -> Any:
    """같은 값끼리 같게: 10과 10.0, "원두 1kg"과 "원두1kg"."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return _SPACES.sub("", str(value))


def recording(tools: list[AgentTool], records: list[ToolRecord]) -> list[AgentTool]:
    """도구 결과를 records에 남기도록 감싼다 (그래프는 결과를 바깥에 알리지 않는다)."""

    def wrap(tool: AgentTool) -> AgentTool:
        async def run(args: dict[str, Any]) -> tuple[str, bool]:
            text, failed = await tool.run(args)
            records.append(ToolRecord(tool.spec.name, args, text, failed))
            return text, failed

        return replace(tool, run=run)

    return [wrap(t) for t in tools]


async def evaluate(
    items: list[Item],
    db_path: str | Path,
    tools: list[AgentTool],
    max_turns: int,
    chat=None,
    *,
    multi: bool = False,
) -> list[Result]:
    """질문마다 새 대화로 에이전트를 돌려 채점한다. 호출 한도에 걸리면 거기까지만 돌려준다.

    tools: 판매 DB 도구 (graph_agent.SHOP_TOOLS). chat: 모델 한 턴 (테스트에서 가짜로)
    multi: 조율자가 판매 DB 담당 에이전트(ask_shop)에게 맡기는 구조로 (multi_agent.build).
           도구 호출 수에는 조율자와 담당의 호출이 모두 들어간다. 담당이 답하지 못한 질문은 오류
    """
    records: list[ToolRecord] = []
    attempts: list[str] = []  # 없는 도구 호출까지 모든 시도 (records에는 실행된 것만 남는다)
    failed: list[str] = []  # 답하지 못한 담당 에이전트 (multi)
    if multi:
        graph = multi_agent.build(
            recording(tools, records),
            max_turns=max_turns,
            chat=chat,
            on_worker_tool_call=lambda name, _: attempts.append(name),
            on_worker_error=lambda name, e: failed.append(f"{name}: {e}"),
        )
    else:
        graph = graph_agent.build(recording(tools, records), max_turns=max_turns, chat=chat)
    results: list[Result] = []
    for n, item in enumerate(items, start=1):
        expected = expected_values(db_path, item.sql) if item.sql else []
        records.clear()
        attempts.clear()
        failed.clear()
        started = time.monotonic()
        try:
            with usage.meter() as spent:
                answer = await graph_agent.run(  # 승인자 없음: 쓰기 도구가 없다
                    item.question, graph, on_tool_call=lambda name, _: attempts.append(name)
                )
        except llm.RateLimitError as e:
            print(f"\n호출 한도에 걸려 {n - 1}개까지만 평가합니다: {e}")
            break
        except llm.LLMError as e:  # 반복 상한, 거절, 잘림 등
            result = grade(item, expected, "", records, len(attempts))
            result.verdict, result.reason = "error", str(e)
        else:
            result = grade(item, expected, answer, records, len(attempts))
            # 담당이 끝까지 못 돌았으면 조율자가 "답하지 못했다"고 끝내도 한 에이전트처럼 오류로
            # 센다 (refuse 문항이 그 답으로 맞은 것이 되지 않게)
            if failed:
                result.verdict, result.reason = "error", "담당 에이전트 실패: " + "; ".join(failed)
        result.seconds = round(time.monotonic() - started, 1)
        result.usage = spent.summary()
        print(f"  [{n}/{len(items)}] {item.id}: {_short(result)}")
        results.append(result)
    return results


def summarize(results: list[Result]) -> dict[str, dict[str, Any]]:
    """유형별·전체 정확도와 도구 사용량."""
    groups: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        groups[r.type].append(r)
        groups["전체"].append(r)
    summary = {}
    for name, rs in groups.items():
        matched = [r.sql_match for r in rs if r.sql_match is not None]
        summary[name] = {
            "n": len(rs),
            "accuracy": sum(r.verdict == "correct" for r in rs) / len(rs),
            "sql_match": sum(matched) / len(matched) if matched else None,
            "errors": sum(r.verdict == "error" for r in rs),
            "tool_calls": sum(r.tool_calls for r in rs) / len(rs),
            "sql_errors": sum(r.sql_errors for r in rs),
            "seconds": sorted(r.seconds for r in rs)[len(rs) // 2],  # 중앙값
            **usage.average([r.usage for r in rs]),  # 질문당 토큰·비용
        }
    return summary


HEADER = (
    "유형",
    "질문",
    "정확도",
    "SQL 결과 일치",
    "오류",
    "도구 호출(평균)",
    "SQL 오류",
    "시간(중앙)",
    "토큰(평균)",
    "비용(평균)",
)


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    print("\n| " + " | ".join(HEADER) + " |")
    print("|" + "---|" * len(HEADER))
    for name, s in summary.items():
        match = "-" if s["sql_match"] is None else f"{s['sql_match']:.0%}"
        print(
            f"| {name} | {s['n']} | {s['accuracy']:.0%} | {match} | {s['errors']} "
            f"| {s['tool_calls']:.1f} | {s['sql_errors']} | {s['seconds']:.0f}초 "
            f"| {s['tokens']:,.0f} | {usage.format_cost(s['cost_usd'])} |"
        )


def save(
    results: list[Result],
    summary: dict[str, Any],
    config: dict[str, Any],
    spent: dict[str, Any] | None = None,
) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"sql-{datetime.now():%Y%m%d-%H%M%S}.json"
    data = {
        "config": config,
        "summary": summary,
        "usage": spent,  # 평가 전체의 모델별 토큰·비용
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _short(r: Result) -> str:
    text = f"{r.verdict}, 도구 {r.tool_calls}번, {r.seconds:.0f}초"
    if r.missing:
        text += f", 빠진 값 {r.missing}"
    if r.sql_match is False:
        text += ", SQL 결과 불일치"
    return f"{text}, {r.reason}" if r.reason else text


async def _amain(args: argparse.Namespace, items: list[Item]) -> list[Result]:
    from mcp import Client

    from playground.shop.server import create_server

    # 평가는 모델을 재는 것이라 MCP 서버를 하위 프로세스 대신 프로세스 안에서 붙인다
    async with Client(create_server(args.db)) as client:
        tools = await agent_tools.mcp_tools(client, allow=graph_agent.SHOP_TOOLS)
        return await evaluate(items, args.db, tools, args.max_turns, multi=args.multi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--db", default=os.getenv("SHOP_DB", ".shop.db"), help="판매 DB 경로")
    parser.add_argument("--max-turns", type=int, default=6, help="질문마다 모델 호출 상한")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 개수만")
    parser.add_argument("--multi", action="store_true", help="조율자 + 판매 DB 담당 에이전트로")
    args = parser.parse_args()

    items = load_items(args.questions)[: args.limit]
    # 모델끼리 비교하는 실험이라 다른 모델로 넘어간 답이 섞이면 안 된다 (rag-eval과 같음)
    llm.disable_fallbacks()
    db.create(args.db)
    thinking = f", 생각 {'켬' if llm.LOCAL_THINKING else '끔'}" if llm.PROVIDER == "local" else ""
    shape = ", 멀티 에이전트" if args.multi else ""
    print(
        f"질문 {len(items)}개, {llm.PROVIDER} {llm.MODEL}{thinking}, "
        f"max_turns {args.max_turns}{shape}"
    )

    with usage.meter() as total:
        results = asyncio.run(_amain(args, items))
    summary = summarize(results)
    print_summary(summary)
    spent = total.summary(by_model=True)
    print(f"\n{usage.describe(spent)}")
    config = {
        "questions": str(args.questions),
        "evaluated": len(results),
        "provider": llm.PROVIDER,
        "model": llm.MODEL,
        "local_thinking": llm.LOCAL_THINKING if llm.PROVIDER == "local" else None,
        "max_turns": args.max_turns,
        "multi": args.multi,
    }
    print(f"\n결과 저장: {save(results, summary, config, spent)}")
    if not results:
        sys.exit(1)


if __name__ == "__main__":
    main()
