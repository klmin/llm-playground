"""에이전트 답 평가: rag-eval의 질문을 문서 검색 에이전트(wf-graph)로 풀게 하고 채점한다.

rag-eval은 질문 그대로 한 번 검색하지만 에이전트는 검색어를 스스로 정하고 여러 번 찾는다.
리랭킹·모델·도구 설명을 바꿀 때 답이 나아지는지, 검색을 덜 하게 되는지를 숫자로 본다.

    uv run agent-eval                        # 전체 질문
    uv run agent-eval --rerank               # 리랭킹을 켜고 (RERANK는 보지 않는다)
    uv run agent-eval --type multi paraphrase   # 이 유형만 (호출 한도가 빠듯할 때)
    uv run agent-eval --max-turns 8          # 질문마다 모델 호출 상한 (기본 6, wf-graph와 같음)
    uv run agent-eval --questions data/eval/conversations.jsonl   # 이어 묻기, 문서에 없는 질문

질문마다 모델을 두세 번 넘게 부르므로 무료 등급(모델마다 하루 20회)으로는 끝까지 못 돈다.
답은 로컬 모델로, 채점은 묶어서 보내 호출이 적으니 Gemini로 나눈다:

    LLM_PROVIDER=local uv run agent-eval --judge-provider gemini

- 답 점수: rag-eval과 같은 채점. 반복 상한 등으로 답을 못 낸 질문(오류)은 0점으로 센다
- 첫 검색: 첫 검색 결과에 근거가 모두 있던 비율. 여러 주제를 묻는 질문은 주제마다 찾으니 낮다
- 근거: 모델이 읽은 검색 결과를 합쳤을 때 근거가 모두 있던 비율. 답 점수만 낮으면 읽고도 틀린 것이다

질문에 before(앞 질문들)가 있으면 같은 대화에서 실제로 먼저 묻고, 마지막 질문만 잰다. 앞에서 읽은
것도 모델에 다시 가므로 근거에는 넣고, 검색 수·시간·토큰은 마지막 질문의 것만 센다.

문서 권한(ACL_PATH)은 보지 않고 모든 문서에서 찾는다 (rag-eval과 같음).
결과는 eval-results/ 에 JSON으로 남는다 (git 제외). 문서를 바꿨으면 먼저 rag-ingest 한다.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from playground import llm, tracing, usage
from playground.rag import acl
from playground.rag import eval as rag_eval
from playground.rag.eval import SCORES, Item, evidence_rank
from playground.rag.rerank import model_name as rerank_model
from playground.rag.store import Hit, chunk_settings, indexed_count, search
from playground.workflows import agent, agent_tools, graph_agent

ERROR = "error"  # 반복 상한, 거절, 잘림으로 답을 못 냄


@dataclass(frozen=True)
class Search:
    query: str
    hits: list[Hit]  # 모델에 보인 만큼 (도구 결과 길이 제한에 잘린 글은 뺀다)
    seconds: float


@dataclass
class Result(rag_eval.Result):
    """evidence_rank는 첫 검색의 순위다."""

    found: bool = False  # 모델이 읽은 검색 결과를 합치면 근거가 다 있었는지
    queries: list[str] = field(default_factory=list)  # 실행한 검색 (못 읽은 것 포함)
    seconds: float = 0.0
    search_seconds: float = 0.0


def recording(searches: list[Search], rerank: bool) -> Callable[..., str]:
    """search_docs와 같은 도구. 검색 결과를 searches에 남기고 리랭킹을 직접 정한다."""

    @functools.wraps(agent.search_docs)  # 모델이 보는 이름·설명·인자가 그대로다
    def search_docs(query: str, k: int = 4) -> str:
        started = time.monotonic()
        hits = search(query, agent.clamp(k), rerank=rerank, files=acl.chosen_files())
        searches.append(Search(query, visible(hits), time.monotonic() - started))
        return agent.render(hits)

    return search_docs


def visible(hits: Sequence[Hit], limit: int = agent_tools.MAX_RESULT_CHARS) -> list[Hit]:
    """도구 결과를 limit자로 자른 뒤에도 모델에 보이는 발췌들 (걸친 것은 앞부분만)."""
    shown: list[Hit] = []
    for n, hit in enumerate(hits, start=1):
        # 여기까지 이어 붙인 글이 limit를 넘은 만큼 이 발췌의 끝이 잘린다
        over = max(0, len(agent.render(hits[:n])) - limit)
        if over >= len(hit.text):
            break
        shown.append(replace(hit, text=hit.text[: len(hit.text) - over]))
    return shown


def seen(searches: Sequence[Search]) -> list[Hit]:
    """여러 검색에서 모델이 본 청크들. 같은 청크는 가장 길게 보인 것만 남긴다.

    잘린 글은 늘 앞부분이라 가장 긴 것이 나머지를 담는다. 그대로 이으면 evidence_rank가
    나중에 잘려 나온 글로 앞서 본 글을 덮는다.
    """
    longest: dict[tuple[str, int], Hit] = {}
    for hit in (h for s in searches for h in s.hits):
        key = (hit.source, hit.index)
        if key not in longest or len(hit.text) > len(longest[key].text):
            longest[key] = hit
    return list(longest.values())


def evaluate(
    items: list[Item],
    *,
    rerank: bool = False,
    max_turns: int = 6,
    chat: graph_agent.Chat | None = None,
    session_id: str | None = None,
) -> list[Result]:
    """질문(과 그 앞 질문들)마다 새 대화로 에이전트를 돌린다 (채점은 rag_eval.grade_answers).

    모델을 쓸 수 없으면(호출 한도, 서버 오류) 거기서 멈추고 그때까지의 결과만 돌려준다.
    chat: 모델 한 턴 (테스트에서 가짜로)
    """
    results: list[Result] = []
    for n, item in enumerate(items, start=1):
        with tracing.trace(
            "agent-eval",
            input=item.asked,
            session_id=session_id,
            metadata={"question_id": item.id, "type": item.type, "rerank": rerank},
        ) as trace:
            try:
                result = _evaluate_one(item, rerank, max_turns, chat)
            except llm.ModelUnavailableError as e:
                print(f"\n모델을 쓸 수 없어 {n - 1}개까지만 평가합니다: {e}")
                break
            result.trace_id = tracing.current_trace_id()
            trace.update(
                output=result.answer,
                metadata={"found": result.found, "searches": len(result.queries)},
            )
        print(f"  [{n}/{len(items)}] {item.id}: {_short(item, result)}")
        results.append(result)
    return results


def _evaluate_one(
    item: Item, rerank: bool, max_turns: int, chat: graph_agent.Chat | None
) -> Result:
    searches: list[Search] = []
    read: list[Search] = []  # 모델에 전달된 검색. 상한에 걸리면 마지막 검색은 전달되지 않는다

    def reading(*args: Any, **kwargs: Any) -> llm.Turn:
        read[:] = searches  # 모델을 부를 때마다 그때까지의 도구 결과가 모두 간다
        return (chat or llm.chat)(*args, **kwargs)

    tool = agent_tools.local_tool(recording(searches, rerank))
    graph = graph_agent.build([tool], max_turns=max_turns, chat=reading)
    answer, verdict, reason = None, None, None
    ask = functools.partial(graph_agent.run, graph=graph, thread_id=item.id)
    earlier, started, spent = 0, time.monotonic(), usage.Meter()
    try:
        for question in item.before:
            asyncio.run(ask(question))
        earlier, started = len(searches), time.monotonic()
        with usage.meter() as spent:
            answer = asyncio.run(ask(item.question))
    except llm.ModelUnavailableError:
        raise
    except llm.LLMError as e:
        verdict, reason = ERROR, str(e)
    seconds = time.monotonic() - started
    hits = seen(read)
    searches, latest = searches[earlier:], read[earlier:]
    return Result(
        id=item.id,
        type=item.type,
        question=item.question,
        evidence_rank=evidence_rank(item.evidence, latest[0].hits) if latest else None,
        answer=answer,
        verdict=verdict,
        reason=reason,
        usage=spent.summary(),
        found=evidence_rank(item.evidence, hits) is not None,
        read=rag_eval.shown(hits),
        queries=[s.query for s in searches],
        seconds=round(seconds, 2),
        search_seconds=round(sum(s.seconds for s in searches), 2),
    )


def summarize(items: list[Item], results: list[Result]) -> dict[str, dict[str, Any]]:
    """유형별·전체 점수. 검색 점수는 근거가 있는 질문만, 답 점수는 채점됐거나 오류인 질문만 센다."""
    has_evidence = {i.id for i in items if i.evidence}
    groups: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        groups[r.type].append(r)
        groups["전체"].append(r)
    summary = {}
    for name, rs in groups.items():
        retrieval = [r for r in rs if r.id in has_evidence]
        scores = [SCORES.get(r.verdict, 0.0) for r in rs if r.verdict is not None]
        summary[name] = {
            "questions": len(rs),
            "answer_score": _mean(scores),
            "scored": len(scores),
            "errors": sum(r.verdict == ERROR for r in rs),
            "first_hit": _mean([r.evidence_rank is not None for r in retrieval]),
            "found": _mean([r.found for r in retrieval]),
            "searches": _mean([len(r.queries) for r in rs]),
            "seconds": statistics.median(r.seconds for r in rs),
            "search_seconds": statistics.median(r.search_seconds for r in rs),
            **usage.average([r.usage for r in rs]),  # 질문당 토큰·비용 (채점 빼고)
        }
    return summary


HEADER = (
    "유형",
    "질문",
    "답 점수",
    "오류",
    "첫 검색",
    "근거",
    "검색 수(평균)",
    "시간(중앙)",
    "검색 시간(중앙)",
    "토큰(평균)",
    "비용(평균)",
)


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    print("\n| " + " | ".join(HEADER) + " |")
    print("|" + "---|" * len(HEADER))
    for name in sorted(summary, key=lambda n: (n == "전체", n)):
        s = summary[name]
        print(
            f"| {name} | {s['questions']} | {_pct(s['answer_score'])} | {s['errors']} "
            f"| {_pct(s['first_hit'])} | {_pct(s['found'])} | {s['searches']:.1f} "
            f"| {s['seconds']:.1f}초 | {s['search_seconds']:.2f}초 "
            f"| {s['tokens']:,.0f} | {usage.format_cost(s['cost_usd'])} |"
        )


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _short(item: Item, r: Result) -> str:
    text = f"검색 {len(r.queries)}번, {r.seconds:.1f}초"
    if item.evidence:
        text += ", 근거 찾음" if r.found else ", 근거 못 찾음"
    return f"{text}, {r.reason}" if r.reason else text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=rag_eval.DEFAULT_QUESTIONS)
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="검색 후보를 cross-encoder로 다시 정렬 (RERANK는 보지 않는다)",
    )
    parser.add_argument("--max-turns", type=int, default=6, help="질문마다 모델 호출 상한")
    parser.add_argument("--type", nargs="+", dest="types", metavar="유형", help="이 유형만")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 개수만")
    rag_eval.add_judge_arguments(parser)
    args = parser.parse_args()

    items = rag_eval.load_items(args.questions)
    if unknown := set(args.types or ()) - {i.type for i in items}:
        parser.error(f"질문 세트에 없는 유형입니다: {', '.join(sorted(unknown))}")
    items = [i for i in items if not args.types or i.type in args.types][: args.limit]
    if not indexed_count():
        sys.exit("색인이 비어 있습니다. 먼저 rag-ingest를 실행하세요.")
    # 도구 안의 오류는 모델에 글로 돌아가 점수만 낮아진다. 임베딩·리랭킹 모델을 못 읽으면 여기서
    # 멈추고, 모델을 읽는 시간이 첫 질문에 들어가지 않게 미리 한 번 찾는다
    search("준비", 1, rerank=args.rerank)
    llm.disable_fallbacks()  # 모델끼리 비교하는 실험이라 다른 모델의 답이 섞이면 안 된다
    judge_provider = args.judge_provider
    judge_model = args.judge_model or llm.default_model(judge_provider)
    reranker = rerank_model() if args.rerank else None
    print(
        f"질문 {len(items)}개, 리랭킹 {reranker or '끔'}, max_turns {args.max_turns}, "
        f"답 {llm.PROVIDER} {llm.MODEL} / 채점 {judge_provider} {judge_model}"
    )

    session_id = f"agent-eval-{datetime.now():%Y%m%d-%H%M%S}"
    with usage.meter() as total:
        results = evaluate(
            items, rerank=args.rerank, max_turns=args.max_turns, session_id=session_id
        )
        rag_eval.grade_answers(items, results, judge_model, session_id, judge_provider)
    summary = summarize(items, results)
    print_summary(summary)
    spent = total.summary(by_model=True)
    print(f"\n{usage.describe(spent)}")
    config = {
        "questions": str(args.questions),
        "types": args.types,
        "evaluated": len(results),
        "provider": llm.PROVIDER,
        "model": llm.MODEL,
        "local_thinking": llm.LOCAL_THINKING if llm.PROVIDER == "local" else None,
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "max_turns": args.max_turns,
        "rerank_model": reranker,
        "chunking": chunk_settings(),
        "embedding_model": os.getenv("EMBEDDING_MODEL") or "chroma-default",
        "trace_session": session_id if tracing.client() else None,
    }
    print(f"\n결과 저장: {rag_eval.save(results, summary, config, spent, prefix='agent-')}")
    if not results:
        sys.exit(1)


if __name__ == "__main__":
    main()
