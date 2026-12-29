"""승인 규정 추출 평가: 사람이 만든 정답과 값을 바로 견준다. 채점에 LLM을 쓰지 않는다.

    uv run extract-eval                                  # data/docs의 문서 30개
    uv run extract-eval --id purchasing-sample.md        # 이 문서만

한 번 돌려 두 가지를 잰다.

- 처음 답: JSON Schema로 형식만 맞춘 답
- 확인한 답: 원문과 맞는지 코드로 확인하고, 틀린 항목을 한 번 다시 물은 답 (extract.py)

정답(data/eval/extract.jsonl)의 문장이 항목의 quote와 겹치면 같은 규정으로 본다.

- 찾음: 정답 가운데 찾은 비율. 문서를 읽다 실패하면(오류) 그 문서의 정답은 모두 못 찾은 것이다
- 다 맞음: 정답 가운데 찾았고 승인자, 금액, 기한까지 맞은 비율
- 틀린 항목: 정답에 없는 항목의 개수. 규정이 아니거나, 지어냈거나, 같은 규정을 두 번 뽑은 것
- 보는 사람에 따라 달라지는 문장(optional)은 찾아도 못 찾아도 세지 않는다
"""

from __future__ import annotations

import argparse
import contextvars
import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from playground import llm, tracing, usage
from playground.rag import eval as rag_eval
from playground.rag import readers
from playground.workflows import extract, summarize

DEFAULT_ANSWERS = Path("data/eval/extract.jsonl")
DOCS = Path("data/docs")
FIELDS = {"approvers": "승인자", "amount": "금액", "deadline": "기한"}
STAGES = {"raw": "처음 답", "checked": "확인한 답"}


@dataclass(frozen=True)
class Rule:
    """정답 하나."""

    quote: str
    approvers: list[str]
    amount_from: int | None = None  # 원
    amount_to: int | None = None
    deadline: str | None = None
    also: list[str] = field(default_factory=list)  # 승인자로 넣어도 틀렸다고 하지 않는 이름
    skip: list[str] = field(default_factory=list)  # 채점하지 않는 값 (FIELDS)
    optional: bool = False


@dataclass(frozen=True)
class Item:
    source: str
    approvals: list[Rule]


@dataclass
class Score:
    """문서 하나의 점수. 못 찾은 것과 틀린 것을 읽어 볼 수 있게 남긴다."""

    total: int
    missed: list[str] = field(default_factory=list)
    extra: list[dict[str, Any]] = field(default_factory=list)
    wrong: list[dict[str, Any]] = field(default_factory=list)  # 찾았지만 값이 틀린 것


@dataclass
class Result:
    source: str
    raw: Score
    checked: Score
    rejected: int = 0
    answers: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # 채점한 답 그대로
    error: str | None = None
    seconds: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)


def load_items(path: Path) -> list[Item]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [Item(r["source"], [Rule(**a) for a in r["approvals"]]) for r in rows]


def score(rules: Sequence[Rule], found: Sequence[dict[str, Any]]) -> Score:
    """문장이 겹치는 항목과 정답을 하나씩 짝짓는다.

    값이 잘 맞고 겹치는 정답이 적은 짝부터 정해, 답을 적은 순서가 점수를 바꾸지 않게 한다.
    """
    result = Score(total=sum(not r.optional for r in rules))
    near = [[n for n, r in enumerate(rules) if _same_sentence(r, item)] for item in found]
    pairs = sorted(
        (rules[n].optional, len(_wrong_fields(rules[n], found[i])), len(near[i]), n, i)
        for i in range(len(found))
        for n in near[i]
    )
    matched: dict[int, int] = {}  # 항목 → 정답
    for *_, n, i in pairs:
        if i not in matched and n not in matched.values():
            matched[i] = n
    for i, item in enumerate(found):
        if i not in matched:
            if not any(rules[n].optional for n in near[i]):
                result.extra.append(item)
        elif not (rule := rules[matched[i]]).optional and (fields := _wrong_fields(rule, item)):
            result.wrong.append({"fields": fields, "item": item})
    result.missed = [
        r.quote for n, r in enumerate(rules) if not r.optional and n not in matched.values()
    ]
    return result


def _same_sentence(rule: Rule, item: dict[str, Any]) -> bool:
    return extract.overlaps({"quote": rule.quote}, item)


def _wrong_fields(rule: Rule, item: dict[str, Any]) -> list[str]:
    given = item.get("approvers")  # 처음 답은 형식이 틀릴 수도 있다
    names = {_person(str(n)) for n in (given if isinstance(given, list) else [given])}
    needed = {_person(n) for n in rule.approvers}
    ok = {
        "approvers": needed <= names <= needed | {_person(n) for n in rule.also},
        "amount": _read(extract.won, item, "amount_from") == rule.amount_from
        and _read(extract.won, item, "amount_to") == rule.amount_to,
        "deadline": _read(extract.days, item, "deadline") == rule.deadline,
    }
    return [name for name in FIELDS if not ok[name] and name not in rule.skip]


def _person(name: str) -> str:
    """견줄 이름. "담당 팀장"은 팀장이지만 "부팀장"은 아니다."""
    return extract.squeeze(re.sub(r"^\s*(담당|해당|소속)\s+", "", name))


def _read(
    parse: Callable[[str], int | str | None], item: dict[str, Any], name: str
) -> int | str | None:
    """적힌 글을 숫자로. 숫자로 읽히지 않는 글은 그대로 두어 정답(None)과 같아지지 않게 한다."""
    value = item.get(name)
    return None if value is None else parse(str(value)) or str(value)


def evaluate(item: Item) -> Result:
    """문서 하나를 뽑고 채점한다. 모델을 쓸 수 없는 오류는 그대로 던진다."""
    nothing = score(item.approvals, [])
    result = Result(item.source, nothing, nothing)
    started = time.monotonic()
    with tracing.trace("extract-eval", input=item.source), usage.meter() as spent:
        try:
            found = extract.extract(summarize.read(DOCS / item.source))
        except (llm.ModelUnavailableError, llm.BillingError):
            raise
        except (llm.LLMError, readers.Unreadable, OSError) as e:
            result.error = str(e)
        else:
            checked = [a.model_dump() for a in found.approvals]
            result.answers = {"raw": found.raw, "checked": checked}
            result.raw = score(item.approvals, found.raw)
            result.checked = score(item.approvals, checked)
            result.rejected = len(found.rejected)
    result.seconds = round(time.monotonic() - started, 1)
    result.usage = spent.summary()
    return result


def summarize_results(results: Sequence[Result]) -> dict[str, dict[str, Any]]:
    summary = {}
    for stage in STAGES:
        scores: list[Score] = [getattr(r, stage) for r in results]
        total = sum(s.total for s in scores)
        found = total - sum(len(s.missed) for s in scores)
        wrong = [w["fields"] for s in scores for w in s.wrong]
        summary[stage] = {
            "total": total,
            "found": found,
            "correct": found - len(wrong),
            "extra": sum(len(s.extra) for s in scores),
            "wrong_fields": {f: sum(f in w for w in wrong) for f in FIELDS},
        }
    return summary


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    header = ("", "찾음", "다 맞음", "틀린 항목", *(f"{f} 틀림" for f in FIELDS.values()))
    print("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for stage, s in summary.items():
        cells = (
            STAGES[stage],
            f"{s['found']}/{s['total']}",
            f"{s['correct']}/{s['total']}",
            s["extra"],
            *s["wrong_fields"].values(),
        )
        print("| " + " | ".join(map(str, cells)) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    parser.add_argument("--id", nargs="+", help="이 문서만")
    parser.add_argument("--workers", type=int, default=4, help="동시에 읽는 문서 수")
    args = parser.parse_args()

    items = load_items(args.answers)
    if unknown := set(args.id or ()) - {i.source for i in items}:
        parser.error(f"없는 문서입니다: {', '.join(sorted(unknown))}")
    items = [i for i in items if not args.id or i.source in args.id]
    llm.disable_fallbacks()  # 다른 모델의 답이 섞이면 비교할 수 없다
    print(f"문서 {len(items)}개, {llm.PROVIDER} {llm.MODEL}")

    results = []
    with usage.meter() as total, ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(contextvars.copy_context().run, evaluate, i) for i in items]
        for job in jobs:
            try:
                r = job.result()
            except (llm.ModelUnavailableError, llm.BillingError) as e:
                print(f"\n모델을 쓸 수 없어 {len(results)}개까지만 평가합니다: {e}")
                pool.shutdown(cancel_futures=True)
                break
            c = r.checked
            print(
                f"  {r.source}: 정답 {c.total}, 못 찾음 {len(c.missed)}, 값 틀림 {len(c.wrong)}, "
                f"틀린 항목 {len(c.extra)}, 확인 못 함 {r.rejected}, {r.seconds}초 {r.error or ''}",
                flush=True,
            )
            results.append(r)
    if not results:
        sys.exit(1)
    summary = summarize_results(results)
    print_summary(summary)
    print(
        f"\n확인하지 못한 항목 {sum(r.rejected for r in results)}개, "
        f"오류 {sum(r.error is not None for r in results)}개"
    )
    spent = total.summary(by_model=True)
    print(usage.describe(spent))
    config = {
        "answers": str(args.answers),
        "provider": llm.PROVIDER,
        "model": llm.MODEL,
        "at": f"{datetime.now():%Y-%m-%d %H:%M}",
    }
    print(f"\n결과 저장: {rag_eval.save(results, summary, config, spent, prefix='extract-')}")


if __name__ == "__main__":
    main()
