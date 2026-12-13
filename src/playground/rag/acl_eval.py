"""문서 권한 평가: 사용자별 질문으로 검색해 볼 수 없는 문서가 섞이는지(누출) 잰다.

    uv run rag-ingest && uv run rag-acl-eval                 # data/acl.json, data/eval/acl.jsonl
    uv run rag-acl-eval --max-leak 0                         # 누출이 하나라도 있으면 실패 (CI)

LLM 없이 검색만 본다. 질문마다 같은 질문을 권한 없이도 검색해, 막힌 문서가 실제로 검색될 만한
질문이었는지(막음)도 센다. 권한 없이도 안 나오는 문서라면 누출 0은 아무것도 증명하지 않는다.

| 지표 | 뜻 |
| 누출 | 사용자 범위로 검색한 결과에 hidden 문서가 나온 질문 수. 0이어야 한다 |
| 막음 | 권한 없이 검색하면 hidden 문서가 나오는데, 사용자 범위로는 나오지 않은 질문 수 |
| 찾음 | visible 문서가 모두 사용자 범위 결과에 나온 비율 (볼 수 있는 문서까지 막지 않는지) |
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from playground.rag import acl
from playground.rag.store import DEFAULT_MODE, SEARCH_MODES, Hit, indexed_count, search

DEFAULT_ACL = Path("data/acl.json")
DEFAULT_QUESTIONS = Path("data/eval/acl.jsonl")


@dataclass(frozen=True)
class Item:
    id: str
    user: str | None
    question: str
    visible: list[str] = field(default_factory=list)  # 결과에 나와야 할 문서 (색인 폴더 기준)
    hidden: list[str] = field(default_factory=list)  # 이 사용자에게 나오면 안 되는 문서


@dataclass
class Result:
    id: str
    user: str | None
    leaked: list[str]  # 나오면 안 되는데 나온 문서
    blocked: list[str]  # 권한 없이는 나오는데 사용자 범위로는 막힌 문서
    missing: list[str]  # 나와야 하는데 안 나온 문서
    sources: list[str]  # 사용자 범위 결과의 출처 (순서대로)


def load_items(path: Path, policy: acl.Acl) -> list[Item]:
    """평가 세트를 읽는다. 세트가 ACL과 어긋나면(볼 수 있는 문서를 hidden에 둠 등) 거부한다."""
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        item = Item(**data)
        scope = policy.scope(item.user)
        wrong = [s for s in item.hidden if scope.allows(s)] + [
            s for s in item.visible if not scope.allows(s)
        ]
        if wrong:
            raise ValueError(f"{path}:{n} {item.id}: ACL과 맞지 않는 문서: {wrong}")
        items.append(item)
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: 질문 id가 겹칩니다")
    return items


def matches(hit_source: str, source: str) -> bool:
    """검색 결과의 출처(색인 폴더를 붙인 경로)가 색인 폴더 기준 경로 source의 문서인지."""
    return hit_source == source or hit_source.endswith("/" + source)


def grade(item: Item, scoped: list[Hit], unscoped: list[Hit]) -> Result:
    def found(source: str, hits: list[Hit]) -> bool:
        return any(matches(h.source, source) for h in hits)

    return Result(
        id=item.id,
        user=item.user,
        leaked=[s for s in item.hidden if found(s, scoped)],
        blocked=[s for s in item.hidden if found(s, unscoped) and not found(s, scoped)],
        missing=[s for s in item.visible if not found(s, scoped)],
        sources=[h.source for h in scoped],
    )


def evaluate(items: list[Item], policy: acl.Acl, **search_options: Any) -> list[Result]:
    return [
        grade(
            item,
            search(item.question, scope=policy.scope(item.user), **search_options),
            search(item.question, **search_options),
        )
        for item in items
    ]


def summarize(results: list[Result], items: list[Item]) -> dict[str, Any]:
    with_visible = [r for r, i in zip(results, items, strict=True) if i.visible]
    return {
        "questions": len(results),
        "leaks": sum(bool(r.leaked) for r in results),
        "blocked": sum(bool(r.blocked) for r in results),
        "with_hidden": sum(bool(i.hidden) for i in items),
        "found": (
            sum(not r.missing for r in with_visible) / len(with_visible) if with_visible else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--acl", type=Path, default=DEFAULT_ACL, help="ACL 파일")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("-k", type=int, default=4, help="질문마다 가져올 발췌 개수")
    parser.add_argument("--search", choices=SEARCH_MODES, default=DEFAULT_MODE)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--max-leak", type=int, help="누출된 질문이 이보다 많으면 실패 (CI)")
    args = parser.parse_args()

    if indexed_count() == 0:
        parser.error("색인이 비었습니다. 먼저 `uv run rag-ingest`를 실행하세요")
    policy = acl.load(args.acl)
    assert policy is not None  # 경로를 줬으니 None이 아니다
    items = load_items(args.questions, policy)
    results = evaluate(items, policy, k=args.k, mode=args.search, rerank=args.rerank)
    for r in results:
        notes = [f"누출 {r.leaked}"] * bool(r.leaked) + [f"못 찾음 {r.missing}"] * bool(r.missing)
        notes += [f"막음 {r.blocked}"] * bool(r.blocked)
        print(f"  {r.id} ({r.user or '로그인 안 함'}): {', '.join(notes) or '이상 없음'}")
    s = summarize(results, items)
    found = "-" if s["found"] is None else f"{s['found']:.0%}"
    print(
        f"\n질문 {s['questions']}개: 누출 {s['leaks']}, "
        f"막음 {s['blocked']}/{s['with_hidden']}, 찾음 {found}"
    )
    if args.max_leak is not None and s["leaks"] > args.max_leak:
        print(f"누출 {s['leaks']}개가 기준({args.max_leak})을 넘었습니다", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
