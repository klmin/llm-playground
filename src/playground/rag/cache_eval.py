"""답 캐시 평가: 비슷한 질문 재사용(ANSWER_CACHE_THRESHOLD < 1)을 켜도 되는지 질문 쌍으로 잰다.

    uv run rag-ingest && uv run rag-cache-eval               # data/eval/cache.jsonl
    uv run rag-cache-eval --max-false 0                      # 잘못 다시 쓴 쌍이 있으면 실패 (CI)

LLM 없이 검색과 임베딩만 본다. 쌍마다 두 질문을 검색해 근거(발췌 집합)가 같은지, 질문 임베딩이
얼마나 가까운지 재고, 기준값마다 캐시가 두 번째 질문에 첫 질문의 답을 썼을지 센다.

| 지표 | 뜻 |
| 잘못 씀 | same=false(묻는 것이 다른) 쌍에 답을 다시 쓴 수. 틀린 답을 내므로 0이어야 한다 |
| 다시 씀 | same=true(같은 것을 다르게 물은) 쌍에 답을 다시 쓴 비율. 아낀 호출 |
| 근거 같음 | same=true 쌍 중 근거가 같은 비율. 기준값을 낮춰도 이보다 많이 다시 쓸 수 없다 |
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from playground.rag import cache
from playground.rag.store import DEFAULT_MODE, SEARCH_MODES, embed, indexed_count, search

DEFAULT_PAIRS = Path("data/eval/cache.jsonl")
THRESHOLDS = (0.8, 0.85, 0.88, 0.9, 0.92, 0.95, 0.98, 1.0)


@dataclass(frozen=True)
class Pair:
    id: str
    same: bool  # 같은 것을 묻는가 (답을 다시 써도 되는가)
    first: str
    second: str


@dataclass(frozen=True)
class Measured:
    id: str
    same: bool
    same_evidence: bool
    same_question: bool  # normalize하면 같은 질문
    similarity: float

    def reused(self, threshold: float) -> bool:
        """캐시가 second에 first의 답을 썼을까 (cache.AnswerCache.get과 같은 조건)"""
        close = self.same_question or (threshold < 1 and self.similarity >= threshold)
        return self.same_evidence and close


def load_pairs(path: Path) -> list[Pair]:
    pairs = [
        Pair(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [p.id for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: 쌍 id가 겹칩니다")
    if not any(p.same for p in pairs) or all(p.same for p in pairs):
        raise ValueError(f"{path}: same=true와 false 쌍이 모두 있어야 합니다")
    return pairs


def summarize(measured: list[Measured], threshold: float) -> dict:
    same = [m for m in measured if m.same]
    diff = [m for m in measured if not m.same]
    return {
        "threshold": threshold,
        "false_reuse": sum(m.reused(threshold) for m in diff),
        "diff": len(diff),
        "reused": sum(m.reused(threshold) for m in same),
        "same": len(same),
        "same_evidence": sum(m.same_evidence for m in same),
    }


def measure(pairs: list[Pair], k: int, mode: str, rerank: bool) -> list[Measured]:
    out = []
    for pair in pairs:
        first, second = (search(q, k, mode, rerank=rerank) for q in (pair.first, pair.second))
        a, b = embed([pair.first, pair.second])
        out.append(
            Measured(
                pair.id,
                pair.same,
                {h.id for h in first} == {h.id for h in second} and bool(first),
                cache.normalize(pair.first) == cache.normalize(pair.second),
                round(cache.cosine(a, b), 4),
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--search", choices=SEARCH_MODES, default=DEFAULT_MODE)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--threshold", type=float, default=cache.THRESHOLD, help="잴 기준값")
    parser.add_argument("--max-false", type=int, help="잘못 씀이 이보다 많으면 실패 (CI)")
    args = parser.parse_args()
    if indexed_count() == 0:
        parser.error("색인이 비어 있습니다. 먼저 uv run rag-ingest")

    measured = measure(load_pairs(args.pairs), args.k, args.search, args.rerank)
    for m in measured:
        kind = "같은 질문" if m.same else "다른 질문"
        evidence = "근거 같음" if m.same_evidence else "근거 다름"
        print(f"{m.id:8} {kind}  {evidence}  유사도 {m.similarity:.3f}")
    print()
    for threshold in sorted({*THRESHOLDS, args.threshold}):
        s = summarize(measured, threshold)
        mark = " ←" if threshold == args.threshold else ""
        print(
            f"기준 {threshold:.2f}: 잘못 씀 {s['false_reuse']}/{s['diff']}, "
            f"다시 씀 {s['reused']}/{s['same']} (근거 같음 {s['same_evidence']}){mark}"
        )
    chosen = summarize(measured, args.threshold)
    if args.max_false is not None and chosen["false_reuse"] > args.max_false:
        sys.exit(f"잘못 씀 {chosen['false_reuse']}개가 허용치 {args.max_false}를 넘었습니다")


if __name__ == "__main__":
    main()
