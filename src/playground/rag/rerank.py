"""리랭킹: 1차 검색이 가져온 후보를 질문과 함께 다시 읽혀 순위를 새로 매긴다.

벡터 검색은 질문과 청크를 따로 임베딩해 거리만 비교한다(bi-encoder). cross-encoder는
질문과 청크를 한 입력으로 같이 읽고 관련도를 매기므로 더 정확하지만 느리다. 그래서
1차 검색으로 후보를 좁힌 뒤(store.CANDIDATES개) 그 안에서만 다시 매긴다.

모델: .env의 RERANK_MODEL (기본 BAAI/bge-reranker-v2-m3). sentence-transformers가 필요하다
(uv sync --extra local-embed).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playground.rag.store import Hit

# 다국어 cross-encoder. 평가 세트에서 가장 나았다(docs/progress.md). 약 2.3GB라 처음엔 내려받는 데
# 시간이 걸린다. 가볍게 쓰려면 RERANK_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (약 470MB)
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"

# (질문, 청크 텍스트들) → 청크마다 관련도 점수. 클수록 관련 있다
Scorer = Callable[[str, list[str]], Sequence[float]]


def rerank(query: str, hits: Sequence[Hit], k: int, scorer: Scorer | None = None) -> list[Hit]:
    """hits를 scorer 점수 순으로 다시 정렬해 앞의 k개를 돌려준다.

    점수가 같으면 1차 검색 순서를 유지한다. 돌려주는 Hit의 score는 리랭킹 점수로 바뀐다.
    """
    if not hits or k <= 0:
        return []
    scores = list((scorer or cross_encoder_scores)(query, [h.text for h in hits]))
    if len(scores) != len(hits):
        raise ValueError(f"리랭킹 점수 개수({len(scores)})가 후보 수({len(hits)})와 다릅니다")
    order = sorted(range(len(hits)), key=lambda i: -scores[i])  # sorted는 안정 정렬
    return [replace(hits[i], score=float(scores[i])) for i in order[:k]]


def model_name() -> str:
    return os.getenv("RERANK_MODEL") or DEFAULT_MODEL


def cross_encoder_scores(query: str, texts: list[str]) -> list[float]:
    model = _model(model_name())
    return [float(s) for s in model.predict([(query, t) for t in texts])]


@cache
def _model(name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise RuntimeError(
            "리랭킹에는 sentence-transformers가 필요합니다: uv sync --extra local-embed"
        ) from e
    return CrossEncoder(name)
