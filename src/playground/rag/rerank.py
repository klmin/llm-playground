"""리랭킹: 1차 검색이 가져온 후보를 질문과 함께 다시 읽혀 순위를 새로 매긴다.

벡터 검색은 질문과 청크를 따로 임베딩해 거리만 비교한다(bi-encoder). cross-encoder는
질문과 청크를 한 입력으로 같이 읽고 관련도를 매기므로 더 정확하지만 느리다. 그래서
1차 검색으로 후보를 좁힌 뒤(store.CANDIDATES개) 그 안에서만 다시 매긴다. 시간은 읽는 길이에
비례하므로 청크 전체 대신 제목과 질문에 가까운 구절만 읽힌다(store._excerpts).

기본으로 켠다 (rag-ask와 에이전트에 함께 적용). 끄기: .env의 RERANK=0, 한 번만이면 rag-ask
--no-rerank. 따로 켜라고 하지 않았는데 모델을 받지 못하면 리랭킹 없이 찾는다(ready).
모델: .env의 RERANK_MODEL. "저장소:파일.onnx"면 onnxruntime으로 돌리고(기본, 추가 설치 없음),
저장소 이름만 쓰면 sentence-transformers로 돌린다(uv sync --extra local-embed).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playground.rag.store import Hit

log = logging.getLogger(__name__)

# BAAI/bge-reranker-v2-m3을 int8로 양자화한 것 (약 570MB). 원본과 점수가 비슷하면서 CPU에서
# 몇 배 빠르다(docs/progress.md 「리랭킹 빠르게 하기」). 원본은 RERANK_MODEL=BAAI/bge-reranker-v2-m3
DEFAULT_MODEL = "onnx-community/bge-reranker-v2-m3-ONNX:onnx/model_int8.onnx"
MAX_TOKENS = 512
BATCH_SIZE = 8
RETRY_SECONDS = 300  # 모델을 읽지 못하면 이만큼 뒤에 다시 해 본다. 검색마다 기다리지 않게
_loading = threading.Lock()
_failed: dict[str, float] = {}  # 모델 이름 → 읽지 못한 시각
_loaded: set[str] = set()

# (질문, 청크 텍스트들) → 청크마다 관련도 점수. 클수록 관련 있다
Scorer = Callable[[str, list[str]], Sequence[float]]


def rerank(
    query: str,
    hits: Sequence[Hit],
    k: int,
    scorer: Scorer | None = None,
    texts: Sequence[str] | None = None,
) -> list[Hit]:
    """hits를 scorer 점수 순으로 다시 정렬해 앞의 k개를 돌려준다.

    texts: hits마다 모델에 읽힐 글. 없으면 청크 전체를 읽힌다.
    점수가 같으면 1차 검색 순서를 유지한다. 돌려주는 Hit의 score는 리랭킹 점수로 바뀐다.
    """
    if not hits or k <= 0:
        return []
    scores = list((scorer or cross_encoder_scores)(query, list(texts or [h.text for h in hits])))
    if len(scores) != len(hits):
        raise ValueError(f"리랭킹 점수 개수({len(scores)})가 후보 수({len(hits)})와 다릅니다")
    order = sorted(range(len(hits)), key=lambda i: -scores[i])  # sorted는 안정 정렬
    return [replace(hits[i], score=float(scores[i])) for i in order[:k]]


def enabled() -> bool:
    """검색할 때 따로 정하지 않으면 리랭킹할지 (RERANK)"""
    return os.getenv("RERANK", "").strip().lower() not in ("0", "false", "no", "off")


def ready() -> bool:
    """모델을 쓸 수 있는지. 처음이면 받아서 읽는다(약 570MB).

    받지 못하거나 다른 스레드가 읽는 중이면 기다리게 하지 않고 False. 부르는 쪽이 리랭킹 없이 찾는다
    """
    name = model_name()
    if name in _loaded:
        return True
    if time.monotonic() - _failed.get(name, -math.inf) < RETRY_SECONDS:
        return False
    if not _loading.acquire(blocking=False):
        return False
    try:
        _scorer(name)
        _loaded.add(name)
        return True
    except Exception as e:
        _failed[name] = time.monotonic()
        log.warning(
            "리랭킹 모델을 읽지 못해 리랭킹 없이 찾습니다 (%s). 쓰지 않으려면 RERANK=0",
            type(e).__name__,
        )
        return False
    finally:
        _loading.release()


def warm_up() -> None:
    """서버가 뜰 때 뒤에서 미리 읽는다. 첫 질문이 내려받기를 기다리지 않게 한다"""
    if enabled():
        threading.Thread(target=ready, name="rerank-warm-up", daemon=True).start()


def model_name() -> str:
    return os.getenv("RERANK_MODEL") or DEFAULT_MODEL


def cross_encoder_scores(query: str, texts: list[str]) -> list[float]:
    # 요청이 동시에 오면 처음에 모델(1GB 남짓)을 여러 번 읽을 수 있어 하나씩 들어가게 한다
    with _loading:
        scorer = _scorer(model_name())
    return scorer(query, texts)


@cache
def _scorer(name: str) -> Scorer:
    repo, _, file = name.partition(":")
    return _onnx_scorer(repo, file) if file else _torch_scorer(repo)


def _onnx_scorer(repo: str, file: str) -> Scorer:
    import numpy as np
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    pad = "<pad>"  # XLM-RoBERTa 계열. 채운 자리는 attention_mask가 0이라 점수에 들어가지 않는다
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad) or 0, pad_token=pad)
    session = onnxruntime.InferenceSession(
        hf_hub_download(repo, file), providers=["CPUExecutionProvider"]
    )

    def score(query: str, texts: list[str]) -> list[float]:
        scores = [0.0] * len(texts)
        # 길이가 비슷한 것끼리 묶어 채우는 자리를 줄인다
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for at in range(0, len(order), BATCH_SIZE):
            batch = order[at : at + BATCH_SIZE]
            encoded = tokenizer.encode_batch([(query, texts[i]) for i in batch])
            [logits] = session.run(
                None,
                {
                    "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                },
            )
            for i, logit in zip(batch, logits[:, 0], strict=True):
                scores[i] = 1 / (1 + math.exp(-float(logit)))  # sentence-transformers와 같은 0~1
        return scores

    return score


def _torch_scorer(repo: str) -> Scorer:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise RuntimeError(
            f"{repo}로 리랭킹하려면 sentence-transformers가 필요합니다: uv sync --extra local-embed"
        ) from e
    model = CrossEncoder(repo)
    return lambda query, texts: [float(s) for s in model.predict([(query, t) for t in texts])]
