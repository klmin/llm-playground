"""답 캐시: 같은 근거로 같은(또는 아주 가까운) 질문에 답한 적이 있으면 모델을 다시 부르지 않는다.

    ANSWER_CACHE=.answer-cache.db uv run rag-ask "연차 며칠이야?"   # 켜기 (--no-cache로 끔)
    uv run rag-cache-eval                                            # 비슷한 질문 재사용 기준 재기

캐시 key는 질문이 아니라 근거다: 모델·시스템 프롬프트·검색된 발췌(청크 id, 출처, 내용)의 해시.
같은 key 안에서 질문이 같으면(공백·대소문자·끝 문장부호를 빼고) 저장한 답을 쓴다.

- 권한: 검색은 이미 사용자의 범위(acl.Scope) 안에서 하므로, 근거가 같으면 그 답은 이 사용자가
  볼 수 있는 문서로만 만든 것이다. 범위가 다른 사용자라도 같은 근거를 받았다면 같은 답을 써도
  새는 것이 없고, 볼 수 없는 문서가 근거에 하나라도 섞인 답은 key가 달라 닿지 않는다
- 신선도: 문서가 바뀌면 청크 내용이 바뀌어 key가 달라진다. 색인 이벤트로 지울 일이 없다
- 근거는 순서 없이(청크 id 순으로) 묶고, 답을 쓸 때는 인용 번호 [n]이 맞게 저장한 순서로
  발췌를 돌려준다
- 비슷한 질문(threshold < 1): 질문 임베딩이 기준값 이상 가까워도 쓴다. 기본은 끈다(1.0).
  rag-cache-eval로 재 보니 "국내/해외 출장 숙박비"처럼 한 단어로 뜻이 갈리는 질문이 0.97까지
  가까워(Chroma 기본 임베딩) 틀린 답을 다시 쓰고, 근거가 같아야 해서 표현만 바꾼 질문은 거의
  맞지 않았다(docs/progress.md)
- 오래된 답은 TTL(기본 하루)이 지나면 쓰지 않고, 새 답을 저장할 때 지운다
- 저장하지 않는 답: 찾지 못했다는 답, 폴백 모델이 대신 답한 것 (ask._reusable)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

THRESHOLD = 1.0  # 1.0이면 같은 질문만. 낮추면 임베딩이 그만큼 가까운 질문도
TTL_SECONDS = 24 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL,          -- 모델 + 시스템 프롬프트 + 근거의 해시
    question TEXT NOT NULL,     -- normalize한 질문
    vector TEXT,                -- 질문 임베딩 (JSON). 비슷한 질문을 켰을 때만
    embed_model TEXT,           -- vector를 만든 임베딩 모델. 다른 모델의 벡터와는 비교하지 않는다
    answer TEXT NOT NULL,
    hit_ids TEXT NOT NULL,      -- 답할 때 발췌 순서 (인용 번호 [n]이 가리키는 순서)
    usage TEXT NOT NULL,        -- 답을 만들 때 쓴 토큰·비용 (usage.Meter.summary)
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS answers_key ON answers (key);
"""

Embed = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class Cached:
    answer: str
    hit_ids: list[str]
    usage: dict[str, Any]  # 이번에 아낀 것 (처음 답할 때 쓴 것)
    similarity: float  # 같은 질문이면 1.0


def key(model: str, system: str, context: str) -> str:
    """context: 질문을 뺀 프롬프트 (근거와 프롬프트 틀). 순서 없이 묶은 근거로 만든다"""
    return hashlib.sha256("\n\x00".join((model, system, context)).encode()).hexdigest()


def normalize(question: str) -> str:
    """같은 질문으로 볼 모양: 공백을 하나로, 소문자, 끝의 문장부호를 뺀다"""
    return re.sub(r"\s+", " ", question).strip().lower().rstrip("?!.。？！ ")


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


def embedding_model() -> str:
    """색인과 같은 규칙(store._embedding_function)으로 정한 임베딩 모델 이름"""
    return os.getenv("EMBEDDING_MODEL") or "chroma-default"


@dataclass
class AnswerCache:
    path: str
    threshold: float = THRESHOLD
    ttl: float = TTL_SECONDS
    embed: Embed | None = None  # 기본: 색인과 같은 임베딩 (store.embed)
    embed_model: str = field(default_factory=embedding_model)  # embed의 이름
    last: Cached | None = field(default=None, init=False)  # 마지막 get의 결과 (CLI 표시용)
    _vectors: dict[str, list[float]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold는 0보다 크고 1 이하여야 합니다")
        if self.ttl <= 0:
            raise ValueError("ttl은 0보다 커야 합니다")
        with self._db():
            pass  # 표를 만들어 둔다

    @property
    def semantic(self) -> bool:
        return self.threshold < 1

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            with conn:  # 끝나면 커밋, 예외면 롤백
                yield conn
        finally:
            conn.close()

    def _vector(self, question: str) -> list[float]:
        # get과 put이 같은 질문을 두 번 임베딩하지 않게 직전 것만 기억한다
        if question not in self._vectors:
            embed = self.embed or _default_embed
            self._vectors = {question: embed([question])[0]}
        return self._vectors[question]

    def get(self, key: str, question: str) -> Cached | None:
        """key가 같고 질문이 같은(비슷한 질문을 켰으면 기준값 이상 가까운) 답"""
        self.last = None
        with self._db() as conn:
            rows = conn.execute(
                "SELECT question, vector, embed_model, answer, hit_ids, usage FROM answers"
                " WHERE key = ? AND created_at >= ? ORDER BY id DESC",
                (key, time.time() - self.ttl),
            ).fetchall()
        asked = normalize(question)
        best, similarity = next(((r, 1.0) for r in rows if r[0] == asked), (None, 0.0))
        if best is None and self.semantic:
            vector = self._vector(question)
            # 임베딩 모델을 바꾸면 벡터 공간(차원)이 달라 옛 벡터와는 비교할 수 없다
            same_space = [r for r in rows if r[1] and r[2] == self.embed_model]
            scored = [(cosine(vector, json.loads(r[1])), r) for r in same_space]
            if scored:
                similarity, best = max(scored, key=lambda pair: pair[0])
            if similarity < self.threshold:
                best = None
        if best is None:
            return None
        _, _, _, answer, hit_ids, used = best
        self.last = Cached(answer, json.loads(hit_ids), json.loads(used), similarity)
        return self.last

    def put(
        self, key: str, question: str, answer: str, hit_ids: list[str], usage: dict[str, Any]
    ) -> None:
        vector = json.dumps(self._vector(question)) if self.semantic else None
        model = self.embed_model if self.semantic else None
        now = time.time()
        with self._db() as conn:
            conn.execute("DELETE FROM answers WHERE created_at < ?", (now - self.ttl,))
            conn.execute(
                "INSERT INTO answers"
                " (key, question, vector, embed_model, answer, hit_ids, usage, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    normalize(question),
                    vector,
                    model,
                    answer,
                    json.dumps(hit_ids),
                    json.dumps(usage, ensure_ascii=False),
                    now,
                ),
            )


def _default_embed(texts: list[str]) -> list[list[float]]:
    from playground.rag import store

    return store.embed(texts)


def from_env() -> AnswerCache | None:
    """ANSWER_CACHE(경로)가 있으면 캐시. ANSWER_CACHE_THRESHOLD, ANSWER_CACHE_TTL(초)로 조절"""
    path = os.getenv("ANSWER_CACHE")
    if not path:
        return None
    threshold = float(os.getenv("ANSWER_CACHE_THRESHOLD") or THRESHOLD)
    ttl = float(os.getenv("ANSWER_CACHE_TTL") or TTL_SECONDS)
    return AnswerCache(path, threshold, ttl)
