"""키워드 검색(BM25)과 여러 검색 결과의 순위 합치기(RRF). 외부 의존 없는 순수 함수.

벡터 검색은 뜻이 비슷한 문장을 잘 찾지만, "본부장", "3월 31일"처럼 정확한 단어·숫자는
놓치기도 한다. 키워드 검색은 그 반대라서 둘을 섞으면 서로의 빈틈을 메운다.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

# 한글 덩어리와 영문·숫자 덩어리를 따로 끊는다 ("15일" → "15", "일")
_TOKEN = re.compile(r"[가-힣]+|[0-9a-z]+")


def tokenize(text: str) -> list[str]:
    """검색용 토큰. 한글은 두 글자씩(bigram) 쪼갠다.

    한국어는 조사가 붙어서("연차가", "연차는") 단어 그대로는 잘 맞지 않는다. 형태소 분석기
    대신 두 글자씩 쪼개면 "연차"가 양쪽에 다 나와 맞는다. 한 글자짜리와 영문·숫자는 그대로 둔다.
    """
    tokens: list[str] = []
    for part in _TOKEN.findall(text.lower()):
        if len(part) > 1 and "가" <= part[0] <= "힣":
            tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


class BM25:
    """문서 목록에 대한 BM25 점수.

    드문 토큰(idf가 큼)이 질문과 많이 겹칠수록 점수가 높다. 같은 토큰이 여러 번 나와도
    점수는 k1으로 포화되고, 긴 문서는 b만큼 불리하게 보정한다.
    """

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        # 빈 문서뿐이어도 0으로 나누지 않게 한다
        self.avg_length = (sum(self.lengths) / len(docs) if docs else 0.0) or 1.0
        n = len(docs)
        df = Counter(token for c in self.counts for token in c)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        result = []
        for counts, length in zip(self.counts, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            result.append(
                sum(
                    self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm)
                    for t in terms
                    if counts[t]
                )
            )
        return result

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        """점수가 0보다 큰 문서 (번호, 점수)를 높은 순으로 n개. 점수가 같으면 앞 문서가 먼저."""
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda pair: -pair[1])
        return scored[: max(n, 0)]


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """여러 순위 목록을 Reciprocal Rank Fusion으로 합친다. (키, 점수)를 높은 순으로.

    점수 = 각 목록에서 1 / (k + 순위)의 합. 점수 자체(거리, BM25)는 단위가 달라 직접 더할 수
    없으니 순위만 쓴다. 두 목록 모두에서 앞쪽인 것이 올라온다. 한 목록에 같은 키가 또 나오면
    처음 순위만 센다. 점수가 같으면 먼저 나온 키가 앞이다.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])
