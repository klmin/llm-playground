"""모델 호출의 토큰 수와 비용 집계.

llm이 응답을 받을 때마다 record(회사, 모델, 토큰 수)를 부르고, 열려 있는 meter()가 모두 받아
더한다. 평가는 문항마다 meter를 열어 문항별 토큰·비용을 남기고, 겹쳐 연 meter(전체)도 같이 센다.

    with usage.meter() as m:
        llm.ask("...")
    m.summary()  # {"calls": 1, "input": ..., "output": ..., "cost_usd": ...}

contextvars로 들고 있어 asyncio 작업과 asyncio.to_thread(그래프가 chat을 부르는 곳)에도 이어진다.

단가(PRICES)는 1백만 토큰당 USD. Claude는 공식 단가(2026-12 기준)를 넣었다. 다른 회사는
.env의 LLM_PRICES(JSON)로 넣는다. 단가를 모르는 모델은 비용을 None으로 두고 unpriced에 적는다.
로컬 모델은 0으로 센다(전기료는 세지 않는다).
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields
from typing import Any

# llm의 *_usage가 돌려주는 항목(Langfuse usage_details 형식) → 여기서 세는 항목
_KEYS = {
    "input": "input",
    "input_cached": "input_cached",
    "cache_read_input_tokens": "input_cached",  # Claude
    "cache_creation_input_tokens": "input_cache_write",  # Claude
    "output": "output",
    "output_reasoning": "output_reasoning",
}


@dataclass(frozen=True)
class Price:
    """1백만 토큰당 USD. 생각(추론) 토큰은 출력 단가로 매긴다."""

    input: float
    output: float
    cached: float  # 캐시에서 읽은 입력
    cache_write: float = 0.0  # 캐시에 쓴 입력 (Claude, 5분 TTL은 입력의 1.25배)


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.0, 40.0, cached=0.20, cache_write=10.0),
    "claude-opus-5-5": Price(4.0, 20.0, cached=0.20, cache_write=5.0),
    "claude-sonnet-5-5": Price(2.0, 10.0, cached=0.10, cache_write=2.5),
    # 입력이 10만 토큰을 넘는 요청은 5배다. 합계만 세어 가려낼 수 없으므로 싼 단가로만 센다
    "claude-haiku-5-5": Price(0.10, 0.50, cached=0.01, cache_write=0.125),
}


def _prices() -> dict[str, Price]:
    """PRICES에 .env의 LLM_PRICES를 덮어쓴다.

    LLM_PRICES='{"gemini-3.6-flash": {"input": 0.3, "output": 2.5, "cached": 0.03}}'
    """
    extra = os.getenv("LLM_PRICES", "").strip()
    if not extra:
        return dict(PRICES)
    try:
        given = {model: Price(**p) for model, p in json.loads(extra).items()}
    except (ValueError, TypeError) as e:
        raise ValueError(f"LLM_PRICES 형식이 잘못됐습니다: {e}") from e
    return PRICES | given


@dataclass
class Counts:
    calls: int = 0
    input: int = 0  # 캐시를 쓰지 않은 입력
    input_cached: int = 0
    input_cache_write: int = 0
    output: int = 0  # 생각 토큰을 뺀 출력
    output_reasoning: int = 0

    def add(self, details: dict[str, int]) -> None:
        self.calls += 1
        for key, n in details.items():
            if name := _KEYS.get(key):
                setattr(self, name, getattr(self, name) + n)

    def merge(self, other: Counts) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    def cost(self, price: Price) -> float:
        return (
            self.input * price.input
            + self.input_cached * price.cached
            + self.input_cache_write * price.cache_write
            + (self.output + self.output_reasoning) * price.output
        ) / 1_000_000

    def as_dict(self) -> dict[str, int]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class Meter:
    """열려 있는 동안 들어온 모델 호출을 (회사, 모델)별로 센다."""

    def __init__(self) -> None:
        self.by_model: dict[tuple[str, str], Counts] = {}
        self._lock = threading.Lock()  # 그래프는 chat을 다른 스레드에서 부른다

    def add(self, provider: str, model: str, details: dict[str, int]) -> None:
        with self._lock:
            self.by_model.setdefault((provider, model), Counts()).add(details)

    def summary(
        self, prices: dict[str, Price] | None = None, *, by_model: bool = False
    ) -> dict[str, Any]:
        """전체 토큰 수와 비용(USD). 단가를 모르는 모델이 있으면 cost_usd는 None.

        by_model: 모델별 토큰·비용도 붙인다 (답과 채점을 다른 모델로 돌렸을 때 나눠 보려고)
        """
        prices = _prices() if prices is None else prices
        total, cost, unpriced = Counts(), 0.0, []
        models: dict[str, dict[str, Any]] = {}
        for (provider, model), counts in sorted(self.by_model.items()):
            total.merge(counts)
            price = Price(0.0, 0.0, cached=0.0) if provider == "local" else prices.get(model)
            if price is None:
                unpriced.append(model)
            else:
                cost += counts.cost(price)
            models[model] = {
                **counts.as_dict(),
                "cost_usd": None if price is None else round(counts.cost(price), 6),
            }
        result: dict[str, Any] = {
            **total.as_dict(),
            "cost_usd": None if unpriced else round(cost, 6),
            "unpriced": unpriced,
        }
        if by_model:
            result["by_model"] = models
        return result


_active: ContextVar[tuple[Meter, ...]] = ContextVar("usage_meters", default=())


@contextmanager
def meter() -> Iterator[Meter]:
    m = Meter()
    token = _active.set((*_active.get(), m))
    try:
        yield m
    finally:
        _active.reset(token)


def record(provider: str, model: str, details: dict[str, int]) -> None:
    """모델 호출 한 번. 열려 있는 meter가 없으면 아무것도 하지 않는다."""
    for m in _active.get():
        m.add(provider, model, details)


def describe(summary: dict[str, Any]) -> str:
    """사람이 읽을 한 줄: 호출 수, 입력(캐시 읽기·쓰기 포함)·출력 토큰, 비용."""
    read, write = summary["input_cached"], summary["input_cache_write"]
    total_input = summary["input"] + read + write
    text = (
        f"모델 호출 {summary['calls']}번, 입력 {total_input:,}토큰"
        f"(캐시 읽기 {read:,}, 쓰기 {write:,}), "
        f"출력 {summary['output'] + summary['output_reasoning']:,}토큰"
    )
    if summary["cost_usd"] is not None:
        return f"{text}, ${summary['cost_usd']:.4f}"
    return f"{text}, 비용 모름(단가 없음: {', '.join(summary['unpriced'])})"


def tokens(summary: dict[str, Any]) -> int:
    """입력(캐시 포함)과 출력(생각 포함)을 모두 더한 토큰 수."""
    return sum(summary[f.name] for f in fields(Counts) if f.name != "calls")


def average(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """문항별 사용량의 평균: 토큰 수와 비용. 비용을 모르는 문항이 하나라도 있으면 비용은 None."""
    if not summaries:
        return {"tokens": 0.0, "cost_usd": None}
    costs = [s["cost_usd"] for s in summaries]
    return {
        "tokens": sum(tokens(s) for s in summaries) / len(summaries),
        "cost_usd": None if None in costs else sum(costs) / len(costs),
    }


def format_cost(cost: float | None) -> str:
    return "-" if cost is None else f"${cost:.4f}"
