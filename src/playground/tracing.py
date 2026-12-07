"""트레이싱: LLM 호출과 검색 단계를 Langfuse에 남겨 프롬프트, 지연 시간, 토큰 수를 본다.

.env에 LANGFUSE_PUBLIC_KEY와 LANGFUSE_SECRET_KEY가 있을 때만 켜진다. 없으면 아무것도 하지 않아
API 키 없이 도는 테스트와 CI에는 영향이 없다. 서버 주소는 LANGFUSE_BASE_URL(기본 Langfuse Cloud).

나머지 코드는 Langfuse를 직접 부르지 않고 여기의 `trace`, `observe`, `score`만 쓴다.
프롬프트와 검색된 문서 내용이 Langfuse 서버로 간다. 민감한 문서면 직접 띄운 서버를 쓴다.

    with trace("rag-ask", input=question):            # 트레이스 하나 = 사용자 요청 하나
        with observe("search", as_type="retriever"):  # 그 안의 단계
            ...
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from dotenv import load_dotenv

load_dotenv()


class Observation(Protocol):
    """한 단계의 기록. 끝나기 전에 결과(output), 토큰 수(usage_details) 등을 채운다."""

    def update(self, **fields: Any) -> Any: ...


class _Noop:
    def update(self, **fields: Any) -> None:
        pass


_NOOP = _Noop()

# None: 아직 정하지 않음, False: 꺼짐, 그 밖: Langfuse 클라이언트
_client: Any = None


def client() -> Any | None:
    """Langfuse 클라이언트. 키가 없으면 None (트레이싱 꺼짐)."""
    global _client
    if _client is None:
        _client = _make_client() or False
    return _client or None


def use_client(lf: Any | None) -> None:
    """클라이언트를 직접 정한다. None이면 끈다 (테스트에서 메모리 exporter를 쓸 때)."""
    global _client
    _client = lf if lf is not None else False


def _make_client() -> Any | None:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import Langfuse

    # 보내기는 백그라운드에서 모아서 하고, 프로그램이 끝날 때 남은 것을 보낸다(SDK가 atexit 등록)
    return Langfuse()


@contextmanager
def trace(
    name: str,
    *,
    input: Any = None,
    session_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, str] | None = None,
) -> Iterator[Observation]:
    """요청 하나를 트레이스로 묶는다. 안에서 연 observe는 모두 이 트레이스에 붙는다.

    session_id: 여러 트레이스를 한 묶음으로 (예: 평가 한 번에 질문마다 트레이스 하나)
    """
    lf = client()
    if lf is None:
        yield _NOOP
        return
    from langfuse import propagate_attributes

    with propagate_attributes(trace_name=name, session_id=session_id, tags=tags, metadata=metadata):
        with observe(name, as_type="chain", input=input) as obs:
            yield obs


@contextmanager
def observe(name: str, *, as_type: str = "span", **fields: Any) -> Iterator[Observation]:
    """한 단계를 기록한다. 시작·끝 시각으로 지연 시간이 남는다.

    as_type: span | generation(LLM 호출) | retriever | tool | agent | chain
    fields: input, model, model_parameters, metadata 등 (Langfuse의 observation 필드)
    예외가 나면 level=ERROR와 메시지를 남기고 그대로 다시 던진다.
    """
    lf = client()
    if lf is None:
        yield _NOOP
        return
    with lf.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        try:
            yield obs
        except Exception as e:
            obs.update(level="ERROR", status_message=f"{type(e).__name__}: {e}")
            raise


def current_trace_id() -> str | None:
    """지금 열린 트레이스의 ID. 나중에 점수를 달 때 쓴다 (꺼져 있으면 None)."""
    lf = client()
    return lf.get_current_trace_id() if lf is not None else None


def score(name: str, value: float, trace_id: str | None, comment: str | None = None) -> None:
    """트레이스에 점수를 단다 (예: 평가의 검색 hit, 답 채점 결과). Langfuse에서 점수로 거른다.

    trace_id: current_trace_id()로 받아 둔 값. 트레이스가 끝난 뒤에도 달 수 있다.
    """
    lf = client()
    if lf is not None and trace_id:
        lf.create_score(name=name, value=value, trace_id=trace_id, comment=comment)


def traced_tool(func: Callable[..., str]) -> Callable[..., str]:
    """도구 호출마다 인자, 결과, 지연 시간을 남기도록 감싼다.

    SDK는 함수 이름, 타입 힌트, docstring으로 도구 설명을 만들므로 wraps로 그대로 옮긴다.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        with observe(func.__name__, as_type="tool", input=kwargs or list(args)) as obs:
            result = func(*args, **kwargs)
            obs.update(output=result)
            return result

    return wrapper
