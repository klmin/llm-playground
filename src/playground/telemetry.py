"""OpenTelemetry 분산 트레이싱: HTTP 요청 → Kafka → 작업자 → 모델·도구 호출을 한 트레이스로 잇는다.

Langfuse(tracing.py)는 LLM 호출의 프롬프트·토큰을 보는 도구이고, 여기는 서비스 사이의 흐름과
지연 시간을 본다. 스팬에는 이름·id·상태만 넣고 질문·문서·도구 인자 같은 내용은 넣지 않는다.

OTEL_EXPORTER_OTLP_ENDPOINT가 있을 때만 켜진다(예: http://localhost:4318, Jaeger).
없으면 OpenTelemetry의 기본(아무것도 하지 않는 tracer)이라 테스트·CI에 영향이 없다.

    docker compose up -d jaeger      # UI: http://localhost:16686
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import context, propagate, trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

log = logging.getLogger(__name__)

# 켜기 전에는 아무것도 하지 않는 tracer. 전역 tracer를 쓰면 Langfuse가 전역 provider를
# 만든 뒤에는 이 스팬들이 Langfuse로 간다(OTLP를 켜지 않은 사용자에게 관측 비용이 생긴다)
_tracer: trace.Tracer = trace.NoOpTracer()
_provider: Any = None


def setup(service_name: str, exporter: Any = None) -> bool:
    """트레이스를 보낼 곳을 정한다. 프로세스마다 한 번, 진입점(main)에서 부른다. 켰으면 True.

    exporter: 직접 넘기면(테스트) 환경 변수와 상관없이 그리로 바로 보낸다.

    전역 TracerProvider는 쓰지 않고 이 모듈 전용 provider를 만든다. Langfuse도 OpenTelemetry로
    동작해 전역 provider에 프롬프트·문서·도구 결과를 담은 스팬을 올리는데, 같은 provider에
    OTLP를 붙이면 그 내용이 OTLP 서버로 복제된다. provider가 달라도 부모·자식은 컨텍스트로
    이어지므로 트레이스는 끊기지 않는다.
    """
    global _tracer, _provider
    if _provider is not None:
        return True
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    if exporter is not None:
        processor: Any = SimpleSpanProcessor(exporter)
    elif os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # 주소 등은 OTEL_EXPORTER_OTLP_* 환경 변수에서 읽는다. 보내기는 백그라운드에서 모아서
        processor = BatchSpanProcessor(OTLPSpanExporter())
    else:
        return False

    # 프로세스가 정상 종료할 때(atexit) 남은 스팬을 보낸다
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(processor)
    _provider = provider
    _tracer = provider.get_tracer("playground")
    log.info("OpenTelemetry 트레이스를 보냅니다 (service %s)", service_name)
    return True


def instrument_app(app: Any) -> None:
    """FastAPI 요청마다 서버 스팬. 상태 확인(/health)은 빼서 트레이스가 묻히지 않게 한다.

    setup 뒤에 불러야 한다. 켜지 않았으면 아무것도 하지 않는다.
    """
    if _provider is None:
        return
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app, excluded_urls="health", tracer_provider=_provider)


@contextmanager
def span(
    name: str, attributes: dict[str, Any] | None = None, *, kind: SpanKind = SpanKind.INTERNAL
) -> Iterator[Span]:
    """스팬 하나. 안에서 예외가 나면 ERROR로 표시하고 예외는 그대로 올린다.

    attributes: OpenTelemetry 속성 (예: {"gen_ai.tool.name": ...}). None인 값은 뺀다

    예외 메시지는 남기지 않는다(SDK 예외에 인증 헤더 등이 섞일 수 있다). 종류만 남긴다.
    """
    with _tracer.start_as_current_span(
        name,
        kind=kind,
        attributes={k: v for k, v in (attributes or {}).items() if v is not None},
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException as e:
            fail(current, type(e).__name__)
            raise


def fail(current: Span, error_type: str) -> None:
    current.set_attribute("error.type", error_type)
    current.set_status(Status(StatusCode.ERROR))


def inject(headers: MutableMapping[str, str]) -> None:
    """지금 트레이스 정보(traceparent)를 메시지 헤더에 넣는다. 받는 쪽이 같은 트레이스로 잇는다."""
    propagate.inject(headers)


@contextmanager
def extracted(headers: dict[str, str]) -> Iterator[None]:
    """메시지 헤더의 트레이스 정보를 현재 컨텍스트로 둔다. 안에서 연 스팬은 보낸 쪽의 자식"""
    token = context.attach(propagate.extract(headers))
    try:
        yield
    finally:
        context.detach(token)
