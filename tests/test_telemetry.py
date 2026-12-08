"""OpenTelemetry: 모델·도구 스팬, Kafka 헤더로 트레이스 잇기, HTTP 서버 스팬 (네트워크 없음).

메모리 exporter를 전역 TracerProvider에 한 번 붙이고 테스트마다 비운다.
"""

import asyncio
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NoOpTracer, StatusCode

from playground import llm, telemetry, tracing
from playground.jobs import api as jobs_api
from playground.jobs import bus
from playground.workflows import graph_agent
from playground.workflows.agent_tools import local_tool
from test_graph_agent import FakeModel, calls, final, find

EXPORTER = InMemorySpanExporter()


@pytest.fixture(autouse=True)
def otel(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    telemetry.setup("test", exporter=EXPORTER)
    EXPORTER.clear()
    yield
    EXPORTER.clear()


def finished() -> dict:
    return {s.name: s for s in EXPORTER.get_finished_spans()}


def test_모델과_도구_호출마다_스팬을_남기고_내용은_넣지_않는다():
    model = FakeModel(calls(("find", {"query": "비밀 질문"}), ("nope", {})), final("답"))
    graph = graph_agent.build([local_tool(find)], chat=model)

    async def go():
        with telemetry.span("root"):
            return await graph_agent.run("비밀 질문", graph)

    assert asyncio.run(go()) == "답"
    spans = finished()
    root = spans["root"]
    chats = [s for s in EXPORTER.get_finished_spans() if s.name.startswith("chat ")]
    assert [s.attributes["agent.turn"] for s in chats] == [1, 2]
    assert chats[0].attributes["gen_ai.provider.name"] == "claude"
    assert chats[0].attributes["agent.tool_calls"] == 2

    tool = spans["execute_tool find"]
    assert tool.attributes["gen_ai.tool.name"] == "find"
    assert tool.attributes["gen_ai.tool.call.id"] == "id-0"
    assert tool.status.status_code == StatusCode.UNSET
    unknown = spans["execute_tool nope"]
    assert unknown.status.status_code == StatusCode.ERROR
    assert unknown.attributes["error.type"] == "unknown_tool"

    # LangGraph 노드·스레드(to_thread)를 거쳐도 한 트레이스에 붙는다
    for s in [*chats, tool, unknown]:
        assert s.context.trace_id == root.context.trace_id
    # 질문·인자 같은 내용은 스팬에 없다
    for s in EXPORTER.get_finished_spans():
        assert "비밀" not in str(dict(s.attributes))


def test_예외는_ERROR와_종류만_남긴다():
    with pytest.raises(RuntimeError), telemetry.span("work"):
        raise RuntimeError("Authorization: Bearer sk-ant-secret")
    work = finished()["work"]
    assert work.status.status_code == StatusCode.ERROR
    assert work.attributes["error.type"] == "RuntimeError"
    assert work.events == ()  # 예외 메시지(이벤트)는 남기지 않는다
    assert "sk-ant" not in str(work.status.description)


def test_Kafka_헤더로_보낸_쪽과_처리하는_쪽을_한_트레이스로_잇는다(monkeypatch):
    import aiokafka

    sent = []

    class FakeProducer:
        def __init__(self, **config):
            pass

        async def start(self):
            pass

        async def stop(self):
            pass

        async def send_and_wait(self, topic, value, key, headers):
            sent.append((topic, value, key, headers))

    class Record:
        def __init__(self, topic, value, key, headers):
            self.topic, self.value, self.key, self.headers = topic, value, key, headers
            self.partition, self.offset = 0, 7

    class FakeConsumer:
        def __init__(self, *topics, **config):
            pass

        async def start(self):
            pass

        async def stop(self):
            pass

        async def commit(self):
            pass

        async def __aiter__(self):
            for args in sent:
                yield Record(*args)

    monkeypatch.setattr(aiokafka, "AIOKafkaProducer", FakeProducer)
    monkeypatch.setattr(aiokafka, "AIOKafkaConsumer", FakeConsumer)
    seen = []

    async def handle(message):
        with telemetry.span("handle"):
            seen.append(message)

    async def go():
        with telemetry.span("request"):
            async with bus.producer() as publish:
                await publish({"type": "start", "job_id": "job-1"})
        await bus.consume(handle)  # 다른 요청(컨텍스트) 밖에서 받는다

    asyncio.run(go())
    assert seen == [{"type": "start", "job_id": "job-1"}]
    assert sent[0][3][0][0] == "traceparent"

    spans = finished()
    send = spans[f"send {bus.topic()}"]
    process = spans[f"process {bus.topic()}"]
    assert send.context.trace_id == spans["request"].context.trace_id
    assert process.context.trace_id == send.context.trace_id
    assert process.parent.span_id == send.context.span_id
    assert spans["handle"].parent.span_id == process.context.span_id
    assert process.attributes["messaging.kafka.message.key"] == "job-1"
    assert process.attributes["jobs.message.type"] == "start"


def test_HTTP_요청마다_경로_틀로_서버_스팬을_남긴다(tmp_path):
    @asynccontextmanager
    async def publisher():
        async def publish(message):
            pass

        yield publish

    with TestClient(jobs_api.create_app(str(tmp_path / "j.db"), publisher)) as client:
        job_id = client.post("/jobs", json={"question": "?"}).json()["job_id"]
        client.get(f"/jobs/{job_id}")
    names = [s.name for s in EXPORTER.get_finished_spans() if s.parent is None]
    assert "POST /jobs" in names
    assert "GET /jobs/{job_id}" in names  # 경로의 id 대신 경로 틀로 묶인다


def test_보낼_곳이_없으면_켜지지_않고_스팬도_만들지_않는다(monkeypatch, spans):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.setattr(telemetry, "_provider", None)
    monkeypatch.setattr(telemetry, "_tracer", NoOpTracer())
    assert telemetry.setup("x") is False

    # Langfuse가 켜져 전역 provider가 있어도 우리 스팬은 Langfuse로 가지 않는다
    with telemetry.span("chat x", {"gen_ai.operation.name": "chat"}) as current:
        assert not current.is_recording()
    assert "chat x" not in spans()


def test_Langfuse_스팬은_OTLP로_복제하지_않는다(spans):
    # 둘 다 켠 경우: Langfuse 관측(프롬프트·결과가 담김)은 우리 exporter로 가지 않고,
    # 우리 스팬은 Langfuse로 가지 않는다. 부모·자식은 컨텍스트로 이어진다
    with telemetry.span("request") as outer:
        with tracing.observe("llm.ask", as_type="generation", input="비밀 프롬프트"):
            with telemetry.span("inner") as inner:
                pass
    ours = finished()
    assert set(ours) == {"request", "inner"}
    assert "llm.ask" in spans() and "request" not in spans()
    assert inner.parent is not None and inner.context.trace_id == outer.context.trace_id
