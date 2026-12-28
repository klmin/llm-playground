"""Kafka로 메시지를 주고받는다. 작업(jobs)과 파일 이벤트 증분 색인(rag/index_worker.py)이 함께 쓴다.
테스트는 이 모듈 대신 메모리 큐를 넘긴다.

토픽은 기본이 작업 토픽이고, producer(name, key)·consume(name=, group=)으로 다른 토픽을 쓴다.

작업 메시지 (JSON, key = job_id)
    {"type": "start",  "job_id"}
    {"type": "resume", "job_id", "approval_id", "decisions": [bool, ...]}

key를 job_id로 두면 한 작업의 메시지는 같은 파티션에 들어가 순서가 지켜진다.
작업자는 메시지를 다 처리한 뒤에 오프셋을 커밋한다(최소 한 번 전달). 처리 도중 죽으면
같은 메시지가 다시 오므로, 처리는 store.transition으로 중복을 걸러 낸다.

처리에 계속 실패하는 메시지(독 메시지)는 몇 번 다시 해 보고 DLQ 토픽(<topic>.dlq)으로 옮긴 뒤
커밋한다. 그대로 두면 커밋하지 못해 작업자가 재시작할 때마다 같은 메시지에서 멈추고, 뒤의
메시지도 모두 막힌다. DLQ에 옮기지 못하면 커밋하지 않고 멈춘다(메시지를 잃지 않게).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from opentelemetry.trace import SpanKind

from playground import guardrails, telemetry

log = logging.getLogger(__name__)

Publish = Callable[[dict[str, Any]], Awaitable[None]]
Handle = Callable[[dict[str, Any]], Awaitable[None]]
# DLQ로 옮긴 메시지와 마지막 예외 종류. 작업 상태 정리 등 (실패해도 커밋은 한다)
OnDead = Callable[[dict[str, Any], str], Awaitable[None]]

MAX_ATTEMPTS = 3  # 처리를 해 보는 횟수 (처음 1번 + 다시 2번)
BACKOFF_SECONDS = 1.0  # 다시 하기 전에 기다리는 시간. 매번 두 배

GROUP = "agent-workers"


# 환경 변수는 쓸 때 읽는다. 모듈을 가져올 때 읽으면 .env를 읽기 전에 값이 굳어,
# .env를 먼저 읽는 프로세스(작업자)와 아닌 프로세스(API)가 다른 토픽을 쓰게 된다
def topic() -> str:
    return os.getenv("AGENT_JOBS_TOPIC", "agent-jobs")


def dlq_topic() -> str:
    return f"{topic()}.dlq"


def bootstrap() -> str:
    return os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")


async def ensure_topic(name: str, partitions: int) -> None:
    """없으면 만든다. 저절로 만들어지게 두면 파티션이 하나라 작업자를 늘려도 하나만 일한다.

    복제본은 연습용 브로커 하나에 맞춰 1이다. 운영에서는 토픽을 미리 만들어 둔다(있으면 그대로 쓴다)
    """
    from aiokafka.admin import AIOKafkaAdminClient, NewTopic
    from aiokafka.errors import KafkaConnectionError, TopicAlreadyExistsError, for_code

    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap())
    try:
        await admin.start()
        made = await admin.create_topics([NewTopic(name, partitions, replication_factor=1)])
    except KafkaConnectionError:
        raise ConnectionError(
            f"Kafka에 연결하지 못했습니다({bootstrap()})."
            " docker compose up -d --wait kafka 로 켜세요"
        ) from None
    finally:
        await admin.close()
    for _, code, *_ in made.topic_errors:
        error = for_code(code)
        if code and error is not TopicAlreadyExistsError:
            raise error(name)


@asynccontextmanager
async def producer(name: str | None = None, key: str = "job_id") -> AsyncIterator[Publish]:
    """name 토픽(기본은 작업 토픽)으로 보낸다. 메시지의 key 필드를 Kafka key로 쓴다."""
    from aiokafka import AIOKafkaProducer

    kafka = AIOKafkaProducer(
        bootstrap_servers=bootstrap(),
        acks="all",  # 브로커가 저장했다고 답한 뒤에야 보냈다고 본다
        enable_idempotence=True,  # 재시도해도 같은 메시지가 두 번 쌓이지 않게
    )
    await kafka.start()
    name = name or topic()

    async def publish(message: dict[str, Any]) -> None:
        attributes = _attributes(name, "send", message.get(key))
        attributes["jobs.message.type"] = message.get("type")
        with telemetry.span(f"send {name}", attributes, kind=SpanKind.PRODUCER):
            # 트레이스 정보(traceparent)를 헤더에 실어 작업자가 같은 트레이스로 잇게 한다
            carrier: dict[str, str] = {}
            telemetry.inject(carrier)
            await kafka.send_and_wait(
                name,
                json.dumps(message, ensure_ascii=False).encode(),
                key=str(message[key]).encode(),
                headers=[(k, v.encode()) for k, v in carrier.items()],
            )

    try:
        yield publish
    finally:
        await kafka.stop()


async def consume(
    handle: Handle,
    *,
    name: str | None = None,
    group: str = GROUP,
    on_dead: OnDead | None = None,
    attempts: int = MAX_ATTEMPTS,
    backoff: float = BACKOFF_SECONDS,
    max_minutes: float = 5,
) -> None:
    """메시지를 하나씩 처리하고, 끝난 뒤 커밋한다. 멈출 때까지 돈다.

    handle이 예외를 내면 attempts번까지 다시 하고, 그래도 안 되면 DLQ(<토픽>.dlq)로 옮긴다.
    name, group: 읽을 토픽과 컨슈머 그룹. 기본은 작업 토픽과 작업자 그룹
    max_minutes: 메시지 하나에 걸릴 수 있는 시간. 넘으면 Kafka가 다른 작업자에게 넘긴다
    """
    from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

    consumer = AIOKafkaConsumer(
        name or topic(),
        bootstrap_servers=bootstrap(),
        group_id=group,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_poll_interval_ms=int(max_minutes * 60_000),
    )
    dead = AIOKafkaProducer(bootstrap_servers=bootstrap(), acks="all", enable_idempotence=True)
    await dead.start()
    await consumer.start()
    try:
        async for record in consumer:
            with telemetry.extracted(_headers(record)), _process_span(record) as current:
                await _process(record, current, handle, dead, on_dead, attempts, backoff)
            await consumer.commit()
    finally:
        await consumer.stop()
        await dead.stop()


async def _process(record, current, handle, dead, on_dead, attempts, backoff) -> None:
    try:
        message = json.loads(record.value)
    except (TypeError, ValueError):
        message = None
    if not isinstance(message, dict):
        # 읽을 수 없는 메시지(JSON이 아니거나 객체가 아님)는 다시 해도 마찬가지라 바로 옮긴다
        log.warning("읽을 수 없는 메시지를 DLQ로 옮김 (offset %s)", record.offset)
        telemetry.fail(current, "invalid_message")
        await _dead_letter(dead, record, "invalid_message", None, 0)
        return
    current.set_attribute("jobs.message.type", str(message.get("type")))
    error_type = ""
    for attempt in range(1, attempts + 1):
        try:
            await handle(message)
            return
        except Exception as e:
            error_type = type(e).__name__
            # 예외에 인증 헤더 등이 섞일 수 있어 가린 뒤 남긴다
            detail = guardrails.redact("".join(traceback.format_exception(e)))
            log.error("처리 실패 %d/%d (offset %s)\n%s", attempt, attempts, record.offset, detail)
            if attempt < attempts:
                await asyncio.sleep(backoff * 2 ** (attempt - 1))
    telemetry.fail(current, "dead_lettered")
    current.set_attribute("jobs.attempts", attempts)
    await _dead_letter(dead, record, "handler_error", error_type, attempts)
    if on_dead:
        try:
            await on_dead(message, error_type)
        except Exception as e:
            log.error(
                "DLQ로 옮긴 뒤 정리에 실패함 (offset %s): %s", record.offset, type(e).__name__
            )


async def _dead_letter(dead, record, reason: str, error_type: str | None, attempts: int) -> None:
    """원래 메시지를 그대로 DLQ에 옮긴다. 어디서 왜 왔는지는 헤더에 적는다.

    실패하면 예외를 올린다. 그러면 커밋하지 않고 멈춰, 재시작하면 같은 메시지부터 다시 한다.
    """
    headers = [(k, v) for k, v in (record.headers or ()) if not k.startswith("dlq.")]
    headers += [
        ("dlq.reason", reason.encode()),
        ("dlq.error_type", (error_type or "").encode()),
        ("dlq.attempts", str(attempts).encode()),
        ("dlq.topic", record.topic.encode()),
        ("dlq.partition", str(record.partition).encode()),
        ("dlq.offset", str(record.offset).encode()),
    ]
    name = f"{record.topic}.dlq"
    attributes = _attributes(name, "send", _key(record))
    attributes["jobs.dlq.reason"] = reason
    with telemetry.span(f"send {name}", attributes, kind=SpanKind.PRODUCER):
        await dead.send_and_wait(name, record.value, key=record.key, headers=headers)


def _attributes(name: str, operation: str, key: Any) -> dict[str, Any]:
    return {
        "messaging.system": "kafka",
        "messaging.destination.name": name,
        "messaging.operation.type": operation,
        "messaging.kafka.message.key": key if isinstance(key, str) else None,
    }


def _headers(record: Any) -> dict[str, str]:
    headers = {}
    for key, value in record.headers or ():
        try:
            headers[key] = value.decode()
        except (AttributeError, UnicodeDecodeError):
            continue  # 트레이스 정보가 아닌 헤더는 무시한다
    return headers


def _process_span(record: Any) -> Any:
    """메시지 하나를 처리하는 스팬. 헤더의 트레이스를 이어 보낸 쪽(API 요청)의 자식이 된다."""
    attributes = _attributes(record.topic, "process", _key(record))
    attributes["messaging.destination.partition.id"] = str(record.partition)
    attributes["messaging.kafka.offset"] = record.offset
    return telemetry.span(f"process {record.topic}", attributes, kind=SpanKind.CONSUMER)


def _key(record: Any) -> str | None:
    try:
        return record.key.decode() if record.key else None
    except (AttributeError, UnicodeDecodeError):
        return None
