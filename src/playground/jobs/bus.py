"""Kafka로 작업 메시지를 주고받는다. 테스트는 이 모듈 대신 메모리 큐를 넘긴다.

메시지 (JSON, key = job_id)
    {"type": "start",  "job_id"}
    {"type": "resume", "job_id", "approval_id", "decisions": [bool, ...]}

key를 job_id로 두면 한 작업의 메시지는 같은 파티션에 들어가 순서가 지켜진다.
작업자는 메시지를 다 처리한 뒤에 오프셋을 커밋한다(최소 한 번 전달). 처리 도중 죽으면
같은 메시지가 다시 오므로, 처리는 store.transition으로 중복을 걸러 낸다.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

log = logging.getLogger(__name__)

Publish = Callable[[dict[str, Any]], Awaitable[None]]
Handle = Callable[[dict[str, Any]], Awaitable[None]]

TOPIC = os.getenv("AGENT_JOBS_TOPIC", "agent-jobs")
GROUP = "agent-workers"


def bootstrap() -> str:
    return os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")


@asynccontextmanager
async def producer() -> AsyncIterator[Publish]:
    from aiokafka import AIOKafkaProducer

    kafka = AIOKafkaProducer(
        bootstrap_servers=bootstrap(),
        acks="all",  # 브로커가 저장했다고 답한 뒤에야 보냈다고 본다
        enable_idempotence=True,  # 재시도해도 같은 메시지가 두 번 쌓이지 않게
    )
    await kafka.start()

    async def publish(message: dict[str, Any]) -> None:
        await kafka.send_and_wait(
            TOPIC,
            json.dumps(message, ensure_ascii=False).encode(),
            key=message["job_id"].encode(),
        )

    try:
        yield publish
    finally:
        await kafka.stop()


async def consume(handle: Handle) -> None:
    """메시지를 하나씩 처리하고, 끝난 뒤 커밋한다. 멈출 때까지 돈다."""
    from aiokafka import AIOKafkaConsumer

    consumer = AIOKafkaConsumer(
        TOPIC,
        bootstrap_servers=bootstrap(),
        group_id=GROUP,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
    )
    await consumer.start()
    try:
        async for record in consumer:
            try:
                message = json.loads(record.value)
            except (TypeError, ValueError):
                # 읽을 수 없는 메시지는 다시 받아도 마찬가지라 건너뛴다
                log.warning("읽을 수 없는 메시지를 건너뜀 (offset %s)", record.offset)
            else:
                await handle(message)
            await consumer.commit()
    finally:
        await consumer.stop()
