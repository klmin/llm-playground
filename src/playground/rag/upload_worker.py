"""올린 파일을 Kafka를 거쳐 색인한다.

    docker compose up -d --wait kafka opensearch
    uv run agent-api                          # 올리기 화면. 할 일을 Kafka로 보내는 중계도 돈다
    uv run rag-upload-worker                  # 색인하는 작업자. 밀리면 PARTITIONS개까지 띄운다
    uv run rag-upload-worker --retry-failed   # 실패한 파일을 모두 다시 시킨다 (서버가 죽었던 뒤 등)

    화면 → 파일 저장 + 할 일 적기(upload_state) → 중계 → Kafka → 작업자 → OpenSearch
             └ 여기까지가 요청                                    └ 상태(done, failed)를 적는다

메시지는 "이 파일을 다시 보라"는 신호(sync)다. 작업자는 그때 폴더에 있는 대로 색인하므로 늦게 오거나
두 번 와도 결과가 같다. 같은 파일은 key(경로)가 같아 한 작업자가 차례로 처리한다.

작업자와 agent-api는 같은 UPLOAD_DIR과 INDEX_DB(SQLite)를 본다. 여러 PC로 나누려면 파일은 공유
저장소로, 상태는 서버형 DB로 옮겨야 한다.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from typing import Any

from opentelemetry import trace

from playground import telemetry
from playground.jobs import bus
from playground.rag import store, upload_state, uploads
from playground.rag.index_events import FileEvent

log = logging.getLogger(__name__)

GROUP = "upload-indexers"
PARTITIONS = 4  # 동시에 일할 수 있는 작업자 수의 상한
POLL_SECONDS = 0.5
RECONNECT_SECONDS = 5.0
# 큰 문서는 임베딩에 몇 분이 걸린다. 이보다 오래 걸리면 Kafka가 작업자가 죽은 것으로 본다
MAX_MINUTES = 60


def topic() -> str:
    return os.getenv("UPLOAD_EVENTS_TOPIC", "upload-events")


async def relay(publish: bus.Publish) -> None:
    """보낼 때가 된 일을 보낸다. 보낸 뒤 적기 전에 죽으면 한 번 더 보낼 뿐이다"""
    while True:
        for event in await asyncio.to_thread(upload_state.due):
            await publish(event.to_message())
            await asyncio.to_thread(upload_state.sent, event.source, event.version)
        await asyncio.sleep(POLL_SECONDS)


async def run_relay() -> None:
    """agent-api와 함께 돈다. Kafka가 꺼져 있어도 올리기는 되고, 켜지면 밀린 것을 보낸다"""
    while True:
        try:
            await bus.ensure_topic(topic(), PARTITIONS)
            async with bus.producer(topic(), key="source") as publish:
                await relay(publish)
        except Exception as e:
            log.warning("올린 파일을 Kafka로 보내지 못해 다시 해 봅니다: %s", type(e).__name__)
        await asyncio.sleep(RECONNECT_SECONDS)


def handle(message: dict[str, Any]) -> str:
    """메시지 하나를 처리하고 한 일을 돌려준다. 예외를 내면 bus가 몇 번 다시 하고 DLQ로 옮긴다"""
    event = FileEvent.parse(message)
    if not upload_state.claim(event.source, event.version):
        return "skipped"
    outcome = uploads.index(event.source, event.version)
    trace.get_current_span().set_attribute("index.outcome", outcome)
    log.info("%s v%d: %s", event.source, event.version, outcome)
    return outcome


async def on_dead(message: dict[str, Any], error_type: str) -> None:
    event = FileEvent.parse(message)
    reason = f"색인하지 못했습니다 ({error_type}). 잠시 뒤 다시 해 보세요"
    await asyncio.to_thread(upload_state.finish, event.source, event.version, "failed", reason)


async def amain() -> None:
    # 검색 서버가 꺼져 있으면 메시지를 받기 전에 멈춘다. 임베딩 모델도 여기서 읽는다
    await asyncio.to_thread(store.collection)
    log.info("올린 파일을 기다립니다 (%s, topic %s)", bus.bootstrap(), topic())

    async def on_message(message: dict[str, Any]) -> None:
        await asyncio.to_thread(handle, message)

    await bus.ensure_topic(topic(), PARTITIONS)
    await bus.consume(
        on_message, name=topic(), group=GROUP, on_dead=on_dead, max_minutes=MAX_MINUTES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retry-failed", action="store_true", help="실패한 파일을 다시 시킨다")
    args = parser.parse_args()
    try:
        if not uploads.queued():
            parser.error("큐를 쓰지 않는 설정입니다 (.env의 SEARCH_DB, UPLOAD_INDEXING)")
    except ValueError as e:
        parser.error(str(e))
    if args.retry_failed:
        sources = upload_state.failed()
        for source in sources:
            upload_state.ready(source, upload_state.begin(source))
        print(f"{len(sources)}개를 다시 시켰습니다. agent-api가 켜져 있으면 곧 보냅니다")
        return
    # 라이브러리는 요청마다, 임베딩 묶음마다 한 줄씩 남겨 파일이 끝난 줄이 묻힌다
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("playground").setLevel(logging.INFO)
    telemetry.setup("rag-upload-worker")
    try:
        asyncio.run(amain())
    except ConnectionError as e:  # 검색 서버나 Kafka에 연결하지 못함
        sys.exit(str(e))


if __name__ == "__main__":
    main()
