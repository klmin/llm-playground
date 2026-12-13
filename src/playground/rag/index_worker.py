"""파일 변경 이벤트를 Kafka에서 받아 그 파일만 다시 색인한다 (증분 색인).

    docker compose up -d kafka
    uv run rag-index-worker                      # data/docs를 맡는 작업자
    uv run rag-index-event upsert leave.md       # 올림·고침 (version은 보낸 시각 ns)
    uv run rag-index-event delete leave.md
    uv run rag-index-event move old.md new.md    # delete old + upsert new

작업자 하나는 폴더 하나를 맡는다. 이벤트에는 폴더 기준 상대 경로만 실어, 메시지로 맡은 폴더
밖의 파일을 색인하게 만들 수 없다. 같은 파일의 이벤트는 key(source)가 같아 같은 파티션에서
순서대로 처리된다. 반영 규칙(버전·중복·내용이 같으면 건너뛰기)은 rag/index_events.py.

메시지 주고받기는 작업(jobs)과 같은 bus를 쓴다: 처리 뒤 커밋, 실패하면 다시 하고 DLQ
(<토픽>.dlq)로 옮김, 트레이스 헤더 전파. 반영은 멱등이라 DLQ의 이벤트를 다시 넣어도 된다.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from opentelemetry import trace

from playground import telemetry
from playground.jobs import bus
from playground.rag import index_events
from playground.rag.index_events import FileEvent

log = logging.getLogger(__name__)

GROUP = "rag-indexers"


def topic() -> str:
    return os.getenv("INDEX_EVENTS_TOPIC", "file-events")


def index_db() -> str:
    return os.getenv("INDEX_DB", ".index.db")


def handle(message: Any, folder: Path, db_path: str, size: int = 400, overlap: int = 80) -> str:
    """메시지 하나를 반영한다. 잘못된 메시지는 ValueError (bus가 DLQ로 옮긴다)"""
    event = FileEvent.parse(message)
    current = trace.get_current_span()
    current.set_attribute("index.source", event.source)
    with closing(index_events.connect(db_path)) as conn:
        outcome = index_events.apply(event, folder, conn, size, overlap)
    current.set_attribute("index.outcome", outcome)
    log.info("%s %s v%d: %s", event.type, event.source, event.version, outcome)
    return outcome


async def amain(folder: Path, size: int, overlap: int) -> None:
    db_path = index_db()
    index_events.connect(db_path).close()  # 표를 만들어 둔다
    log.info("%s 이벤트를 기다립니다 (%s, topic %s)", folder, bus.bootstrap(), topic())

    async def on_message(message: dict[str, Any]) -> None:
        # 임베딩·Chroma 저장은 막히는 호출이라 이벤트 루프 밖에서 돌린다
        await asyncio.to_thread(handle, message, folder, db_path, size, overlap)

    await bus.consume(on_message, name=topic(), group=GROUP)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", default="data/docs", type=Path)
    parser.add_argument("--size", type=int, default=400, help="청크 최대 글자 수")
    parser.add_argument("--overlap", type=int, default=80, help="이웃 청크가 겹치는 글자 수")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"폴더가 없습니다: {args.folder}")
    if args.size <= 0 or not 0 <= args.overlap < args.size:
        parser.error("--size는 1 이상, --overlap은 0 이상 size 미만이어야 합니다")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    telemetry.setup("rag-index-worker")
    asyncio.run(amain(args.folder, args.size, args.overlap))


def events(kind: str, paths: list[str], version: int) -> list[FileEvent]:
    """명령줄 인자를 보낼 이벤트로 바꾼다. move는 옛 경로 delete + 새 경로 upsert"""
    if kind == "move":
        old, new = paths
        return [FileEvent("delete", old, version), FileEvent("upsert", new, version)]
    return [FileEvent(kind, path, version) for path in paths]  # type: ignore[arg-type]


async def publish(items: list[FileEvent]) -> None:
    async with bus.producer(topic(), key="source") as send:
        for event in items:
            await send(event.to_message())


def emit() -> None:
    parser = argparse.ArgumentParser(description="파일 변경 이벤트를 rag-index-worker로 보낸다")
    parser.add_argument("type", choices=("upsert", "delete", "move"))
    parser.add_argument("paths", nargs="+", help="폴더 기준 상대 경로 (move는 옛·새 경로)")
    parser.add_argument("--version", type=int, help="파일 버전 (기본: 지금 시각 ns)")
    args = parser.parse_args()
    if args.type == "move" and len(args.paths) != 2:
        parser.error("move는 옛 경로와 새 경로 두 개를 받습니다")
    version = time.time_ns() if args.version is None else args.version
    try:
        # 보내기 전에 받는 쪽과 같은 검사를 거친다 (폴더 밖 경로 등)
        items = [FileEvent.parse(e.to_message()) for e in events(args.type, args.paths, version)]
    except ValueError as e:
        parser.error(str(e))
    asyncio.run(publish(items))
    for event in items:
        print(f"보냄: {event.type} {event.source} v{event.version}")


if __name__ == "__main__":
    main()
