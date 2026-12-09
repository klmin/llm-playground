"""DLQ(<topic>.dlq)에 옮겨진 메시지를 보고, 원인을 고친 뒤 다시 넣는다.

    uv run jobs-dlq                    # 목록: 파티션:offset, 이유, 예외 종류, 원래 위치, 메시지
    uv run jobs-dlq --replay 0:3 1:5   # DLQ 파티션 0의 offset 3, 파티션 1의 offset 5를 다시 넣는다

다시 넣을 때 작업 상태를 DLQ로 옮기기 전으로 되돌린다(start → queued, resume → resuming).
그대로 넣으면 작업이 failed라 작업자가 이미 끝난 작업으로 보고 건너뛴다. DLQ로 옮겨진 작업
(오류가 worker.DEAD_LETTERED로 시작)만 되돌린다. 모델 오류 등으로 정상적으로 실패한 작업은
다시 돌리지 않는다.

DLQ로 옮긴 뒤 상태 정리까지 실패하면 작업이 queued·running·resuming에 남는다. 처리 중인 작업과
구별할 수 없으므로, 처리 중인 작업자가 없는 것을 확인한 뒤 --force로 되돌린다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from playground.jobs import bus, store, worker


@dataclass(frozen=True)
class Dead:
    partition: int  # DLQ 레코드 자신의 위치. 원래 위치는 headers의 dlq.partition/offset
    offset: int
    key: str | None
    value: bytes | None  # 값이 null인 메시지(tombstone)도 DLQ로 온다
    headers: dict[str, str]

    @property
    def position(self) -> tuple[int, int]:
        return self.partition, self.offset


async def read_all(timeout_ms: int = 3000) -> list[Dead]:
    """DLQ를 처음부터 끝까지 읽는다. 커밋하지 않는다(그룹 없이 읽어 작업자에 영향이 없다)."""
    from aiokafka import AIOKafkaConsumer, TopicPartition

    name = bus.dlq_topic()
    partitions = await _partitions(name)
    if not partitions:
        return []  # DLQ가 아직 없다(옮긴 적 없음)
    tps = [TopicPartition(name, p) for p in partitions]
    consumer = AIOKafkaConsumer(
        bootstrap_servers=bus.bootstrap(), group_id=None, enable_auto_commit=False
    )
    await consumer.start()
    try:
        consumer.assign(tps)
        await consumer.seek_to_beginning(*tps)
        ends = await consumer.end_offsets(tps)
        out: list[Dead] = []

        async def unread() -> bool:
            return any([await consumer.position(tp) < ends[tp] for tp in tps])

        while await unread():
            batch = await consumer.getmany(timeout_ms=timeout_ms)
            if not batch:
                break
            for records in batch.values():
                for r in records:
                    headers = _headers(r.headers)
                    key = r.key.decode(errors="replace") if r.key else None
                    out.append(Dead(r.partition, r.offset, key, r.value, headers))
        return sorted(out, key=lambda d: d.position)
    finally:
        await consumer.stop()


def _headers(raw: Any) -> dict[str, str]:
    """값이 null인 헤더도 있을 수 있다(bus._dead_letter는 원래 헤더를 그대로 옮긴다)"""
    return {k: "" if v is None else v.decode(errors="replace") for k, v in raw or ()}


async def _partitions(name: str) -> list[int]:
    """토픽의 파티션 번호. 토픽이 없으면 빈 목록 (그룹 없는 consumer는 메타데이터를 받지 않는다)"""
    from aiokafka.admin import AIOKafkaAdminClient

    admin = AIOKafkaAdminClient(bootstrap_servers=bus.bootstrap())
    await admin.start()
    try:
        [info] = await admin.describe_topics([name])
    finally:
        await admin.close()
    if info["error_code"] != 0:  # 3: 없는 토픽
        return []
    return sorted(p["partition"] for p in info["partitions"])


def _message(dead: Dead) -> dict[str, Any] | None:
    try:
        message = json.loads(dead.value)
    except (TypeError, ValueError):
        return None
    return message if isinstance(message, dict) else None


_RESET_TO = {"start": "queued", "resume": "resuming"}


# DLQ로 옮긴 뒤 작업 상태 정리(worker.dead_lettered)까지 실패했다면 작업이 이 상태에 남는다
_IN_PROGRESS = {"start": ("queued", "running"), "resume": ("resuming", "running")}


def _target(message: dict[str, Any]) -> tuple[str, str] | None:
    """(작업 id, 메시지 종류). 다시 넣을 수 없는 꼴이면 None"""
    job_id, kind = message.get("job_id"), message.get("type")
    if not isinstance(job_id, str) or not isinstance(kind, str) or kind not in _RESET_TO:
        return None
    return job_id, kind


def stuck(conn: Any, message: dict[str, Any]) -> str | None:
    """정리에 실패해 진행 중 상태로 남은 작업이면 그 상태. --force로만 되돌린다.

    처리 중인 작업자가 있어도 같은 상태로 보이므로 자동으로 판단하지 않는다.
    """
    target = _target(message)
    if target is None:
        return None
    job_id, kind = target
    job = store.get(conn, job_id)
    if job is None or job["status"] not in _IN_PROGRESS[kind]:
        return None
    if kind == "resume" and (job["approval"] or {}).get("id") != message.get("approval_id"):
        return None  # 다른 승인의 resume이 진행 중이다
    return job["status"]


def reset_job(conn: Any, message: dict[str, Any], *, force: bool = False) -> str | None:
    """DLQ로 옮겨져 failed가 된 작업을 옮기기 전 상태로 되돌린다. 되돌렸으면 그 상태.

    force면 정리에 실패해 진행 중 상태로 남은 작업(stuck)도 되돌린다.
    """
    target = _target(message)
    if target is None:
        return None
    job_id, kind = target
    to = _RESET_TO[kind]
    if force and (status := stuck(conn, message)):
        error = f"{worker.DEAD_LETTERED} (정리 실패를 jobs-dlq --force로 복구)"
        store.transition(conn, job_id, expect=status, to="failed", error=error)
    job = store.get(conn, job_id)
    if job is None or not (job["error"] or "").startswith(worker.DEAD_LETTERED):
        return None
    if to == "resuming":
        # 그 사이 다른 승인을 기다리게 됐다면 되돌리지 않는다
        approval_id = message.get("approval_id")
        if (job["approval"] or {}).get("id") != approval_id:
            return None
    if store.transition(conn, job_id, expect="failed", to=to, error=None):
        return to
    return None


def parse_position(text: str) -> tuple[int, int]:
    """'파티션:offset'. 파티션마다 offset이 0부터라 offset만으로는 한 메시지를 고를 수 없다"""
    partition, sep, offset = text.partition(":")
    if not sep:
        raise argparse.ArgumentTypeError(f"파티션:offset 꼴이어야 합니다: {text}")
    try:
        return int(partition), int(offset)
    except ValueError:
        raise argparse.ArgumentTypeError(f"파티션:offset 꼴이어야 합니다: {text}") from None


def _at(position: tuple[int, int]) -> str:
    return f"{position[0]}:{position[1]}"


async def replay(
    positions: set[tuple[int, int]], db_path: str, *, force: bool = False
) -> list[str]:
    """고른 (파티션, offset)의 메시지를 원래 토픽에 다시 넣는다. 결과 한 줄씩."""
    lines = []
    chosen = [d for d in await read_all() if d.position in positions]
    missing = positions - {d.position for d in chosen}
    lines += [f"{_at(p)}: DLQ에 없음" for p in sorted(missing)]
    async with bus.producer() as publish:
        for dead in chosen:
            at = _at(dead.position)
            message = _message(dead)
            if message is None or _target(message) is None:
                lines.append(f"{at}: 읽을 수 없는 메시지라 다시 넣지 않음")
                continue
            with closing(store.connect(db_path)) as conn:
                to = reset_job(conn, message, force=force)
                status = None if to else stuck(conn, message)
            if status:
                lines.append(
                    f"{at}: 작업이 아직 {status}라 넣지 않음. DLQ로 옮긴 뒤 상태 정리에 실패했을 수"
                    " 있음. 처리 중인 작업자가 없는지 확인한 뒤 --force로 다시 넣으세요"
                )
                continue
            if to is None:
                lines.append(
                    f"{at}: 작업 상태를 되돌릴 수 없어 넣지 않음 (이미 처리됐거나 다른 실패)"
                )
                continue
            try:
                await publish(message)
            except Exception as e:
                # 넣지 못했으면 다시 시도할 수 있게 failed로 되돌린다
                with closing(store.connect(db_path)) as conn:
                    error = f"{worker.DEAD_LETTERED} (다시 넣기 실패)"
                    store.transition(conn, message["job_id"], expect=to, to="failed", error=error)
                lines.append(f"{at}: 넣지 못함 ({type(e).__name__})")
                continue
            lines.append(f"{at}: 다시 넣음 (작업 {message['job_id']} → {to})")
    return lines


def describe(dead: Dead) -> str:
    h = dead.headers
    origin = f"{h.get('dlq.topic')}[{h.get('dlq.partition')}]@{h.get('dlq.offset')}"
    reason = h.get("dlq.reason", "?")
    if h.get("dlq.error_type"):
        reason += f" ({h['dlq.error_type']}, {h.get('dlq.attempts')}회)"
    body = "(null)" if dead.value is None else dead.value[:200].decode(errors="replace")
    return f"{_at(dead.position)}: {reason}  {origin}  {body}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--replay",
        type=parse_position,
        nargs="+",
        metavar="PARTITION:OFFSET",
        help="다시 넣을 DLQ 위치 (목록의 맨 앞)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="상태 정리에 실패해 진행 중으로 남은 작업도 되돌린다 (처리 중인 작업자가 없을 때만)",
    )
    args = parser.parse_args()
    if args.replay:
        for line in asyncio.run(replay(set(args.replay), worker.jobs_db(), force=args.force)):
            print(line)
        return
    deads = asyncio.run(read_all())
    if not deads:
        print(f"{bus.dlq_topic()}: 비어 있음")
    for dead in deads:
        print(describe(dead))


if __name__ == "__main__":
    main()
