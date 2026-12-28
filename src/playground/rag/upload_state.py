"""올린 파일마다 색인이 어디까지 됐는지와, Kafka로 보낼 일 (아웃박스). INDEX_DB에 둔다.

    queued ─→ indexing ─→ done | failed(reason)

파일 저장과 Kafka 전송은 한 트랜잭션으로 묶을 수 없다. 그래서 할 일을 먼저 여기에 적고
(begin), 중계(upload_worker.relay)가 due_at이 지난 것을 보낸다. 어디서 죽어도 줄이 남아 다시 보낸다.

    due_at   begin: 조금 뒤 (파일을 옮기다 죽었을 때를 위해)
             ready: 지금        sent: RESEND 뒤 (Kafka가 메시지를 잃었을 때를 위해)
             finish: 없음 (보낼 일이 끝났다)

같은 일을 두 번 보내도 된다. 끝났거나 새 버전이 온 것은 claim이 거른다.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import Any, Literal

from playground.rag import index_events
from playground.rag.index_events import FileEvent

State = Literal["queued", "indexing", "done", "failed"]
SAVING_SECONDS = 60  # 파일을 옮기는 데 걸릴 수 있는 시간
RESEND_SECONDS = 600

SCHEMA = """
CREATE TABLE IF NOT EXISTS uploads (
    source TEXT PRIMARY KEY,    -- UPLOAD_DIR 기준 경로
    version INTEGER NOT NULL,   -- 바꿀 때마다 커진다
    state TEXT NOT NULL,
    reason TEXT,                -- failed일 때 사람이 읽을 이유
    chunks INTEGER,             -- done일 때. 0이면 글이 없는 파일
    updated_at REAL NOT NULL,
    due_at REAL                 -- 이때가 지나면 Kafka로 보낸다. NULL이면 보낼 것이 없다
);
"""


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    with closing(index_events.connect(index_events.index_db())) as conn:
        conn.executescript(SCHEMA)
        with conn:
            yield conn


def begin(source: str) -> int:
    """source를 바꾸기 전에 할 일을 적는다. 바꾸고 나면 ready를 부른다"""
    return _request(source, SAVING_SECONDS)


def ready(source: str) -> int:
    """지금 있는 파일을 색인하게 한다.

    늘 새 버전을 만든다. 파일을 옮기는 사이에 다른 요청이나 프로세스(--retry-failed)가 끼어들어
    옛 파일로 끝났다고 적었어도, 옮긴 뒤의 파일을 다시 색인하게 된다
    """
    return _request(source, 0)


def _request(source: str, delay: float) -> int:
    now = time.time()
    with _db() as conn:
        [version] = conn.execute(
            "INSERT INTO uploads (source, version, state, updated_at, due_at)"
            " VALUES (?, ?, 'queued', ?, ?)"
            " ON CONFLICT (source) DO UPDATE SET"
            " version = max(version + 1, excluded.version), state = 'queued', reason = NULL,"
            " chunks = NULL, updated_at = excluded.updated_at, due_at = excluded.due_at"
            " RETURNING version",
            (source, time.time_ns(), now, now + delay),
        ).fetchone()
    return version


def sent(source: str, version: int) -> None:
    # 보내는 사이에 작업자가 끝냈으면(due_at이 NULL) 되살리지 않는다
    with _db() as conn:
        conn.execute(
            "UPDATE uploads SET due_at = ? WHERE source = ? AND version = ? AND due_at IS NOT NULL",
            (time.time() + RESEND_SECONDS, source, version),
        )


def due(limit: int = 100) -> list[FileEvent]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT source, version FROM uploads WHERE due_at <= ? ORDER BY due_at LIMIT ?",
            (time.time(), limit),
        ).fetchall()
    return [FileEvent("sync", row["source"], row["version"]) for row in rows]


def claim(source: str, version: int) -> bool:
    """색인을 시작해도 되는지. 이미 끝났거나, 지웠거나, 그새 또 바뀐 것이면 False"""
    with _db() as conn:
        return bool(
            conn.execute(
                "UPDATE uploads SET state = 'indexing', updated_at = ?"
                " WHERE source = ? AND version = ? AND state IN ('queued', 'indexing')",
                (time.time(), source, version),
            ).rowcount
        )


def finish(
    source: str, version: int, state: State, reason: str | None = None, chunks: int | None = None
) -> None:
    """결과를 남긴다. 색인하는 동안 새 버전이 왔으면 그 버전의 상태를 덮지 않는다"""
    with _db() as conn:
        conn.execute(
            "UPDATE uploads SET state = ?, reason = ?, chunks = ?, updated_at = ?, due_at = NULL"
            " WHERE source = ? AND version = ?",
            (state, reason, chunks, time.time(), source, version),
        )


def forget(source: str, version: int) -> None:
    """지운 파일의 줄을 없앤다"""
    with _db() as conn:
        conn.execute("DELETE FROM uploads WHERE source = ? AND version = ?", (source, version))


def failed() -> list[str]:
    with _db() as conn:
        rows = conn.execute("SELECT source FROM uploads WHERE state = 'failed'").fetchall()
    return [row["source"] for row in rows]


def of(folder: str) -> dict[str, dict[str, Any]]:
    """folder(사용자의 폴더 이름)에 있는 파일들의 상태. 파일 이름 → 줄"""
    prefix = f"{folder}/"
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM uploads WHERE substr(source, 1, ?) = ?", (len(prefix), prefix)
        ).fetchall()
    return {row["source"].removeprefix(prefix): dict(row) for row in rows}
