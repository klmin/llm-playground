"""비동기 작업의 상태를 SQLite에 둔다. API와 작업자(다른 프로세스)가 같은 파일을 본다.

상태 흐름

    queued ─→ running ─┬→ done
                       ├→ failed
                       └→ waiting_approval ─(사람이 답함, API)→ resuming ─(작업자)→ running …

상태는 조건부 UPDATE(transition)로만 바꾼다. "지금 이 상태일 때만" 바꾸므로 같은 메시지가
두 번 와도(Kafka는 최소 한 번 전달) 한 번만 처리된다.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

Status = Literal["queued", "running", "waiting_approval", "resuming", "done", "failed"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    approval TEXT,              -- {"id", "calls"}: 기다리는(또는 마지막으로 받은) 승인
    answer TEXT,
    error TEXT,
    events TEXT NOT NULL DEFAULT '[]',   -- 도구 호출 기록
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_JSON_FIELDS = ("approval", "events")


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    # 두 프로세스가 같이 쓰므로 읽기가 쓰기를 막지 않게 한다
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def create(conn: sqlite3.Connection, question: str) -> dict[str, Any]:
    job_id = str(uuid.uuid4())
    now = _now()
    with conn:
        conn.execute(
            "INSERT INTO jobs (id, question, status, created_at, updated_at)"
            " VALUES (?, ?, 'queued', ?, ?)",
            (job_id, question, now, now),
        )
    job = get(conn, job_id)
    assert job is not None
    return job


def get(conn: sqlite3.Connection, job_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        return None
    job = dict(row)
    for name in _JSON_FIELDS:
        if job[name] is not None:
            job[name] = json.loads(job[name])
    return job


def transition(
    conn: sqlite3.Connection,
    job_id: str,
    *,
    expect: Status,
    to: Status,
    approval_id: str | None = None,
    **fields: Any,
) -> bool:
    """상태가 expect일 때만 to로 바꾼다. 바꿨으면 True.

    approval_id: 주면 기다리는 승인의 id도 같아야 바꾼다
    fields: 같이 바꿀 칸 (approval, answer, error)
    """
    sets = ["status = ?", "updated_at = ?"]
    values: list[Any] = [to, _now()]
    for name, value in fields.items():
        if name not in ("approval", "answer", "error"):
            raise ValueError(f"바꿀 수 없는 칸: {name}")
        sets.append(f"{name} = ?")
        values.append(json.dumps(value, ensure_ascii=False) if name == "approval" else value)
    where = "id = ? AND status = ?"
    values += [job_id, expect]
    if approval_id is not None:
        where += " AND json_extract(approval, '$.id') = ?"
        values.append(approval_id)
    with conn:
        cursor = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE {where}", values)
    return cursor.rowcount == 1


def add_event(conn: sqlite3.Connection, job_id: str, event: dict[str, Any]) -> None:
    with conn:
        conn.execute(
            "UPDATE jobs SET events = json_insert(events, '$[#]', json(?)), updated_at = ?"
            " WHERE id = ?",
            (json.dumps(event, ensure_ascii=False), _now(), job_id),
        )
