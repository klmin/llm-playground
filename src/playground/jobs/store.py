"""비동기 작업의 상태를 SQLite에 둔다. API와 작업자(다른 프로세스)가 같은 파일을 본다.

상태 흐름

    queued ─→ running ─┬→ done
                       ├→ failed
                       └→ waiting_approval ─(사람이 답함, API)→ resuming ─(작업자)→ running …

상태는 조건부 UPDATE(transition)로만 바꾼다. "지금 이 상태일 때만" 바꾸므로 같은 메시지가
두 번 와도(Kafka는 최소 한 번 전달) 한 번만 처리된다.

작업 하나는 질문 하나다. 같은 대화로 이어 묻는 질문은 같은 thread_id를 가진 새 작업이 된다
(follow_up). 첫 작업의 thread_id는 자기 id이고, 작업자는 thread_id를 그래프 스레드로 쓴다.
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
    thread_id TEXT,             -- 같은 대화의 작업끼리 같다. 첫 작업은 자기 id
    owner TEXT,                 -- 작업을 넣은 사용자(인증). NULL이면 익명(인증 끔)
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    approval TEXT,              -- {"id", "calls", "read"}: 기다리는(또는 마지막으로 받은) 승인
    answer TEXT,
    error TEXT,
    events TEXT NOT NULL DEFAULT '[]',   -- 도구 호출 기록
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

# 칸이 생기기 전에 만든 DB에 칸을 덧붙인다
_MIGRATIONS = {
    # 그때 작업은 모두 자기 대화의 첫 작업이다
    "thread_id": """
        ALTER TABLE jobs ADD COLUMN thread_id TEXT;
        UPDATE jobs SET thread_id = id WHERE thread_id IS NULL;
    """,
    # 인증 전에 넣은 작업은 익명이다. 인증을 켜면 아무도 그 작업을 볼 수 없다
    "owner": "ALTER TABLE jobs ADD COLUMN owner TEXT;",
}
_INDEX = "CREATE INDEX IF NOT EXISTS jobs_thread ON jobs (thread_id);"

_JSON_FIELDS = ("approval", "events")


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    # 두 프로세스가 같이 쓰므로 읽기가 쓰기를 막지 않게 한다
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    for column, script in _MIGRATIONS.items():
        if column in columns:
            continue
        try:
            conn.executescript(script)
        except sqlite3.OperationalError as e:  # 다른 프로세스가 먼저 덧붙였다
            if "duplicate column" not in str(e):
                raise
    conn.executescript(_INDEX)
    return conn


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def create(conn: sqlite3.Connection, question: str, owner: str | None = None) -> dict[str, Any]:
    """owner가 새 대화를 시작하는 작업"""
    job_id = str(uuid.uuid4())
    with conn:
        _insert(conn, job_id, job_id, question, owner)
    job = get(conn, job_id)
    assert job is not None
    return job


class NotReady(Exception):
    """대화의 마지막 작업이 끝나지(done) 않아 이어 물을 수 없다. latest가 그 작업"""

    def __init__(self, latest: dict[str, Any]) -> None:
        super().__init__(latest["status"])
        self.latest = latest


def follow_up(
    conn: sqlite3.Connection, job_id: str, question: str, owner: str | None = None
) -> dict[str, Any] | None:
    """job_id가 속한 대화에 이어 묻는 새 작업. 없거나 owner의 작업이 아니면 None.

    대화의 마지막 작업이 done일 때만 만든다(아니면 NotReady). 승인을 기다리거나 도는 중인
    대화에 질문을 넣으면 답하지 않은 도구 호출이 남은 채 질문이 붙는다. 실패한 대화는 그래프가
    어디서 멈췄는지 알 수 없어 받지 않는다(새 작업으로 시작한다).
    마지막 작업을 확인하고 넣는 사이에 다른 요청이 끼지 않게 쓰기 잠금(IMMEDIATE)을 먼저 잡는다.
    """
    new_id = str(uuid.uuid4())
    conn.execute("BEGIN IMMEDIATE")
    try:
        job = get(conn, job_id)
        if job is None or job["owner"] != owner:
            conn.rollback()
            return None
        latest = latest_in_thread(conn, job["thread_id"])
        if latest["status"] != "done":
            conn.rollback()
            raise NotReady(latest)
        _insert(conn, new_id, job["thread_id"], question, owner)
        conn.commit()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise
    created = get(conn, new_id)
    assert created is not None
    return created


def latest_in_thread(conn: sqlite3.Connection, thread_id: str) -> dict[str, Any]:
    """대화에서 가장 나중에 넣은 작업 (created_at은 초 단위라 같은 값이 있어 rowid로 가린다)"""
    row = conn.execute(
        "SELECT id FROM jobs WHERE thread_id = ? ORDER BY rowid DESC LIMIT 1", (thread_id,)
    ).fetchone()
    job = get(conn, row[0])
    assert job is not None
    return job


def thread(conn: sqlite3.Connection, thread_id: str) -> list[dict[str, Any]]:
    """대화의 작업들, 넣은 순서대로"""
    rows = conn.execute(
        "SELECT id FROM jobs WHERE thread_id = ? ORDER BY rowid", (thread_id,)
    ).fetchall()
    return [job for (job_id,) in rows if (job := get(conn, job_id)) is not None]


def discard(conn: sqlite3.Connection, job_id: str) -> bool:
    """아직 큐에 넣지 못한(queued) 작업을 지운다. 이어 묻기를 큐에 넣지 못했을 때 쓴다.

    failed로 남기면 그 작업이 대화의 마지막 작업이 되어 대화를 더 이어 갈 수 없다.
    """
    with conn:
        cursor = conn.execute("DELETE FROM jobs WHERE id = ? AND status = 'queued'", (job_id,))
    return cursor.rowcount == 1


def _insert(
    conn: sqlite3.Connection, job_id: str, thread_id: str, question: str, owner: str | None
) -> None:
    now = _now()
    conn.execute(
        "INSERT INTO jobs (id, thread_id, owner, question, status, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, 'queued', ?, ?)",
        (job_id, thread_id, owner, question, now, now),
    )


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
