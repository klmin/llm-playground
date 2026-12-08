"""연습용 티켓 저장소 (SQLite). MCP 서버(server.py)가 이 함수들을 도구로 내보낸다.

처음 열 때 표를 만들고 지어낸 예시 티켓 몇 개를 넣는다.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Status = Literal["open", "in_progress", "resolved", "closed"]
Priority = Literal["low", "normal", "high", "urgent"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    priority TEXT NOT NULL DEFAULT 'normal',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER NOT NULL REFERENCES tickets(id),
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

SEED = [
    ("VPN 접속이 자주 끊김", "재택 근무 중 VPN이 30분마다 끊긴다.", "open", "high"),
    ("연차 신청 화면 오류", "연차 신청 버튼을 누르면 500 오류가 난다.", "in_progress", "normal"),
    ("노트북 교체 요청", "배터리가 1시간도 못 간다. 교체 가능한지 문의.", "open", "low"),
    ("보안 교육 수료증 누락", "교육을 들었는데 수료 기록이 없다.", "resolved", "normal"),
]


def connect(path: str | Path) -> sqlite3.Connection:
    """DB를 연다. 표가 없으면 만들고, 비어 있으면 예시 티켓을 넣는다."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0:
        now = _now()
        conn.executemany(
            "INSERT INTO tickets (title, description, status, priority, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [(*row, now, now) for row in SEED],
        )
        conn.commit()
    return conn


def search(
    conn: sqlite3.Connection, query: str = "", status: Status | None = None, limit: int = 10
) -> list[dict[str, Any]]:
    """제목·내용에 query가 들어간 티켓 (최근 수정 순). status로 거를 수 있다."""
    sql = "SELECT * FROM tickets WHERE (title LIKE ? OR description LIKE ?)"
    pattern = f"%{query}%"
    params: list[Any] = [pattern, pattern]
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY updated_at DESC, id DESC LIMIT ?"
    params.append(limit)
    return [dict(row) for row in conn.execute(sql, params)]


def get(conn: sqlite3.Connection, ticket_id: int) -> dict[str, Any] | None:
    """티켓 하나와 댓글. 없으면 None."""
    row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    if row is None:
        return None
    comments = conn.execute(
        "SELECT body, created_at FROM comments WHERE ticket_id = ? ORDER BY id", (ticket_id,)
    )
    return {**dict(row), "comments": [dict(c) for c in comments]}


def create(
    conn: sqlite3.Connection, title: str, description: str, priority: Priority = "normal"
) -> dict[str, Any]:
    now = _now()
    cur = conn.execute(
        "INSERT INTO tickets (title, description, priority, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (title, description, priority, now, now),
    )
    conn.commit()
    ticket = get(conn, int(cur.lastrowid or 0))
    assert ticket is not None
    return ticket


def update_status(
    conn: sqlite3.Connection, ticket_id: int, status: Status, comment: str = ""
) -> dict[str, Any] | None:
    """상태를 바꾸고 댓글을 남긴다. 티켓이 없으면 None."""
    now = _now()
    cur = conn.execute(
        "UPDATE tickets SET status = ?, updated_at = ? WHERE id = ?", (status, now, ticket_id)
    )
    if cur.rowcount == 0:
        return None
    if comment:
        conn.execute(
            "INSERT INTO comments (ticket_id, body, created_at) VALUES (?, ?, ?)",
            (ticket_id, comment, now),
        )
    conn.commit()
    return get(conn, ticket_id)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
