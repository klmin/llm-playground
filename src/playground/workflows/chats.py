"""채팅 대화의 목록: 누구의 것이고 제목이 무엇인지. CHATS_DB(SQLite)에 둔다.

질문과 답은 여기에 적지 않는다. 같은 파일에 있는 그래프의 체크포인트가 원본이고
(graph_agent.history), 두 곳에 적으면 어긋날 수 있다.

쓰는 함수(create, touch, remove)를 이벤트 루프에서 바로 부르지 않는다. 체크포인터가 쓰기 잠금을
쥐고 있으면 그 커밋도 같은 루프를 기다려 서로 막힌다.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

TITLE_CHARS = 100

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,        -- run_id. 그래프의 thread_id로도 쓴다
    owner TEXT,                 -- 시작한 사용자. NULL이면 익명(인증 끔)
    title TEXT NOT NULL,        -- 첫 질문의 앞부분
    provider TEXT NOT NULL,     -- 메시지는 LLM 회사의 형식으로 남아 다른 회사로는 이을 수 없다
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chats_owner ON chats (owner, updated_at);
"""


class Saver(AsyncSqliteSaver):
    """대화의 체크포인트. 라이브러리에 없는 aprune을 더한다"""

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        """대화마다 마지막 체크포인트만 남긴다.

        단계마다 대화 전체를 새로 저장하므로, 그대로 두면 질문 수의 제곱으로 커진다. 이어 갈 때는
        마지막 것만 읽는다. 승인을 기다리는 것도 마지막 체크포인트의 writes에 있다
        """
        if strategy != "keep_latest":
            raise NotImplementedError(strategy)
        async with self.lock:
            for thread_id in thread_ids:
                for table in ("checkpoints", "writes"):
                    await self.conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id < ("
                        " SELECT max(checkpoint_id) FROM checkpoints AS c"
                        f" WHERE c.thread_id = {table}.thread_id"
                        f" AND c.checkpoint_ns = {table}.checkpoint_ns)",
                        (thread_id,),
                    )
            await self.conn.commit()


def path() -> str:
    return os.getenv("CHATS_DB") or ".chats.db"


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path(), timeout=10)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        with conn:
            yield conn


def create(id_: str, owner: str | None, question: str, provider: str) -> None:
    title = " ".join(question.split())[:TITLE_CHARS]
    with _db() as conn:
        conn.execute(
            "INSERT INTO chats VALUES (?, ?, ?, ?, ?)", (id_, owner, title, provider, time.time())
        )


def get(id_: str, owner: str | None) -> dict[str, Any] | None:
    """owner의 대화. 없거나 남의 것이면 None"""
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM chats WHERE id = ? AND owner IS ?", (id_, owner)
        ).fetchone()
    return dict(row) if row else None


def recent(owner: str | None, limit: int = 50) -> list[dict[str, Any]]:
    """owner의 대화. 마지막으로 쓴 것부터"""
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at FROM chats WHERE owner IS ?"
            " ORDER BY updated_at DESC, rowid DESC LIMIT ?",
            (owner, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def touch(id_: str) -> bool:
    """방금 쓴 대화로 표시한다. 그새 지웠으면 False"""
    with _db() as conn:
        return bool(
            conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?", (time.time(), id_)
            ).rowcount
        )


def remove(id_: str) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM chats WHERE id = ?", (id_,))
