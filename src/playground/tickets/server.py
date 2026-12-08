"""티켓 시스템 MCP 서버. 에이전트(wf-graph)가 stdio로 띄워 도구로 쓴다.

    uv run tickets-mcp          # stdio로 실행 (보통은 에이전트가 직접 띄운다)

DB는 .env의 TICKETS_DB (기본 .tickets.db). 조회 도구는 readOnlyHint=True로 표시해서
에이전트가 사람 승인 없이 부르고, 만들기·바꾸기 도구는 표시하지 않아 승인을 받게 한다.
입력 검증(길이, 허용 값, 비밀값)은 서버가 한다. 에이전트(클라이언트)를 믿지 않는다.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from playground.guardrails import find_secret
from playground.tickets import db

load_dotenv()

READ_ONLY = ToolAnnotations(readOnlyHint=True)
# 쓰기 도구. 지우지는 않는다(destructiveHint=False). readOnlyHint가 아니라 승인을 받는다
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False)

TicketId = Annotated[int, Field(ge=1, description="티켓 번호")]


def create_server(db_path: str | Path | None = None) -> MCPServer:
    """db_path의 티켓 DB를 도구로 내보내는 서버. 없으면 TICKETS_DB 환경 변수."""
    path = db_path or os.getenv("TICKETS_DB", ".tickets.db")
    db.connect(path).close()  # 표와 예시 티켓을 미리 만든다

    def conn() -> closing[sqlite3.Connection]:
        # 동기 도구는 작업 스레드에서 돈다. SQLite 연결은 만든 스레드에서만 쓸 수 있어 호출마다 연다
        return closing(db.connect(path))

    # stdio로 돌 때 INFO 로그가 에이전트 터미널에 섞이지 않게 경고 이상만 남긴다
    server = MCPServer(
        "tickets", instructions="사내 헬프데스크 티켓 조회·생성·상태 변경", log_level="WARNING"
    )

    @server.tool(annotations=READ_ONLY)
    def search_tickets(
        query: Annotated[str, Field(max_length=100, description="제목·내용에서 찾을 말")] = "",
        status: Annotated[db.Status | None, Field(description="이 상태만")] = None,
        limit: Annotated[int, Field(ge=1, le=20, description="최대 개수")] = 10,
    ) -> str:
        """티켓을 찾는다. query가 비면 최근 티켓."""
        with conn() as c:
            return _dump(db.search(c, query, status, limit))

    @server.tool(annotations=READ_ONLY)
    def get_ticket(ticket_id: TicketId) -> str:
        """티켓 하나의 내용과 댓글."""
        with conn() as c:
            return _dump(_found(db.get(c, ticket_id), ticket_id))

    @server.tool(annotations=WRITE)
    def create_ticket(
        title: Annotated[str, Field(min_length=1, max_length=100, description="제목")],
        description: Annotated[str, Field(min_length=1, max_length=2000, description="내용")],
        priority: Annotated[db.Priority, Field(description="우선순위")] = "normal",
    ) -> str:
        """새 티켓을 만든다."""
        _reject_secret(title, description)
        with conn() as c:
            return _dump(db.create(c, title, description, priority))

    @server.tool(annotations=WRITE)
    def update_ticket_status(
        ticket_id: TicketId,
        status: Annotated[db.Status, Field(description="바꿀 상태")],
        comment: Annotated[str, Field(max_length=1000, description="바꾸는 이유")] = "",
    ) -> str:
        """티켓 상태를 바꾸고 이유를 댓글로 남긴다."""
        _reject_secret(comment)
        with conn() as c:
            ticket = db.update_status(c, ticket_id, status, comment)
        return _dump(_found(ticket, ticket_id))

    return server


def _found(ticket: dict[str, Any] | None, ticket_id: int) -> dict[str, Any]:
    if ticket is None:
        # ToolError의 메시지는 그대로 클라이언트(모델)에 전달된다. 다른 예외는 가려진다
        raise ToolError(f"{ticket_id}번 티켓이 없습니다")
    return ticket


def _reject_secret(*texts: str) -> None:
    for text in texts:
        if kind := find_secret(text):
            raise ToolError(f"{kind}처럼 보이는 값이 있어 저장하지 않았습니다. 지우고 다시 쓰세요")


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


def main() -> None:
    create_server().run()  # 기본 전송 방식은 stdio


if __name__ == "__main__":
    main()
