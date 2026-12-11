"""판매 DB MCP 서버. 모델이 스키마를 보고 SQL(SELECT)을 써서 판매 데이터를 묻게 한다.

    uv run shop-mcp          # stdio로 실행 (보통은 에이전트가 직접 띄운다)

DB는 .env의 SHOP_DB (기본 .shop.db). 없으면 예시 데이터로 만든다.
도구는 모두 읽기 전용(readOnlyHint=True)이라 에이전트가 승인 없이 부른다. 그래도 되는 이유는
서버가 쓰기를 막기 때문이다(query.py: 읽기 전용 연결, authorizer, 시간·행 상한, 개인정보 열 차단).
모델이 쓴 SQL을 믿지 않는다.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from playground.shop import db, query

load_dotenv()

READ_ONLY = ToolAnnotations(readOnlyHint=True)


def create_server(db_path: str | Path | None = None) -> MCPServer:
    """db_path의 판매 DB를 도구로 내보내는 서버. 없으면 SHOP_DB 환경 변수."""
    path = db_path or os.getenv("SHOP_DB", ".shop.db")
    db.create(path)  # 표와 예시 데이터를 미리 만든다. 이후 연결은 모두 읽기 전용

    server = MCPServer(
        "shop", instructions="쇼핑몰 판매 DB(SQLite) 읽기 전용 조회", log_level="WARNING"
    )

    @server.tool(annotations=READ_ONLY)
    def list_tables() -> str:
        """판매 DB의 모든 표: 이름, 행 수, 열(이름 타입), 외래 키. SQL을 쓰기 전에 한 번 본다.

        대부분은 이것만 보고 바로 run_sql을 쓰면 된다. hidden 표시된 열은 읽을 수 없다.
        """
        return _dump(query.overview(path))

    @server.tool(annotations=READ_ONLY)
    def describe_table(
        table: Annotated[str, Field(max_length=64, description="표 이름 (list_tables 결과)")],
    ) -> str:
        """표 하나의 열, 외래 키, 예시 3행. 값의 생김새(날짜 형식, 상태 값 등)를 볼 때만 쓴다."""
        info = query.describe(path, table)
        if info is None:
            raise ToolError(f"{table} 표가 없습니다. list_tables로 표 이름을 확인하세요")
        return _dump(info)

    @server.tool(annotations=READ_ONLY)
    def run_sql(
        sql: Annotated[str, Field(min_length=1, max_length=2000, description="SELECT 한 문장")],
    ) -> str:
        """SQLite SELECT 한 문장을 실행한다 (WITH ... SELECT 가능).

        쓰기·PRAGMA·ATTACH는 거부된다. 결과는 최대 50행이라 많으면 GROUP BY나 LIMIT으로 줄인다.
        날짜는 'YYYY-MM-DD' 문자열이다(예: strftime('%Y-%m', ordered_at)).
        오류가 나면 메시지를 보고 SQL을 고쳐 다시 부른다.
        """
        try:
            return _dump(query.run(path, sql))
        except query.QueryError as e:
            # ToolError의 메시지는 그대로 모델에 간다. 고쳐 부를 수 있게 이유를 알린다
            raise ToolError(str(e)) from e

    return server


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


def main() -> None:
    create_server().run()  # 기본 전송 방식은 stdio


if __name__ == "__main__":
    main()
