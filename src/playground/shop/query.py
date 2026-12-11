"""모델이 쓴 SQL을 읽기 전용으로 실행한다. text-to-SQL의 가드레일은 여기 모아 둔다.

SQL 문자열을 검사해서 막는 방식(SELECT로 시작하는지 등)은 주석·CTE·대소문자로 쉽게 빠져나간다.
그래서 SQLite가 실제로 하려는 동작을 기준으로 겹겹이 막는다.

1. 읽기 전용으로 연다(mode=ro). 쓰기는 DB 엔진이 거부한다
2. authorizer: 문장을 준비할 때 동작마다 허락을 묻는다. 읽기(SELECT, READ, FUNCTION,
   RECURSIVE)만 허락하고 나머지(INSERT, PRAGMA, ATTACH 등)는 거부. 개인정보 열 읽기도 거부
3. 한 번에 한 문장만 실행한다 (sqlite3.execute가 여러 문장을 거부한다)
4. 시간 상한: 진행 콜백으로 오래 도는 쿼리(끝나지 않는 재귀 CTE 등)를 끊는다
5. 결과 상한: 행은 MAX_ROWS개까지, 값 길이는 MAX_CELL_CHARS까지만 돌려준다
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

MAX_ROWS = 50
MAX_CELL_CHARS = 200
TIMEOUT_SECONDS = 2.0
MAX_VALUE_BYTES = 1_000_000  # 문자열·BLOB 하나의 최대 크기 (zeroblob(1e9) 같은 메모리 폭주 방지)

# 읽지 못하게 막는 열 (표, 열). 목록·스키마 도구에도 이렇게 알린다
HIDDEN_COLUMNS = {("customers", "email"), ("customers", "phone")}
HIDDEN_NOTE = "개인정보라 읽을 수 없음"

_ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


class QueryError(Exception):
    """모델에 그대로 보여 줄 오류. 메시지를 보고 SQL을 고쳐 다시 부르게 한다."""


def connect(path: str | Path) -> sqlite3.Connection:
    """읽기 전용 연결. 파일이 없으면 만들지 않고 실패한다."""
    uri = "file:" + quote(Path(path).as_posix(), safe="/:") + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def run(path: str | Path, sql: str, max_rows: int = MAX_ROWS) -> dict[str, Any]:
    """SELECT 한 문장을 실행해 {"columns", "rows", "row_count", "truncated"}를 돌려준다."""
    sql = sql.strip()
    if not sql:
        raise QueryError("SQL이 비었습니다")
    conn = connect(path)
    try:
        denied: list[str] = []
        conn.set_authorizer(_authorizer(denied))
        deadline = time.monotonic() + TIMEOUT_SECONDS
        # 진행 콜백이 0이 아닌 값을 돌려주면 SQLite가 쿼리를 끊는다(interrupted)
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.ProgrammingError as e:  # 여러 문장 등
            raise QueryError(f"한 번에 SELECT 한 문장만 실행할 수 있습니다 ({e})") from e
        except sqlite3.DatabaseError as e:
            if denied:
                raise QueryError(f"허용되지 않은 동작입니다: {', '.join(denied)}") from e
            if "interrupted" in str(e):
                raise QueryError(
                    f"{TIMEOUT_SECONDS:g}초 안에 끝나지 않아 멈췄습니다. 조건을 좁히세요"
                ) from e
            raise QueryError(f"SQL 오류: {e}") from e
        if cursor.description is None:  # 결과 열이 없는 문장 (허용 목록상 오지 않지만 막아 둔다)
            raise QueryError("SELECT만 실행할 수 있습니다")
        columns = [d[0] for d in cursor.description]
    finally:
        conn.close()
    truncated = len(rows) > max_rows
    return {
        "columns": columns,
        "rows": [[_clip(v) for v in row] for row in rows[:max_rows]],
        "row_count": min(len(rows), max_rows),
        "truncated": truncated,
    }


def _authorizer(denied: list[str]):
    def check(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
        if action not in _ALLOWED:
            denied.append(_ACTION_NAMES.get(action, f"동작 {action}"))
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and (arg1, arg2) in HIDDEN_COLUMNS:
            denied.append(f"{arg1}.{arg2} 읽기(개인정보)")
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return check


# 거부 메시지에 쓸 동작 이름 (sqlite3.SQLITE_INSERT → "INSERT")
_ACTION_NAMES = {
    getattr(sqlite3, f"SQLITE_{name}"): name
    for name in (
        "INSERT UPDATE DELETE CREATE_TABLE CREATE_INDEX CREATE_VIEW CREATE_TRIGGER"
        " CREATE_TEMP_TABLE CREATE_TEMP_INDEX CREATE_TEMP_VIEW CREATE_TEMP_TRIGGER"
        " DROP_TABLE DROP_INDEX DROP_VIEW DROP_TRIGGER DROP_TEMP_TABLE DROP_TEMP_INDEX"
        " DROP_TEMP_VIEW DROP_TEMP_TRIGGER ALTER_TABLE PRAGMA TRANSACTION SAVEPOINT"
        " ATTACH DETACH REINDEX ANALYZE CREATE_VTABLE DROP_VTABLE"
    ).split()
}


def _clip(value: Any) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)}바이트 BLOB>"
    if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
        return value[:MAX_CELL_CHARS] + "…"
    return value


def tables(path: str | Path) -> list[dict[str, Any]]:
    """표 이름과 행 수. SQLite 내부 표는 뺀다."""
    with closing(connect(path)) as conn:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
                " AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        # 이름은 위에서 DB가 알려 준 표 이름만 쓴다(모델 입력이 아니다)
        return [
            {"table": n, "rows": conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]}
            for n in names
        ]


def overview(path: str | Path) -> list[dict[str, Any]]:
    """모든 표의 이름, 행 수, 열, 외래 키를 한 번에. 작은 모델이 표마다 따로 묻지 않게 짧게 쓴다.

    열은 "이름 타입" 문자열(기본 키면 " PK", 개인정보 열이면 " hidden: 이유"를 붙인다),
    외래 키는 "열 -> 표.열" 문자열이다. 예시 행은 넣지 않는다(describe가 준다).
    """
    with closing(connect(path)) as conn:
        result = []
        for t in tables(path):
            name = t["table"]
            columns = [
                f"{c['name']} {c['type']}"
                + (" PK" if c["primary_key"] else "")
                + (f" hidden: {c['hidden']}" if "hidden" in c else "")
                for c in _columns(conn, name)
            ]
            result.append(
                {
                    **t,
                    "columns": columns,
                    "foreign_keys": [
                        f"{fk['column']} -> {fk['references']}" for fk in _foreign_keys(conn, name)
                    ],
                }
            )
        return result


def describe(path: str | Path, table: str) -> dict[str, Any] | None:
    """표의 열(이름, 타입, 기본 키, 막힌 열)과 외래 키, 예시 3행. 없는 표면 None."""
    if table not in {t["table"] for t in tables(path)}:
        return None
    with closing(connect(path)) as conn:
        columns = _columns(conn, table)
        samples = conn.execute(
            f'SELECT {", ".join(_visible(table, columns))} FROM "{table}" LIMIT 3'
        )
        return {
            "table": table,
            "columns": columns,
            "foreign_keys": _foreign_keys(conn, table),
            "sample_rows": [[_clip(v) for v in row] for row in samples],
        }


def _columns(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "type": col_type,
            "primary_key": bool(pk),
            **({"hidden": HIDDEN_NOTE} if (table, name) in HIDDEN_COLUMNS else {}),
        }
        for _, name, col_type, _, _, pk in conn.execute(
            "SELECT * FROM pragma_table_info(?)", (table,)
        )
    ]


def _foreign_keys(conn: sqlite3.Connection, table: str) -> list[dict[str, str]]:
    return [
        {"column": row[3], "references": f"{row[2]}.{row[4]}"}
        for row in conn.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,))
    ]


def _visible(table: str, columns: list[dict[str, Any]]) -> list[str]:
    return [
        f'"{c["name"]}"' if (table, c["name"]) not in HIDDEN_COLUMNS else "NULL" for c in columns
    ]
