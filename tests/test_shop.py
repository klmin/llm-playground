"""판매 DB MCP 서버: 읽기 전용 SQL 가드레일과 에이전트 연결 (API 호출 없음)."""

import asyncio
import json
import sqlite3

import pytest
from mcp import Client

from playground.shop import db, query
from playground.shop.server import create_server
from playground.workflows import agent_tools, graph_agent


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "shop.db"
    db.create(path)
    return path


def counts(path) -> dict[str, int]:
    return {t["table"]: t["rows"] for t in query.tables(path)}


def test_예시_데이터는_늘_같다(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    db.create(a)
    db.create(b)
    db.create(a)  # 다시 열어도 두 번 넣지 않는다
    assert counts(a) == counts(b)
    assert counts(a)["orders"] == db.ORDERS
    sql = "SELECT * FROM order_items ORDER BY id"
    assert query.run(a, sql, max_rows=500) == query.run(b, sql, max_rows=500)


def test_SELECT_결과를_열과_행으로_돌려준다(shop):
    result = query.run(
        shop,
        "SELECT category, COUNT(*) AS n FROM products GROUP BY category ORDER BY category",
    )
    assert result["columns"] == ["category", "n"]
    assert ["도서", 2] in result["rows"]
    assert result["truncated"] is False


def test_WITH로_시작하는_조회도_된다(shop):
    result = query.run(shop, "WITH t AS (SELECT price FROM products) SELECT MAX(price) FROM t")
    assert result["rows"] == [[129000]]


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("DELETE FROM orders", "DELETE"),
        ("UPDATE products SET price = 0", "UPDATE"),
        ("INSERT INTO products VALUES (99, 'x', 'y', 1)", "INSERT"),
        ("DROP TABLE orders", "허용되지 않은"),  # 스키마 표(sqlite_master) 쓰기부터 걸린다
        ("CREATE TABLE x (a)", "허용되지 않은"),
        ("/* 조회 */ WITH t AS (SELECT 1) DELETE FROM orders", "DELETE"),
        ("PRAGMA writable_schema = ON", "PRAGMA"),
        ("ATTACH DATABASE 'other.db' AS other", "ATTACH"),
    ],
)
def test_읽기가_아닌_문장은_거부하고_DB는_그대로다(shop, sql, reason):
    before = counts(shop)
    with pytest.raises(query.QueryError, match=reason):
        query.run(shop, sql)
    assert counts(shop) == before


def test_여러_문장은_한_번에_실행하지_않는다(shop):
    with pytest.raises(query.QueryError, match="한 문장"):
        query.run(shop, "SELECT 1; DELETE FROM orders")
    assert counts(shop)["orders"] == db.ORDERS


def test_읽기_전용_연결이라_authorizer가_없어도_쓸_수_없다(shop):
    conn = query.connect(shop)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM orders")
    conn.close()


def test_읽기_전용_연결은_없는_파일을_만들지_않는다(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        query.connect(tmp_path / "없음.db")
    assert not (tmp_path / "없음.db").exists()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM customers",
        "SELECT email FROM customers",
        "SELECT name FROM customers WHERE phone LIKE '010%'",  # 조건으로 짐작하는 것도 막는다
        "SELECT c.email FROM orders o JOIN customers c ON c.id = o.customer_id",
    ],
)
def test_개인정보_열은_읽을_수_없다(shop, sql):
    with pytest.raises(query.QueryError, match="개인정보"):
        query.run(shop, sql)


def test_개인정보_열을_건드리지_않으면_고객_표도_읽는다(shop):
    result = query.run(shop, "SELECT city, COUNT(*) FROM customers GROUP BY city")
    assert sum(n for _, n in result["rows"]) == len(db.CUSTOMERS)


def test_행이_많으면_잘랐다고_알린다(shop):
    result = query.run(shop, "SELECT id FROM orders", max_rows=10)
    assert result["row_count"] == 10
    assert result["truncated"] is True
    assert result["rows"][-1] == [10]


def test_긴_값은_잘라서_돌려준다(shop):
    result = query.run(shop, "SELECT printf('%.500c', 'a')")
    assert len(result["rows"][0][0]) == query.MAX_CELL_CHARS + 1  # 자른 표시 '…'


def test_오래_도는_쿼리는_끊는다(shop, monkeypatch):
    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 0.05)
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT MAX(x) FROM c"
    with pytest.raises(query.QueryError, match="끝나지 않아"):
        query.run(shop, sql)


def test_큰_값을_만드는_쿼리는_거부한다(shop):
    with pytest.raises(query.QueryError, match="too big"):
        query.run(shop, "SELECT zeroblob(100000000)")


@pytest.mark.parametrize("sql", ["", "   ", "SELEC 1", "SELECT * FROM 없는표"])
def test_잘못된_SQL은_이유를_알린다(shop, sql):
    with pytest.raises(query.QueryError):
        query.run(shop, sql)


def test_스키마는_막힌_열을_표시하고_예시에서_가린다(shop):
    info = query.describe(shop, "customers")
    hidden = [c["name"] for c in info["columns"] if "hidden" in c]
    assert hidden == ["email", "phone"]
    for row in info["sample_rows"]:
        assert row[2] is None and row[3] is None
        assert "@" not in json.dumps(row, ensure_ascii=False)
    orders = query.describe(shop, "orders")
    assert orders["foreign_keys"] == [{"column": "customer_id", "references": "customers.id"}]


def test_표_목록은_모든_표의_열과_외래_키를_한_번에_준다(shop):
    info = {t["table"]: t for t in query.overview(shop)}
    assert set(info) == {"customers", "products", "orders", "order_items"}
    assert info["orders"]["rows"] == db.ORDERS
    assert info["orders"]["columns"] == [
        "id INTEGER PK",
        "customer_id INTEGER",
        "ordered_at TEXT",
        "status TEXT",
    ]
    assert sorted(info["order_items"]["foreign_keys"]) == [
        "order_id -> orders.id",
        "product_id -> products.id",
    ]
    hidden = [c for c in info["customers"]["columns"] if "hidden" in c]
    assert hidden == [f"{c} TEXT hidden: {query.HIDDEN_NOTE}" for c in ("email", "phone")]
    assert "@" not in json.dumps(info, ensure_ascii=False)  # 값은 넣지 않는다


def test_없는_표는_None(shop):
    assert query.describe(shop, "sqlite_master") is None
    assert query.describe(shop, 'orders"; DROP TABLE orders; --') is None


# ---------------------------------------------------------------- MCP 서버


def call_tools(path, *calls):
    async def go():
        async with Client(create_server(path)) as client:
            listed = (await client.list_tools()).tools
            results = [await client.call_tool(name, args) for name, args in calls]
            return listed, results

    return asyncio.run(go())


def text(result) -> str:
    return "\n".join(c.text for c in result.content)


def test_MCP_도구는_모두_읽기_전용이다(tmp_path):
    listed, _ = call_tools(tmp_path / "s.db")
    assert {t.name: t.annotations.read_only_hint for t in listed} == {
        "list_tables": True,
        "describe_table": True,
        "run_sql": True,
    }


def test_MCP로_조회하고_거부_이유를_돌려준다(tmp_path):
    _, (tables, described, ok, denied, missing) = call_tools(
        tmp_path / "s.db",
        ("list_tables", {}),
        ("describe_table", {"table": "orders"}),
        ("run_sql", {"sql": "SELECT COUNT(*) FROM orders"}),
        ("run_sql", {"sql": "DELETE FROM orders"}),
        ("describe_table", {"table": "없음"}),
    )
    listed_tables = json.loads(text(tables))
    assert all(t["columns"] for t in listed_tables)
    assert {t["table"] for t in listed_tables} == {
        "customers",
        "products",
        "orders",
        "order_items",
    }
    assert json.loads(text(described))["table"] == "orders"
    assert json.loads(text(ok))["rows"] == [[db.ORDERS]]
    assert denied.is_error and "DELETE" in text(denied)
    assert missing.is_error and "list_tables" in text(missing)


def test_에이전트는_판매_DB_도구를_승인_없이_쓴다(tmp_path):
    async def go():
        async with Client(create_server(tmp_path / "s.db")) as client:
            return await agent_tools.mcp_tools(client, allow=graph_agent.SHOP_TOOLS)

    tools = asyncio.run(go())
    assert sorted(t.spec.name for t in tools) == sorted(graph_agent.SHOP_TOOLS)
    assert all(t.read_only for t in tools)
