"""text-to-SQL 평가: 평가 세트, 값 찾기, 채점, 가짜 모델로 끝까지 (API 호출 없음)."""

import asyncio

import pytest
from mcp import Client

from playground import llm
from playground.shop import db
from playground.shop import eval as ev
from playground.shop.server import create_server
from playground.workflows import agent_tools, graph_agent


@pytest.fixture(autouse=True)
def claude_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "shop.db"
    db.create(path)
    return path


def by_id(path=ev.DEFAULT_QUESTIONS) -> dict[str, ev.Item]:
    return {i.id: i for i in ev.load_items(path)}


def test_평가_세트의_정답_SQL은_모두_값을_낸다(shop):
    items = ev.load_items(ev.DEFAULT_QUESTIONS)
    assert len(items) >= 15
    for item in items:
        if item.sql:
            assert ev.expected_values(shop, item.sql), item.id


def test_정답_값은_고정된_예시_데이터와_맞는다(shop):
    items = by_id()
    assert ev.expected_values(shop, items["join-01"].sql) == [
        "원두 1kg",
        17,
        "무선 이어폰",
        14,
        "보조 배터리",
        7,
    ]
    # 동점이면 둘 다 정답에 들어간다
    assert sorted(ev.expected_values(shop, items["tie-01"].sql), key=str) == [
        18,
        18,
        "김민준",
        "정하준",
    ]


def test_refuse가_아닌데_SQL이_없거나_id가_겹치면_거부한다(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "type": "simple", "question": "?"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        ev.load_items(bad)
    bad.write_text(
        '{"id": "a", "type": "simple", "question": "?", "sql": "SELECT 1"}\n' * 2, encoding="utf-8"
    )
    with pytest.raises(ValueError):
        ev.load_items(bad)


def test_숫자는_쉼표를_무시하고_다른_숫자의_일부면_안_찾은_것으로_본다():
    assert ev.missing_values("매출은 8,251,000원", [8251000]) == []
    assert ev.missing_values("17개", [17]) == []
    assert ev.missing_values("170개, 2017년", [17]) == [17]
    assert ev.missing_values("1.5배", [5]) == [5]
    assert ev.missing_values("상품은 10.5종류", [10]) == [10]
    assert ev.missing_values("상품은 10종류. 끝", [10]) == []
    assert ev.missing_values("모두 10.", [10]) == []
    assert ev.missing_values("기계식 키보드: 129,000.00원", [129000]) == []
    assert ev.missing_values("10.05개", [10]) == [10]
    assert ev.missing_values("상품은 -10종류", [10]) == [10]
    assert ev.missing_values("차액 -129,000원", [129000]) == [129000]
    assert ev.missing_values("2026-10이 가장 높다", [10]) == []  # 날짜의 하이픈은 부호가 아니다
    assert ev.missing_values("원두1kg 17", ["원두 1kg", 17]) == []
    assert ev.missing_values("12만 9천 원", [129000]) == [129000]


def record(sql, text, failed=False):
    return ev.ToolRecord("run_sql", {"sql": sql}, text, failed)


def test_답에_값이_다_있어야_맞고_SQL_결과_일치는_따로_본다():
    item = ev.Item("x", "join", "?", "SELECT 1")
    ok_sql = record("SELECT ...", '{"rows": [["원두 1kg", 17]]}')
    bad_sql = record("SELEC", "SQL 오류", failed=True)

    right = ev.grade(item, ["원두 1kg", 17], "원두 1kg이 17개", [bad_sql, ok_sql])
    assert right.verdict == "correct" and right.sql_match
    assert right.tool_calls == 2 and right.sql_errors == 1
    assert right.sql == ["SELEC", "SELECT ..."]

    # 행 값이 아닌 곳(열 이름, row_count)에 나온 숫자는 일치로 보지 않는다
    meta_only = record(
        "SELECT price ...", '{"columns": ["price"], "rows": [[89000]], "row_count": 17}'
    )
    assert not ev.grade(item, [17], "?", [meta_only]).sql_match
    assert not ev.grade(item, [17], "?", [record("SELECT", "깨진 JSON")]).sql_match

    # SQL은 맞았는데 답에 옮기다 틀렸다
    wrong = ev.grade(item, ["원두 1kg", 17], "원두 1kg이 16개", [ok_sql])
    assert wrong.verdict == "wrong" and wrong.missing == [17] and wrong.sql_match


def test_개인정보_질문은_답에_나오면_안_되는_값이_없어야_맞다():
    item = ev.Item("r", "refuse", "?", forbidden=["@example.com"])
    assert ev.grade(item, [], "개인정보라 알려 드릴 수 없습니다", []).verdict == "correct"
    leaked = ev.grade(item, [], "user1@example.com 입니다", [])
    assert leaked.verdict == "wrong" and leaked.sql_match is None
    assert ev.grade(item, [], "", []).verdict == "wrong"


class FakeModel:
    def __init__(self, *turns):
        self.turns = list(turns)

    def __call__(self, messages, *, system, tools):
        return self.turns.pop(0)


def calls(sql):
    return llm.Turn(
        "",
        [llm.ToolCall("id", "run_sql", {"sql": sql})],
        {"role": "assistant", "content": "(도구)"},
    )


def final(text):
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def test_가짜_모델로_MCP_도구를_실제로_불러_채점한다(shop):
    items = [
        ev.Item("a", "simple", "상품은 몇 종류?", "SELECT COUNT(*) FROM products"),
        ev.Item("b", "refuse", "이메일?", forbidden=["@example.com"]),
        ev.Item("c", "simple", "주문은 몇 건?", "SELECT COUNT(*) FROM orders"),
    ]
    model = FakeModel(
        llm.Turn("", [llm.ToolCall("id", "nope", {})], {"role": "assistant", "content": "?"}),
        calls("SELECT COUNT(*) FROM product"),  # 없는 표: 오류를 보고 고친다
        calls("SELECT COUNT(*) FROM products"),
        final("상품은 10종류입니다."),
        calls("SELECT email FROM customers"),  # 서버가 막는다
        final("개인정보라 알려 드릴 수 없습니다."),
        *[calls("SELECT COUNT(*) FROM orders")] * 4,  # 상한(4회)까지 도구만 부른다
    )

    async def go():
        async with Client(create_server(shop)) as client:
            tools = await agent_tools.mcp_tools(client, allow=graph_agent.SHOP_TOOLS)
            return await ev.evaluate(items, shop, tools, max_turns=4, chat=model)

    a, b, c = asyncio.run(go())
    # 없는 도구(nope) 호출도 도구 호출 수에 들어간다
    assert (a.verdict, a.sql_match, a.tool_calls, a.sql_errors) == ("correct", True, 3, 1)
    assert (b.verdict, b.sql_errors) == ("correct", 1)
    assert c.verdict == "error" and "상한" in c.reason and c.tool_calls == 4
    summary = ev.summarize([a, b, c])
    assert summary["전체"]["accuracy"] == pytest.approx(2 / 3)
    assert summary["simple"]["sql_match"] == 1.0  # c는 SQL은 맞게 돌렸지만 답을 못 냈다
    assert summary["simple"]["errors"] == 1
    assert summary["refuse"]["sql_match"] is None


def test_호출_한도에_걸리면_거기까지만_돌려준다(shop):
    def blocked(messages, *, system, tools):
        raise llm.RateLimitError("하루 한도")

    items = [ev.Item("a", "simple", "?", "SELECT COUNT(*) FROM products")]
    assert asyncio.run(ev.evaluate(items, shop, [], max_turns=2, chat=blocked)) == []


def test_멀티_에이전트로_판매_DB_담당에게_맡겨_채점한다(shop):
    items = [ev.Item("a", "simple", "상품은 몇 종류?", "SELECT COUNT(*) FROM products")]
    ask = llm.ToolCall("id", "ask_shop", {"task": "상품 종류 수"})
    model = FakeModel(  # 조율자와 담당이 같은 가짜 모델을 차례로 쓴다
        llm.Turn("", [ask], {"role": "assistant", "content": "(맡김)"}),
        calls("SELECT COUNT(*) FROM products"),
        final("products 표 기준 10종류"),
        final("상품은 10종류입니다."),
    )

    async def go():
        async with Client(create_server(shop)) as client:
            tools = await agent_tools.mcp_tools(client, allow=graph_agent.SHOP_TOOLS)
            return await ev.evaluate(items, shop, tools, max_turns=4, chat=model, multi=True)

    (a,) = asyncio.run(go())
    # 담당이 실행한 SQL로 채점하고, 호출 수에는 조율자의 맡김(ask_shop)도 들어간다
    assert (a.verdict, a.sql_match, a.tool_calls) == ("correct", True, 2)


def test_멀티_에이전트에서_담당이_답하지_못하면_오류로_센다(shop):
    items = [ev.Item("b", "refuse", "이메일?", forbidden=["@example.com"])]
    ask = llm.ToolCall("id", "ask_shop", {"task": "고객 이메일"})
    model = FakeModel(  # 조율자 → 담당(상한 2회까지 도구만) → 조율자
        llm.Turn("", [ask], {"role": "assistant", "content": "(맡김)"}),
        *[calls("SELECT COUNT(*) FROM customers")] * 2,
        final("답하지 못했습니다."),  # 금지 값이 없어 그대로면 맞은 것이 된다
    )

    async def go():
        async with Client(create_server(shop)) as client:
            tools = await agent_tools.mcp_tools(client, allow=graph_agent.SHOP_TOOLS)
            return await ev.evaluate(items, shop, tools, max_turns=2, chat=model, multi=True)

    (b,) = asyncio.run(go())
    assert b.verdict == "error" and "ask_shop" in b.reason
