"""연습용 쇼핑몰 판매 DB (SQLite). 고객·상품·주문·주문 항목 네 개 표.

처음 만들 때 지어낸 예시 데이터를 넣는다. 난수 시드를 고정해 늘 같은 데이터가 나온다
(질문의 정답을 미리 계산해 둘 수 있게).
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,          -- 개인정보: 서버가 읽기를 막는다
    phone TEXT NOT NULL,          -- 개인정보: 서버가 읽기를 막는다
    city TEXT NOT NULL,
    joined_at TEXT NOT NULL       -- YYYY-MM-DD
);
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price INTEGER NOT NULL        -- 원
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    ordered_at TEXT NOT NULL,     -- YYYY-MM-DD
    status TEXT NOT NULL          -- paid | shipped | cancelled
);
CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price INTEGER NOT NULL   -- 주문 당시 가격(원)
);
"""

CITIES = ["서울", "부산", "대구", "인천", "광주"]
CUSTOMERS = ["김민준", "이서연", "박도윤", "최지우", "정하준", "강서윤", "조은우", "윤지아"]
PRODUCTS = [
    ("무선 이어폰", "전자기기", 89000),
    ("보조 배터리", "전자기기", 32000),
    ("기계식 키보드", "전자기기", 129000),
    ("텀블러", "생활용품", 18000),
    ("수건 세트", "생활용품", 25000),
    ("디퓨저", "생활용품", 22000),
    ("파이썬 입문서", "도서", 28000),
    ("데이터베이스 개론", "도서", 35000),
    ("원두 1kg", "식품", 27000),
    ("견과류 선물 세트", "식품", 39000),
]
# 상품마다 잘 팔리는 정도(가중치). 순위 질문에 답이 갈리게 고르게 하지 않는다
POPULARITY = [9, 6, 2, 7, 3, 2, 4, 1, 8, 3]
STATUSES = ["paid", "shipped", "shipped", "shipped", "cancelled"]
FIRST_DAY = date(2026, 7, 1)
DAYS = 153  # 2026-07-01 ~ 2026-11-30
ORDERS = 120


def create(path: str | Path) -> None:
    """표가 없으면 만들고, 비어 있으면 예시 데이터를 넣는다."""
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 0:
            _seed(conn)
    conn.close()


def _seed(conn: sqlite3.Connection) -> None:
    rng = random.Random(7)
    conn.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                i,
                name,
                f"user{i}@example.com",
                f"010-0000-{i:04d}",
                CITIES[i % len(CITIES)],
                (date(2025, 1, 1) + timedelta(days=37 * i)).isoformat(),
            )
            for i, name in enumerate(CUSTOMERS, start=1)
        ],
    )
    conn.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?)",
        [(i, *p) for i, p in enumerate(PRODUCTS, start=1)],
    )
    item_id = 0
    for order_id in range(1, ORDERS + 1):
        ordered_at = FIRST_DAY + timedelta(days=rng.randrange(DAYS))
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?)",
            (
                order_id,
                rng.randint(1, len(CUSTOMERS)),
                ordered_at.isoformat(),
                rng.choice(STATUSES),
            ),
        )
        picked = rng.sample(range(len(PRODUCTS)), k=rng.randint(1, 3), counts=POPULARITY)
        for index in dict.fromkeys(picked):  # 같은 상품이 두 번 뽑히면 한 줄로
            item_id += 1
            conn.execute(
                "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                (item_id, order_id, index + 1, rng.randint(1, 3), PRODUCTS[index][2]),
            )
