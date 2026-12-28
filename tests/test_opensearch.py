"""OpenSearch 어댑터. 서버가 필요한 것은 OPENSEARCH_TEST_URL이 있을 때만 돈다.

저장·검색 동작 자체는 tests/test_store.py가 Chroma와 똑같은 테스트로 확인한다.
"""

import os
import uuid

import pytest

from playground.rag import opensearch

SERVER = os.getenv("OPENSEARCH_TEST_URL")
needs_server = pytest.mark.skipif(not SERVER, reason="OPENSEARCH_TEST_URL이 없음")


class Cosine:
    @staticmethod
    def default_space() -> str:
        return "cosine"


@pytest.mark.parametrize(
    "where, filters",
    [
        (None, []),
        ({"folder": "/d"}, [{"term": {"folder": "/d"}}]),
        (
            {"$and": [{"folder": "/d"}, {"source": "a.md"}]},
            [{"term": {"folder": "/d"}}, {"term": {"source": "a.md"}}],
        ),
        ({"source": {"$in": ["a", "b"]}}, [{"terms": {"source": ["a", "b"]}}]),
        (
            {"source": {"$nin": ["a"]}},
            [{"bool": {"must_not": {"terms": {"source": ["a"]}}}}],
        ),
    ],
)
def test_조건을_OpenSearch_필터로_옮긴다(where, filters):
    assert opensearch._filters(where) == filters


def test_모르는_조건은_버리지_않고_실패한다():
    with pytest.raises(ValueError, match="gt"):
        opensearch._filters({"source": {"$gt": "a"}})


def test_연결하지_못하면_켜는_법을_알리고_주소의_비밀번호는_남기지_않는다():
    with pytest.raises(ConnectionError, match="docker compose up") as e:
        opensearch.Client("http://admin:s3cret@127.0.0.1:1", "m")
    assert "s3cret" not in str(e.value) and e.value.__suppress_context__


@pytest.fixture
def client(monkeypatch):
    prefix = f"test-{uuid.uuid4().hex}"
    monkeypatch.setenv("OPENSEARCH_INDEX_PREFIX", prefix)
    client = opensearch.Client(SERVER, "모델/Some_Model")
    yield client
    client._os.indices.delete(index=f"{prefix}-*")


def add(col, **texts: str) -> None:
    col.upsert(
        ids=[*texts],
        embeddings=[[1.0, float(n)] for n in range(len(texts))],
        documents=[*texts.values()],
        metadatas=[{"folder": "", "source": id_, "index": 0} for id_ in texts],
    )


@needs_server
@pytest.mark.parametrize(
    "query, found",
    [
        ("출장비", {"a", "b"}),  # 조사가 붙어도, 붙여 써도. "출장"만 있는 c는 나오지 않는다
        ("출장", {"a", "b", "c"}),
        ("출장비를 정산", {"a", "b"}),
        ("vpn", {"d"}),
        ("에서", set()),  # 조사뿐인 검색어
    ],
)
def test_nori로_조사와_띄어쓰기가_달라도_찾는다(client, query, found):
    col = client.get_or_create_collection("docs", Cosine)
    add(col, a="출장비는 2주 안에", b="출장비정산방법", c="출장 신청", d="VPN에서")
    assert {id_ for id_, *_ in col.match(query, 10)} == found


@needs_server
def test_모델이_다르면_다른_인덱스를_쓴다(client):
    col = client.get_or_create_collection("docs", Cosine)
    assert "-docs-some-model-" in col.index
    add(col, a="연차")
    # 인덱스 이름에 쓸 수 없는 글자만 다른 모델도, 이름이 아주 긴 모델도 섞이지 않는다
    for model in ("모델/Some-Model", "a" * 300):
        other = opensearch.Client(SERVER, model).get_or_create_collection("docs", Cosine)
        assert (col.count(), other.count(), other.get()["ids"]) == (1, 0, [])
        add(other, b="병가")
        assert col.get()["ids"] == ["a"]


@needs_server
def test_한_번에_읽는_수보다_많아도_모두_읽는다(client, monkeypatch):
    monkeypatch.setattr(opensearch, "PAGE", 2)
    col = client.get_or_create_collection("docs", Cosine)
    add(col, a="1", b="2", c="3", d="4", e="5")
    assert col.get()["ids"] == ["a", "b", "c", "d", "e"]


@needs_server
def test_인덱스가_지워져도_매핑을_짐작해_만들지_않는다(client):
    col = client.get_or_create_collection("docs", Cosine)
    add(col, a="연차")
    client._os.indices.delete(index=col.index)
    add(col, a="연차")
    fields = client._os.indices.get_mapping(index=col.index)[col.index]["mappings"]["properties"]
    assert fields["embedding"]["type"] == "knn_vector"


@needs_server
def test_경로가_길어도_저장한다(client):
    col = client.get_or_create_collection("docs", Cosine)
    long = "/깊은 폴더" * 100  # UTF-8로 512바이트가 넘는다
    add(col, **{long: "연차"})
    assert col.get(ids=[long])["ids"] == [long]


@needs_server
def test_저장하지_못하면_이유만_알리고_본문은_남기지_않는다(client):
    col = client.get_or_create_collection("docs", Cosine)
    add(col, a="연차")
    with pytest.raises(RuntimeError, match="저장하지 못했습니다") as e:
        col.upsert(["b"], [[1.0, 2.0, 3.0]], [{"source": "b"}], ["비밀 본문"])
    assert "비밀 본문" not in str(e.value)


@needs_server
def test_없는_문서를_지워도_실패하지_않는다(client):
    col = client.get_or_create_collection("docs", Cosine)
    col.delete(ids=["없음"])
    col.delete(where={"source": "없음"})
    add(col, a="연차")
    col.delete(ids=["없음", "a"])
    assert col.count() == 0
