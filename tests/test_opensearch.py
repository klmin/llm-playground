"""OpenSearch 어댑터. 서버가 필요한 것은 OPENSEARCH_TEST_URL이 있을 때만 돈다.

저장·검색 동작 자체는 tests/test_store.py가 Chroma와 똑같은 테스트로 확인한다.
"""

import os
import uuid

import pytest

from playground.rag import acl, opensearch, store
from playground.rag.chunking import Chunk
from test_store import FakeEmbedding

SERVER = os.getenv("OPENSEARCH_TEST_URL")
needs_server = pytest.mark.skipif(not SERVER, reason="OPENSEARCH_TEST_URL이 없음")


class Cosine:
    @staticmethod
    def default_space() -> str:
        return "cosine"


NOT_PRIVATE = {"bool": {"must_not": {"term": {"private": True}}}}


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
        (
            {"$or": [{"private": {"$ne": True}}, {"owner": "kim"}]},
            [
                {
                    "bool": {
                        "should": [
                            {"bool": {"filter": [NOT_PRIVATE]}},
                            {"bool": {"filter": [{"term": {"owner": "kim"}}]}},
                        ],
                        "minimum_should_match": 1,
                    }
                }
            ],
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


@pytest.fixture
def files(client, monkeypatch):
    """파일 셋: 출장비가 이름에 있는 pdf, 본문 두 청크에 있는 md, 없는 md"""
    monkeypatch.setenv("SEARCH_DB", "opensearch")
    monkeypatch.setenv("OPENSEARCH_URL", SERVER)
    monkeypatch.setattr(store, "_embedding_function", FakeEmbedding)
    store.reset()
    put("규정/출장비_안내.pdf", "국내는 하루 10만원", "해외는 20만원", page=3, last_page=4)
    put("a.md", "출장비는 <b>2주</b> 안에 정산한다", "출장비 한도")
    put("b.md", "연차는 15일")
    yield
    store.reset()


def put(source: str, *texts: str, **pages: int) -> None:
    store.replace_source(source, [Chunk(t, source, i, **pages) for i, t in enumerate(texts)])


def names(found: dict) -> list[str]:
    return [f["name"] for f in found["files"]]


@needs_server
def test_파일_이름과_본문에서_찾고_파일마다_한_번만_나온다(files):
    found = store.find_files("출장비")
    assert sorted(names(found)) == ["a.md", "출장비_안내.pdf"]
    assert (found["total"], found["types"]) == (2, {"md": 1, "pdf": 1})
    # 이름으로 찾은 파일은 첫 청크를, 쪽 번호와 함께 보여 준다
    [pdf] = [f for f in found["files"] if f["name"].endswith("pdf")]
    assert (pdf["path"], pdf["page"], pdf["last_page"]) == ("규정/출장비_안내.pdf", 3, 4)
    assert pdf["snippets"] == [[{"text": "국내는 하루 10만원", "hit": False}]]


@needs_server
def test_낱말이_이름과_본문에_나뉘어_있어도_찾고_하나라도_없으면_찾지_않는다(files):
    assert names(store.find_files("출장비 해외")) == ["출장비_안내.pdf"]
    assert store.find_files("출장비 연차")["total"] == 0


@needs_server
@pytest.mark.parametrize(
    "text, word",
    [
        ("서류는 매달 낸다", "매달"),  # nori가 버리는 부사
        ("한도는 1인당 3만원", "인당"),  # 숫자에 붙은 말
        ("계약번호 A-2024-031", "2024-031"),
        ("ThinkfreeDrive 안내", "drive"),  # 낱말의 일부
    ],
)
def test_nori가_놓쳐도_글자_그대로_있으면_찾고_표시한다(files, text, word):
    put("d.md", text)
    [file] = store.find_files(word)["files"]
    marked = "".join(p["text"] for p in file["snippets"][0] if p["hit"])
    assert (file["name"], marked.lower()) == ("d.md", word.replace("-", ""))


@needs_server
def test_이름의_일부로도_찾는다(files):
    put("2026예산안_v3.md", "표")
    for word in ("예산", "2026", "예산안_v3", "v3"):
        assert names(store.find_files(word)) == ["2026예산안_v3.md"], word


@needs_server
def test_찾은_낱말을_HTML이_아니라_조각으로_표시한다(files):
    [file] = store.find_files("정산")["files"]
    assert file["snippets"] == [
        [
            {"text": "출장비는 <b>2주</b> 안에 ", "hit": False},
            {"text": "정산", "hit": True},
            {"text": "한다", "hit": False},
        ]
    ]


@needs_server
def test_종류를_골라도_다른_종류의_개수를_센다(files):
    found = store.find_files("출장비", type_="pdf")
    assert names(found) == ["출장비_안내.pdf"]
    assert (found["total"], found["types"]) == (1, {"md": 1, "pdf": 1})
    assert store.find_files("출장비", type_="hwp")["total"] == 0


@needs_server
def test_볼_수_없는_파일은_결과에도_개수에도_없다(files):
    found = store.find_files("출장비", scope=acl.Scope("nin", frozenset({"a.md"})))
    assert (names(found), found["types"]) == (["출장비_안내.pdf"], {"pdf": 1})
    found = store.find_files("출장비", scope=acl.Scope("in", frozenset({"a.md"})))
    assert (names(found), found["types"]) == (["a.md"], {"md": 1})
    assert store.find_files("출장비", scope=acl.Scope("in", frozenset()))["total"] == 0


@needs_server
def test_쪽을_넘기며_모든_파일을_한_번씩_본다(files, monkeypatch):
    monkeypatch.setattr(store, "FILES_PER_PAGE", 2)
    for n in range(3):
        put(f"c{n}.md", "출장비 신청")
    pages = [store.find_files("출장비", page=n) for n in (1, 2, 3, 4)]
    assert [len(p["files"]) for p in pages] == [2, 2, 1, 0]
    assert len({n for p in pages for n in names(p)}) == 5
    assert (pages[0]["total"], pages[0]["pages"]) == (5, 3)
    # 넘겨 볼 수 있는 쪽을 넘으면 전체 개수는 그대로 알리고 쪽만 줄인다
    monkeypatch.setattr(store, "MAX_PAGES", 2)
    found = store.find_files("출장비")
    assert (found["total"], found["pages"], found["limit"]) == (5, 2, 4)


@needs_server
def test_색인하기_전에는_찾은_파일이_없다(client, monkeypatch):
    monkeypatch.setenv("SEARCH_DB", "opensearch")
    monkeypatch.setenv("OPENSEARCH_URL", SERVER)
    monkeypatch.setattr(store, "_embedding_function", FakeEmbedding)
    store.reset()
    found = store.find_files("출장비")
    assert (found["total"], found["pages"], found["types"], found["files"]) == (0, 0, {}, [])
    store.reset()


def test_OpenSearch가_없으면_파일_찾기는_이유를_알린다():
    with pytest.raises(store.NeedsOpenSearch, match="SEARCH_DB"):
        store.find_files("출장비")
