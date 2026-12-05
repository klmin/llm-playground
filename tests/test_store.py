"""색인 교체·정리 동작 (임시 폴더의 Chroma와 가짜 임베딩으로, 네트워크 없음)."""

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

from playground.rag import store
from playground.rag.chunking import Chunk
from playground.rag.ingest import ingest


class FakeEmbedding(EmbeddingFunction[Documents]):
    """글자 수와 첫 글자로 만든 2차원 벡터. fail=True면 저장 중 실패를 흉내 낸다."""

    fail = False

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        if FakeEmbedding.fail:
            raise RuntimeError("임베딩 실패")
        return [[float(len(t)), float(ord(t[0]) if t else 0)] for t in input]

    @staticmethod
    def name() -> str:
        return "fake"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "FakeEmbedding":
        return FakeEmbedding()


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(store, "_embedding_function", FakeEmbedding)
    FakeEmbedding.fail = False
    store.collection.cache_clear()
    yield
    store.collection.cache_clear()


def ids(source: str) -> list[str]:
    """source의 청크 번호들 (ID 앞의 폴더 부분은 빼고)."""
    got = store.collection().get(where={"source": source}, include=[])["ids"]
    return sorted(i.split("::", 1)[1] for i in got)


def chunks(source: str, n: int) -> list[Chunk]:
    return [Chunk(f"{source} 내용 {i}", source, i) for i in range(n)]


def test_문서가_짧아지면_남는_청크를_지운다():
    store.replace_source("a.md", chunks("a.md", 3))
    store.replace_source("a.md", chunks("a.md", 1))
    assert ids("a.md") == ["a.md#0"]


def test_빈_문서로_바꾸면_청크가_모두_사라진다():
    store.replace_source("a.md", chunks("a.md", 2))
    store.replace_source("a.md", [])
    assert ids("a.md") == []


def test_저장이_실패해도_기존_색인은_남는다():
    store.replace_source("a.md", chunks("a.md", 2))
    FakeEmbedding.fail = True
    with pytest.raises(RuntimeError):
        store.replace_source("a.md", chunks("a.md", 1))
    assert ids("a.md") == ["a.md#0", "a.md#1"]


def test_폴더에서_지운_문서는_재색인_때_사라진다(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "keep.md").write_text("남는 문서", encoding="utf-8")
    (docs / "gone.md").write_text("지울 문서", encoding="utf-8")
    ingest(docs)
    assert ids("gone.md")

    (docs / "gone.md").unlink()
    ingest(docs)
    assert ids("gone.md") == []
    assert ids("keep.md")


def test_다른_폴더의_문서는_건드리지_않는다(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "x.md").write_text("a 폴더 문서", encoding="utf-8")
    (b / "y.md").write_text("b 폴더 문서", encoding="utf-8")
    ingest(a)
    ingest(b)
    assert ids("x.md")
    assert ids("y.md")


def test_폴더가_다르면_같은_이름의_문서도_따로_저장된다(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "policy.md").write_text("a 폴더의 규정", encoding="utf-8")
    (b / "policy.md").write_text("b 폴더의 규정", encoding="utf-8")
    ingest(a)
    ingest(b)
    docs = store.collection().get(where={"source": "policy.md"})["documents"]
    assert sorted(docs) == ["a 폴더의 규정", "b 폴더의 규정"]

    # 검색 결과의 출처도 폴더까지 달라서 구별된다
    sources = {h.source for h in store.search("규정", k=2)}
    assert sources == {(a / "policy.md").as_posix(), (b / "policy.md").as_posix()}

    # 한쪽을 빈 문서로 재색인해도 다른 폴더의 청크는 남는다
    (a / "policy.md").write_text("", encoding="utf-8")
    ingest(a)
    assert store.collection().get(where={"source": "policy.md"})["documents"] == ["b 폴더의 규정"]
