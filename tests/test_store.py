"""색인 교체·정리 동작 (임시 폴더의 Chroma와 가짜 임베딩으로, 네트워크 없음)."""

import json
import os
import re
import shutil
import uuid
from pathlib import Path

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings
from opensearchpy import OpenSearch

from playground.rag import acl, store
from playground.rag import rerank as reranking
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


OPENSEARCH = os.getenv("OPENSEARCH_TEST_URL")  # 없으면 Chroma로만 돈다
DATABASES = [
    "chroma",
    pytest.param(
        "opensearch",
        marks=pytest.mark.skipif(not OPENSEARCH, reason="OPENSEARCH_TEST_URL이 없음"),
    ),
]


@pytest.fixture(autouse=True, params=DATABASES)
def temp_store(request, tmp_path, monkeypatch, no_opensearch):
    """모든 테스트를 두 저장소에서 똑같이 돌린다"""
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    prefix = f"test-{uuid.uuid4().hex}"
    if request.param == "opensearch":
        monkeypatch.setenv("SEARCH_DB", "opensearch")
        monkeypatch.setenv("OPENSEARCH_URL", OPENSEARCH)
        monkeypatch.setenv("OPENSEARCH_INDEX_PREFIX", prefix)
    monkeypatch.setattr(store, "_embedding_function", FakeEmbedding)
    FakeEmbedding.fail = False
    store.reset()
    yield request.param
    store.reset()
    if request.param == "opensearch":
        with OpenSearch(OPENSEARCH) as client:
            client.indices.delete(index=f"{prefix}-*")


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


def store_texts(*texts: str) -> None:
    store.replace_source("a.md", [Chunk(t, "a.md", i) for i, t in enumerate(texts)])


def test_키워드_검색은_단어가_겹치는_청크만_돌려준다():
    store_texts("연차는 15일", "병가는 10일", "보안 교육은 매년")
    hits = store.search("보안 교육 언제?", k=4, mode="keyword")
    assert [h.text for h in hits] == ["보안 교육은 매년"]
    assert hits[0].distance is None and hits[0].score > 0
    assert hits[0].index == 2 and hits[0].source == "a.md"


def test_하이브리드는_벡터와_키워드_결과를_합쳐_k개를_돌려준다():
    store_texts("연차는 15일", "병가는 10일", "보안 교육은 매년", "출장비 정산")
    hits = store.search("보안 교육", k=2, mode="hybrid")
    assert len(hits) == 2
    assert len({h.id for h in hits}) == 2  # 같은 청크가 두 번 나오지 않는다
    assert "보안 교육은 매년" in [h.text for h in hits]
    assert all(h.score is not None for h in hits)
    assert hits[0].score >= hits[1].score


def test_k가_청크_수보다_커도_있는_만큼만_돌려준다():
    store_texts("연차는 15일", "병가는 10일")
    for mode in store.SEARCH_MODES:
        assert len(store.search("연차", k=10, mode=mode)) <= 2


def test_빈_색인과_잘못된_검색_방식():
    assert store.search("연차", mode="hybrid") == []
    with pytest.raises(ValueError, match="검색 방식"):
        store.search("연차", mode="bm25")


def test_색인할_때_청크_설정을_남긴다(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("연차 규정 " * 30, encoding="utf-8")
    ingest(docs, size=50, overlap=10)
    assert store.chunk_settings() == [{"size": 50, "overlap": 10}]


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
    assert sources == {store.label(folder.as_posix(), "policy.md") for folder in (a, b)}
    assert len(sources) == 2

    # 한쪽을 빈 문서로 재색인해도 다른 폴더의 청크는 남는다
    (a / "policy.md").write_text("", encoding="utf-8")
    ingest(a)
    assert store.collection().get(where={"source": "policy.md"})["documents"] == ["b 폴더의 규정"]


def test_리랭킹은_후보를_넓게_가져와_다시_고른다(monkeypatch):
    store_texts("연차는 15일", "병가는 10일", "보안 교육은 매년", "출장비 정산")
    seen = {}

    def fake_scores(query, texts):
        seen["n"] = len(texts)
        return [1.0 if "출장" in t else 0.0 for t in texts]

    monkeypatch.setattr(reranking, "cross_encoder_scores", fake_scores)
    hits = store.search("보안 교육", k=1, mode="hybrid", rerank=True)
    assert seen["n"] == 4  # k=1이어도 후보는 있는 만큼(최대 CANDIDATES) 가져온다
    assert [h.text for h in hits] == ["출장비 정산"]
    assert hits[0].score == 1.0


def test_트레이싱을_켜면_검색과_리랭킹_단계가_남는다(monkeypatch, spans):
    store_texts("연차는 15일", "출장비 정산")
    monkeypatch.setattr(reranking, "cross_encoder_scores", lambda q, texts: [0.0] * len(texts))
    store.search("출장", k=1, mode="hybrid", rerank=True)
    found = spans()
    assert found["search"]["langfuse.observation.type"] == "retriever"
    assert json.loads(found["search"]["langfuse.observation.metadata.rerank"]) is True
    assert json.loads(found["rerank"]["langfuse.observation.input"]) == {"candidates": 2}
    output = json.loads(found["search"]["langfuse.observation.output"])
    assert len(output) == 1 and set(output[0]) == {"source", "index", "distance", "score", "text"}


def test_참조_따라가기는_가리킨_문서의_청크를_바로_뒤에_넣는다(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "equip.md").write_text(
        "# 장비 안내 (연습용)\n\n잃어버리면 정보보안 규정 문서를 따른다.", encoding="utf-8"
    )
    (docs / "sec.md").write_text(
        "# 정보보안 규정 (연습용)\n\n1시간 안에 보안팀에 신고한다.", encoding="utf-8"
    )
    (docs / "lunch.md").write_text("# 식당 안내\n\n점심은 12시.", encoding="utf-8")
    ingest(docs)

    plain = store.search("잃어버리면", k=2, mode="keyword", follow_refs=False)
    assert [h.source.rsplit("/", 1)[-1] for h in plain] == ["equip.md"]
    hits = store.search("잃어버리면", k=2, mode="keyword")  # 기본으로 켜져 있다
    assert [h.source.rsplit("/", 1)[-1] for h in hits] == ["equip.md", "sec.md"]
    assert "보안팀" in hits[1].text


RULES = ("분실 신고는 한 시간 안에 보안팀에 한다. 늦으면 접속을 막는다.", "분실 대비 암호")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("분실 신고는", 0),  # 벡터(길이)는 1번, 겹치는 낱말은 0번이 앞선다
        ("컴퓨터 없어짐", 1),  # 겹치는 낱말이 없으면 벡터로
    ],
)
def test_가리킨_문서에서는_벡터와_키워드로_고르고_갈리면_키워드를_따른다(query, expected):
    store.replace_source("sec.md", [Chunk(text, "sec.md", i) for i, text in enumerate(RULES)])
    store.replace_source("other.md", [Chunk("분실 신고는", "other.md", 0)])
    col = store.collection()
    [nearest] = store._vector_search(col, query, 1, {"source": "sec.md"})
    assert nearest.index == 1
    assert store._closest(col, query, {"source": "sec.md"}).index == expected
    assert store._closest(col, query, {"source": "없음.md"}) is None


def test_같은_제목의_문서가_폴더마다_있으면_참조한_청크의_폴더를_따라간다(tmp_path):
    for name, rule in (("a", "1시간 안에 보안팀에 신고"), ("b", "다음 날까지 총무팀에 신고")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "equip.md").write_text(
            f"# 장비 안내 {name}\n\n잃어버리면 정보보안 규정 문서를 따른다.", encoding="utf-8"
        )
        (folder / "sec.md").write_text(f"# 정보보안 규정\n\n{rule}한다.", encoding="utf-8")
        ingest(folder)

    hits = store.search("장비 안내 a", k=2, mode="keyword")
    a = (tmp_path / "a").as_posix()
    assert [h.source for h in hits] == [store.label(a, "equip.md"), store.label(a, "sec.md")]
    assert "보안팀" in hits[1].text


def test_참조_따라가기는_띄어쓰기만_다른_제목도_알아본다(tmp_path):
    # PDF에서 뽑은 문서는 제목과 본문의 띄어쓰기가 빠져 있기도 하다
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "equip.md").write_text(
        "# 장비 안내\n\n잃어버리면정보보안규정문서를따른다.", encoding="utf-8"
    )
    (docs / "sec.md").write_text("# 정보보안 규정\n\n1시간 안에 보안팀에 신고한다.", "utf-8")
    ingest(docs)

    plain = store.search("잃어버리면", k=2, mode="keyword", follow_refs=False)
    assert [h.source.rsplit("/", 1)[-1] for h in plain] == ["equip.md"]
    hits = store.search("잃어버리면", k=2, mode="keyword")
    assert [h.source.rsplit("/", 1)[-1] for h in hits] == ["equip.md", "sec.md"]


def write_docs(folder, **docs: str) -> None:
    folder.mkdir()
    for name, text in docs.items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
    ingest(folder)


def names(hits) -> list[str]:
    return [h.source.rsplit("/", 1)[-1] for h in hits]


HIDE_PROMO = acl.Scope("nin", frozenset({"promo.md"}))


@pytest.mark.parametrize("mode", store.SEARCH_MODES)
def test_권한_범위_밖의_문서는_어느_검색_방식으로도_나오지_않는다(tmp_path, mode):
    write_docs(
        tmp_path / "docs", promo="승진 심사는 3월", leave="휴직 심사는 한 달 전", lunch="점심"
    )
    assert "promo.md" in names(store.search("승진 심사", k=3, mode=mode))
    hits = store.search("승진 심사", k=3, mode=mode, scope=HIDE_PROMO)
    assert "promo.md" not in names(hits) and hits  # 나머지 문서는 그대로 찾는다
    only = store.search("승진 심사", k=3, mode=mode, scope=acl.Scope("in", frozenset({"leave.md"})))
    assert names(only) == ["leave.md"]


def test_리랭킹_후보도_권한_범위_안에서만_가져온다(monkeypatch, tmp_path):
    write_docs(tmp_path / "docs", promo="승진 심사는 3월", leave="휴직 신청", lunch="점심")
    seen = []

    def fake_scores(query, texts):
        seen.extend(texts)
        return [0.0] * len(texts)

    monkeypatch.setattr(reranking, "cross_encoder_scores", fake_scores)
    store.search("승진", k=2, rerank=True, scope=HIDE_PROMO)
    assert seen and not any("승진" in t for t in seen)


def test_볼_수_있는_문서가_가리켜도_볼_수_없는_문서는_따라가지_않는다(tmp_path):
    write_docs(
        tmp_path / "docs",
        leave="# 휴직 안내\n\n휴직 기간은 승진 안내 문서를 따른다.",
        promo="# 승진 안내\n\n휴직 기간은 승진 근무 기간에 넣지 않는다.",
    )
    assert names(store.search("휴직 기간", k=2, mode="keyword")) == ["leave.md", "promo.md"]
    hits = store.search("휴직 기간", k=2, mode="keyword", scope=HIDE_PROMO)
    assert names(hits) == ["leave.md"]


@pytest.mark.parametrize("mode", store.SEARCH_MODES)
def test_고른_파일에서만_찾는다(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    write_docs(tmp_path / "a", promo="승진 심사는 3월", leave="휴직 심사", lunch="점심 심사")
    write_docs(tmp_path / "b", promo="승진 심사는 9월")  # 이름이 같은 다른 폴더의 문서

    def found(*files, scope=None):
        hits = store.search("승진 심사", k=5, mode=mode, files=files, scope=scope)
        return {h.source for h in hits}

    assert found("a/promo.md") == {"a/promo.md"}
    assert found("a/lunch.md", "b/promo.md") == {"a/lunch.md", "b/promo.md"}
    assert found("a/lunch.md", "없음.md") == {"a/lunch.md"}
    assert found("promo.md") == found() == set()  # 없는 문서를 골랐다고 전체에서 찾지 않는다
    # 볼 수 없는 문서는 골라도 나오지 않는다
    assert found("a/promo.md", "a/leave.md", scope=HIDE_PROMO) == {"a/leave.md"}
    assert found("a/promo.md", scope=HIDE_PROMO) == set()


def test_참조_따라가기는_고른_파일_밖으로_나가지_않는다(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_docs(
        tmp_path / "docs",
        leave="# 휴직 안내\n\n휴직 기간은 승진 안내 문서를 따른다.",
        promo="# 승진 안내\n\n근무 기간에 넣지 않는다.",
    )

    def found(*files):
        return names(store.search("따른다", k=2, mode="keyword", files=files))

    assert found("docs/leave.md") == ["leave.md"]
    assert found("docs/leave.md", "docs/promo.md") == ["leave.md", "promo.md"]


def test_볼_수_있는_문서가_없으면_검색하지_않고_빈_결과(tmp_path):
    write_docs(tmp_path / "docs", a="내용")
    assert store.search("내용", scope=acl.Scope("in", frozenset())) == []


def test_가리킨_문서를_볼_수_없으면_같은_제목의_다른_폴더_문서로_바꿔_넣지_않는다(tmp_path):
    write_docs(
        tmp_path / "a",
        leave="# 휴직 안내\n\n휴직 기간은 승진 안내 문서를 따른다.",
        promo="# 승진 안내\n\na 회사: 휴직 기간은 근무 기간에 넣지 않는다.",
    )
    write_docs(tmp_path / "b", other="# 승진 안내\n\nb 회사: 경력은 모두 인정한다.")
    scope = acl.Scope("nin", frozenset({"promo.md"}))  # a의 승진 안내만 막힘 (b는 other.md)
    # "따른다"는 휴직 안내에만 있어, 결과의 둘째 자리는 참조 따라가기로만 채워질 수 있다
    assert names(store.search("따른다", k=2, mode="keyword")) == ["leave.md", "promo.md"]
    hits = store.search("따른다", k=2, mode="keyword", scope=scope)
    assert names(hits) == ["leave.md"]  # 같은 제목의 다른 폴더 규정을 근거로 넣지 않는다
    assert all(h.path for h in hits)  # 색인 폴더 기준 경로가 함께 온다


def test_PDF와_DOCX도_색인하고_PDF는_쪽까지_인용한다(tmp_path, capsys):
    import shutil

    from docx import Document

    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(Path(__file__).parent / "fixtures" / "travel.pdf", docs / "travel.pdf")
    doc = Document()
    doc.add_heading("경조사 규정", level=1)
    doc.add_paragraph("결혼 축하금은 50만 원이다.")
    doc.save(docs / "event.docx")
    ingest(docs)

    # 짧은 두 쪽이라 쪽을 이어 청크 하나가 된다
    [hit] = store.search("해외 출장 숙박비", k=1, mode="keyword")
    assert (hit.page, hit.last_page) == (1, 2) and hit.cited.endswith("travel.pdf p.1-2")
    [hit] = store.search("결혼 축하금", k=1, mode="keyword")
    assert hit.page is None and hit.cited == hit.source and hit.text.startswith("# 경조사 규정")


def test_읽지_못하는_파일은_건너뛰고_예전에_색인한_내용도_지운다(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "ok.md").write_text("남는 문서", encoding="utf-8")
    (docs / "a.docx").write_bytes(b"PK not a zip")
    store.replace_source("a.docx", chunks("a.docx", 2), folder=docs.resolve().as_posix())
    ingest(docs)
    assert ids("a.docx") == [] and ids("ok.md")
    assert "a.docx: 건너뜀" in capsys.readouterr().out


def test_너무_오래_걸리는_파일은_건너뛴다(tmp_path, capsys, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(Path(__file__).parent / "fixtures" / "travel.pdf", docs)
    monkeypatch.setenv("INGEST_MAX_SECONDS", "0")  # 어떤 파일이든 넘는다
    ingest(docs)
    assert "travel.pdf: 건너뜀 (읽는 데 너무 오래 걸립니다" in capsys.readouterr().out


def test_청크의_시작_끝_쪽을_저장하고_쪽을_넘을_때만_인용에_쪽_범위를_보인다():
    chunks = [Chunk("가", "a.pdf", 0, 2, 2), Chunk("나", "a.pdf", 1, 2, 3), Chunk("다", "a.md", 2)]
    chunks.append(Chunk("라", "a.pdf", 3, 4))  # 끝 쪽을 모르면 시작 쪽
    assert [store._page(c) for c in chunks] == [
        {"page": 2, "last_page": 2},
        {"page": 2, "last_page": 3},
        {},
        {"page": 4, "last_page": 4},
    ]
    hits = [store._hit(c.id, c.text, {"source": c.source, **store._page(c)}) for c in chunks]
    assert [h.cited for h in hits] == ["a.pdf p.2", "a.pdf p.2-3", "a.md", "a.pdf p.4"]
    # 끝 쪽을 남기기 전에 색인한 청크
    assert store._hit("x", "마", {"source": "a.pdf", "page": 5}).cited == "a.pdf p.5"


def test_쪽을_넘던_청크가_다시_색인되어_한_쪽에_들어오면_끝_쪽도_바뀐다():
    # upsert는 넘긴 메타데이터 키만 갱신하므로 끝 쪽을 늘 함께 넘겨야 예전 값이 남지 않는다
    store.replace_source("a.pdf", [Chunk("출장 숙박비", "a.pdf", 0, 1, 2)])
    store.replace_source("a.pdf", [Chunk("출장 숙박비", "a.pdf", 0, 1, 1)])
    [hit] = store.search("출장 숙박비", k=1, mode="keyword")
    assert hit.cited == "a.pdf p.1"


FIRST = "연차는 해마다 15일이 생기고 입사한 날을 기준으로 센다고 정해 두었다."
SECOND = "병가는 진단서를 내면 한 해에 10일까지 급여를 받으면서 쓸 수 있다고 한다."
LONG = f"{FIRST} {SECOND}"


def passage_ids() -> list[str]:
    return sorted(store._passages().get(include=[])["ids"])


def test_벡터_검색은_청크의_구절로도_찾고_청크를_돌려준다():
    # 가짜 임베딩은 길이와 첫 글자라, 청크만 보면 길이가 비슷한 1번이 가깝다
    store_texts(LONG, "병" * (len(SECOND) + 5))
    [hit] = store.search(SECOND, k=1, mode="vector")
    assert (hit.text, hit.index, hit.distance) == (LONG, 0, 0)
    assert len(store.search(SECOND, k=5, mode="vector")) == 2  # 구절이 여럿이어도 청크는 한 번


def test_한_청크의_구절이_앞을_채워도_청크를_n개_찾는다():
    # 0번의 구절 다섯이 모두 1번의 구절보다 가깝고, 청크만 보면 2번이 1번보다 가깝다
    near = "병" * (len(SECOND) + 1)
    store_texts("\n".join([SECOND] * 5), f"{FIRST} {near}", "병" * (len(SECOND) + 9))
    hits = store._vector_search(store.collection(), SECOND, 2)
    assert [h.index for h in hits] == [0, 1]


def test_청크_자신이_구절보다_가까우면_청크의_거리를_쓴다():
    store_texts(LONG)
    [hit] = store.search(LONG, k=1, mode="vector")
    assert hit.distance == 0


def test_문서를_바꾸거나_지우면_구절도_따라_바뀐다():
    store.replace_source("b.md", [Chunk(LONG, "b.md", 0)])
    store_texts(LONG, LONG)
    assert len(passage_ids()) == 6
    store_texts(LONG)
    assert passage_ids() == ["::a.md#0/0", "::a.md#0/1", "::b.md#0/0", "::b.md#0/1"]
    store_texts("짧은 글")
    assert passage_ids() == ["::b.md#0/0", "::b.md#0/1"]
    store.remove_source("b.md")
    assert passage_ids() == []


def test_구절이_많아도_저장소가_한_번에_받는_만큼씩_나눠_쓰고_지운다(monkeypatch):
    client = store._client()
    monkeypatch.setattr(client, "get_max_batch_size", lambda: 3)
    calls = []
    for name in ("upsert", "delete"):
        real = getattr(store._passages(), name)

        def counted(ids, real=real, **rest):
            calls.append(len(ids))
            real(ids=ids, **rest)

        monkeypatch.setattr(store._passages(), name, counted)
    store_texts(LONG, LONG)
    assert len(passage_ids()) == 4
    store_texts("짧은 글")
    assert passage_ids() == [] and calls == [3, 1, 3, 1]


def test_구절을_임베딩하다_실패해도_기존_색인은_그대로다(monkeypatch):
    store_texts(LONG)
    before = passage_ids()
    real = store.embed

    def broken(texts):
        if FIRST in texts:
            raise RuntimeError("임베딩 실패")
        return real(texts)

    monkeypatch.setattr(store, "embed", broken)
    with pytest.raises(RuntimeError):
        store_texts(LONG.replace(". ", ".\n"), "새 청크")
    assert ids("a.md") == ["a.md#0"] and passage_ids() == before


def test_구절을_쓰고_청크를_쓰다_실패하면_다_된_문서로_보지_않는다(monkeypatch):
    store.replace_source("a.md", [Chunk("짧은 글", "a.md", 0)], extra={"fingerprint": "옛것"})

    def broken(**_):
        raise RuntimeError("저장 실패")

    monkeypatch.setattr(store.collection(), "upsert", broken)
    new = [Chunk(LONG, "a.md", i) for i in range(2)]
    with pytest.raises(RuntimeError):
        store.replace_source("a.md", new, extra={"fingerprint": "새것"})
    assert store.source_fingerprint("a.md") == "옛것"
    # 1번 청크는 구절만 있고 본문이 없다
    assert [h.text for h in store.search(SECOND, k=5, mode="vector")] == ["짧은 글"]


def test_문서를_지우다_실패하면_청크가_남아_다시_지울_수_있다(monkeypatch):
    store_texts(LONG)

    def broken(**_):
        raise RuntimeError("삭제 실패")

    monkeypatch.setattr(store._passages(), "delete", broken)
    with pytest.raises(RuntimeError):
        store.remove_source("a.md")
    assert ids("a.md") == ["a.md#0"]


def test_구절_없이_색인한_예전_청크도_찾는다():
    store_texts(LONG, "출장비")
    store._passages().delete(ids=passage_ids())
    assert {h.index for h in store.search("출장비", k=2, mode="vector")} == {0, 1}


def test_구절의_거리_함수는_청크_컬렉션을_따른다(temp_store):
    if temp_store != "chroma":
        pytest.skip("예전 버전으로 만든 색인이 있는 것은 Chroma뿐이다")
    store._client().create_collection(
        store.COLLECTION,
        embedding_function=FakeEmbedding(),
        configuration={"hnsw": {"space": "ip"}},
    )
    assert store._passages().configuration["hnsw"]["space"] == "ip"


def test_볼_수_없는_문서의_구절은_다른_청크를_밀어내지_않는다(tmp_path):
    hidden = "\n".join([SECOND] * (store.PASSAGES_PER_CHUNK + 1))
    write_docs(tmp_path / "docs", promo=hidden, leave=LONG, lunch="병" * (len(SECOND) + 5))
    assert names(store.search(SECOND, k=1, mode="vector", scope=HIDE_PROMO)) == ["leave.md"]


THIRD = "출장비는 돌아온 날부터 두 주 안에 영수증을 붙여 시스템에 올려야 받을 수 있다."


def reads(monkeypatch, query: str, **options) -> list[str]:
    """리랭킹 모델이 읽은 글"""
    seen = []
    monkeypatch.setattr(
        reranking, "cross_encoder_scores", lambda q, texts: seen.extend(texts) or [0.0] * len(texts)
    )
    store.search(query, rerank=True, follow_refs=False, **options)
    return seen


def test_리랭킹_모델에는_제목과_질문에_가까운_구절만_본문_순서로_읽힌다(monkeypatch):
    body = "\n".join([FIRST, SECOND, THIRD])
    store_texts("# 휴가 규정\n\n목적", body)
    # 가짜 임베딩으로는 질문과 같은 THIRD가 가장 가깝고 첫 글자가 가까운 것이 FIRST다
    near = min((FIRST, SECOND), key=lambda t: abs(ord(t[0]) - ord(THIRD[0])))
    assert reads(monkeypatch, THIRD, k=1, mode="vector")[0] == f"휴가 규정\n{near} {THIRD}"


def test_구절이_색인과_맞지_않으면_청크를_그대로_읽힌다(monkeypatch):
    store_texts(LONG)
    store._passages().delete(ids=["::a.md#0/1"])
    assert reads(monkeypatch, SECOND, k=1, mode="vector") == [LONG]


def test_제목은_같은_폴더_같은_문서의_첫_청크에서_가져온다(monkeypatch, tmp_path):
    write_docs(tmp_path / "a", rule="# 가 회사\n\n연차 규정")
    write_docs(tmp_path / "b", rule="# 나 회사\n\n연차 규정")
    seen = reads(monkeypatch, "연차", k=2, mode="keyword")
    assert sorted(t.splitlines()[0] for t in seen) == ["가 회사", "나 회사"]


def test_질문은_한_번만_임베딩한다(monkeypatch):
    calls = []
    real = FakeEmbedding.__call__
    monkeypatch.setattr(
        FakeEmbedding, "__call__", lambda self, input: calls.append(input) or real(self, input)
    )
    store_texts(LONG)
    calls.clear()
    reads(monkeypatch, SECOND, k=1, mode="hybrid")
    assert calls == [[SECOND]]


def test_후보가_아닌_청크의_구절이_더_가까워도_후보의_구절을_읽힌다(monkeypatch):
    store.replace_source("promo.md", [Chunk("\n".join([SECOND] * 5), "promo.md", 0)])
    store_texts(f"{LONG}\n{THIRD}")
    [read] = reads(monkeypatch, SECOND, k=1, mode="vector", scope=HIDE_PROMO)
    assert SECOND in read and len(read) < len(f"{LONG}\n{THIRD}")


@pytest.mark.parametrize(
    ("env", "option", "reranked"),
    [
        ("", None, True),  # 정하지 않으면 켠다
        ("0", None, False),
        (" False ", None, False),
        ("1", None, True),
        ("1", False, False),  # 직접 정한 값이 먼저다 (평가는 늘 직접 정한다)
        ("0", True, True),
    ],
)
def test_리랭킹을_정하지_않으면_환경_변수를_따른다(monkeypatch, env, option, reranked):
    monkeypatch.setenv("RERANK", env)
    monkeypatch.setattr(reranking, "ready", lambda: True)
    seen = []
    monkeypatch.setattr(
        reranking, "cross_encoder_scores", lambda q, texts: seen.extend(texts) or [0.0] * len(texts)
    )
    store_texts("연차는 15일")
    store.search("연차", rerank=option)
    assert bool(seen) is reranked


def test_모델이_없으면_기본_검색은_리랭킹_없이_하고_직접_켰으면_알린다(monkeypatch):
    def offline(name):
        raise OSError("받지 못함")

    monkeypatch.setenv("RERANK", "1")
    monkeypatch.setattr(reranking, "_scorer", offline)
    monkeypatch.setattr(reranking, "_failed", {})
    store_texts("연차는 15일")
    assert [h.text for h in store.search("연차")] == ["연차는 15일"]
    with pytest.raises(OSError):  # 평가가 리랭킹한 줄 알고 끈 점수를 내지 않게
        store.search("연차", rerank=True)


def test_환경_변수로_켜면_에이전트의_문서_검색도_리랭킹한다(monkeypatch):
    from playground.workflows import agent

    store_texts("연차는 15일", "출장비 정산")
    monkeypatch.setattr(
        reranking, "cross_encoder_scores", lambda q, ts: [float("출장" in t) for t in ts]
    )
    assert "연차는 15일" in agent.search_docs("연차", k=1)
    monkeypatch.setenv("RERANK", "1")
    monkeypatch.setattr(reranking, "ready", lambda: True)
    assert "출장비 정산" in agent.search_docs("연차", k=1)


def test_출처에_서버의_전체_경로가_나오지_않고_이름이_같은_폴더를_구별한다(tmp_path, monkeypatch):
    for place in ("kim", "lee"):
        folder = tmp_path / place / "규정" / "인사"
        folder.mkdir(parents=True)
        (folder / "a.md").write_text(f"휴가 {place}", encoding="utf-8")
        ingest(folder.parent)
    hits = store.search("휴가", k=2)
    assert len({h.source for h in hits}) == 2
    for h in hits:
        assert re.fullmatch(r"규정~[0-9a-f]{8}/인사/a\.md", h.source)
        assert store.original(h.source).read_text(encoding="utf-8") == h.text
    monkeypatch.chdir(tmp_path)  # 지금 폴더 아래면 상대 경로다
    assert {h.source for h in store.search("휴가", k=2)} == {
        "kim/규정/인사/a.md",
        "lee/규정/인사/a.md",
    }
    assert store.original("lee/규정/인사/a.md").read_text(encoding="utf-8") == "휴가 lee"
    (tmp_path / "lee/규정/인사/a.md").unlink()
    for missing in ("lee/규정/인사/a.md", "인사/a.md", "a.md", "/", "../a.md"):
        assert store.original(missing) is None
