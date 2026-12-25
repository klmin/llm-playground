"""파일 이벤트 증분 색인: 버전·중복·삭제·내용이 같으면 건너뛰기 (임시 Chroma, 가짜 임베딩)."""

import asyncio
import json
import shutil
from contextlib import closing
from pathlib import Path

import pytest

from playground.rag import index_events, index_worker, isolated, store
from playground.rag.index_events import FileEvent
from test_store import FakeEmbedding

TRAVEL_PDF = Path(__file__).parent / "fixtures" / "travel.pdf"


class CountingEmbedding(FakeEmbedding):
    """임베딩한 글 수를 센다 (다시 임베딩했는지 보려고)"""

    texts = 0

    def __call__(self, input):
        CountingEmbedding.texts += len(input)
        return super().__call__(input)


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(store, "_embedding_function", CountingEmbedding)
    CountingEmbedding.texts = 0
    store.reset()
    yield
    store.reset()


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


@pytest.fixture
def run(docs, tmp_path):
    """이벤트를 차례로 반영하고 결과들을 돌려준다"""
    db = str(tmp_path / "index.db")

    def apply(*events: tuple[str, str, int], **settings) -> list[str]:
        with closing(index_events.connect(db)) as conn:
            return [
                index_events.apply(FileEvent(kind, source, version), docs, conn, **settings)
                for kind, source, version in events
            ]

    return apply


def texts(source: str) -> list[str]:
    got = store.collection().get(where={"source": source}, include=["documents"])
    return got["documents"]


def test_올린_파일만_색인하고_고치면_바뀐_내용으로_바꾼다(docs, run):
    (docs / "a.md").write_text("연차는 15일", encoding="utf-8")
    (docs / "b.md").write_text("건드리지 않은 문서", encoding="utf-8")
    assert run(("upsert", "a.md", 1)) == ["indexed"]
    assert texts("a.md") == ["연차는 15일"] and texts("b.md") == []

    (docs / "a.md").write_text("연차는 20일", encoding="utf-8")
    assert run(("upsert", "a.md", 2)) == ["indexed"]
    assert texts("a.md") == ["연차는 20일"]


def test_지우면_검색에서_바로_사라진다(docs, run):
    (docs / "a.md").write_text("야간 당직 수당", encoding="utf-8")
    run(("upsert", "a.md", 1))
    assert [h.path for h in store.search("당직", mode="keyword")] == ["a.md"]

    (docs / "a.md").unlink()
    assert run(("delete", "a.md", 2)) == ["deleted"]
    assert store.search("당직", mode="keyword") == []


def test_같은_이벤트가_다시_와도_결과가_같다(docs, run):
    (docs / "a.md").write_text("내용", encoding="utf-8")
    assert run(("upsert", "a.md", 1), ("upsert", "a.md", 1)) == ["indexed", "stale"]
    assert texts("a.md") == ["내용"]
    assert CountingEmbedding.texts == 1


def test_늦게_온_옛_delete가_다시_만든_파일을_지우지_않는다(docs, run):
    # 지웠다가 같은 이름으로 다시 올렸는데, 옛 delete가 재전달로 뒤늦게 온 경우
    (docs / "a.md").write_text("다시 올린 내용", encoding="utf-8")
    assert run(("upsert", "a.md", 6), ("delete", "a.md", 5)) == ["indexed", "stale"]
    assert texts("a.md") == ["다시 올린 내용"]


def test_지운_뒤에_늦게_온_옛_upsert가_되살리지_않는다(docs, run):
    (docs / "a.md").write_text("지울 내용", encoding="utf-8")
    run(("upsert", "a.md", 1))
    assert run(("delete", "a.md", 3), ("upsert", "a.md", 2)) == ["deleted", "stale"]
    assert texts("a.md") == []


def test_upsert인데_파일이_없으면_색인에서_뺀다(docs, run):
    (docs / "a.md").write_text("곧 지울 내용", encoding="utf-8")
    run(("upsert", "a.md", 1))
    (docs / "a.md").unlink()  # delete 이벤트가 오기 전에 upsert가 한 번 더 온 경우
    assert run(("upsert", "a.md", 2), ("delete", "a.md", 3)) == ["deleted", "deleted"]
    assert texts("a.md") == []


def test_내용이_같으면_다시_임베딩하지_않는다(docs, run):
    (docs / "a.md").write_text("내용", encoding="utf-8")
    assert run(("upsert", "a.md", 1), ("upsert", "a.md", 2)) == ["indexed", "unchanged"]
    assert CountingEmbedding.texts == 1


def test_장부_기록이_실패한_뒤_내용이_돌아와도_색인을_바로잡는다(docs, run, monkeypatch):
    # A를 반영 → B로 색인을 바꾼 뒤 장부 기록 실패(장부는 A) → 파일이 A로 돌아온 뒤 재전달
    (docs / "a.md").write_text("내용 A", encoding="utf-8")
    run(("upsert", "a.md", 1))
    (docs / "a.md").write_text("내용 B", encoding="utf-8")
    record = index_events._record

    def fail(*args):
        raise OSError("디스크 오류")

    monkeypatch.setattr(index_events, "_record", fail)
    with pytest.raises(OSError):
        run(("upsert", "a.md", 2))
    assert texts("a.md") == ["내용 B"]

    monkeypatch.setattr(index_events, "_record", record)
    (docs / "a.md").write_text("내용 A", encoding="utf-8")
    assert run(("upsert", "a.md", 2)) == ["indexed"]
    assert texts("a.md") == ["내용 A"]


def test_예전_청크를_지우다_실패하면_재시도에서_마저_지운다(docs, run, monkeypatch):
    (docs / "a.md").write_text("가나다라마바사 " * 10, encoding="utf-8")
    run(("upsert", "a.md", 1), size=30, overlap=5)
    assert len(texts("a.md")) > 1
    (docs / "a.md").write_text("짧아짐", encoding="utf-8")
    col = store.collection()
    delete = col.delete

    def fail(*args, **kwargs):
        raise OSError("삭제 실패")

    monkeypatch.setattr(col, "delete", fail)
    with pytest.raises(OSError):
        run(("upsert", "a.md", 2), size=30, overlap=5)  # 새 청크는 저장, 예전 청크는 남음
    assert len(texts("a.md")) > 1

    monkeypatch.setattr(col, "delete", delete)
    assert run(("upsert", "a.md", 2), size=30, overlap=5) == ["indexed"]
    assert texts("a.md") == ["짧아짐"]


def test_청크_설정이_바뀌면_내용이_같아도_다시_색인한다(docs, run):
    (docs / "a.md").write_text("가나다라마바사 " * 10, encoding="utf-8")
    run(("upsert", "a.md", 1))
    assert run(("upsert", "a.md", 2), size=30, overlap=5) == ["indexed"]
    assert len(texts("a.md")) > 1


def test_장부에_있어도_청크가_없으면_다시_색인한다(docs, run):
    (docs / "a.md").write_text("내용", encoding="utf-8")
    run(("upsert", "a.md", 1))
    store.remove_source("a.md", docs.resolve().as_posix())  # 색인을 지우고 새로 만든 경우
    assert run(("upsert", "a.md", 2)) == ["indexed"]
    assert texts("a.md") == ["내용"]


def test_이동은_옛_경로를_빼고_새_경로를_넣는다(docs, run):
    (docs / "new.md").write_text("옮긴 문서", encoding="utf-8")
    run(("upsert", "old.md", 1))  # 그때는 old.md였다고 치고 장부만 남긴다
    sent = index_worker.events("move", ["old.md", "new.md"], 2)
    assert [e.to_message() for e in sent] == [
        {"type": "delete", "source": "old.md", "version": 2},
        {"type": "upsert", "source": "new.md", "version": 2},
    ]
    assert run(*((e.type, e.source, e.version) for e in sent)) == ["deleted", "indexed"]
    assert texts("new.md") == ["옮긴 문서"]


def test_색인하지_않는_파일_종류는_건너뛴다(docs, run):
    (docs / "a.png").write_bytes(b"\x89PNG")
    assert run(("upsert", "a.png", 1)) == ["ignored"]


def test_PDF는_쪽_번호와_함께_색인하고_같은_내용이면_건너뛴다(docs, run):
    shutil.copy(TRAVEL_PDF, docs / "travel.pdf")
    assert run(("upsert", "travel.pdf", 1), ("upsert", "travel.pdf", 2)) == [
        "indexed",
        "unchanged",
    ]
    got = store.collection().get(where={"source": "travel.pdf"}, include=["metadatas"])
    # 짧은 두 쪽이라 쪽을 이어 청크 하나가 된다
    assert [(m["page"], m["last_page"]) for m in got["metadatas"]] == [(1, 2)]


def test_쪽_있는_문서의_청킹_방식이_바뀌면_PDF만_fingerprint가_바뀐다(monkeypatch):
    from playground.rag.chunking import Page

    pdf, md = [Page("가", 1), Page("나", 2)], [Page("가나")]
    before = index_events.fingerprint(pdf, 400, 80), index_events.fingerprint(md, 400, 80)
    monkeypatch.setattr(index_events, "PAGED_CHUNKING", index_events.PAGED_CHUNKING + 1)
    after = index_events.fingerprint(pdf, 400, 80), index_events.fingerprint(md, 400, 80)
    assert before[0] != after[0] and before[1] == after[1]


def test_색인_방식이_바뀌면_내용이_같은_문서도_다시_색인한다(docs, run, monkeypatch):
    (docs / "a.md").write_text("그대로", encoding="utf-8")
    assert run(("upsert", "a.md", 1), ("upsert", "a.md", 2)) == ["indexed", "unchanged"]
    monkeypatch.setattr(index_events, "INDEXING", index_events.INDEXING + 1)
    assert run(("upsert", "a.md", 3)) == ["indexed"]


def test_읽지_못하게_바뀐_파일은_옛_내용을_빼고_고치면_다시_색인한다(docs, run):
    shutil.copy(TRAVEL_PDF, docs / "travel.pdf")
    run(("upsert", "travel.pdf", 1))
    (docs / "travel.pdf").write_bytes(b"%PDF-1.7 broken")
    assert run(("upsert", "travel.pdf", 2)) == ["unreadable"]
    assert texts("travel.pdf") == []  # 옛 내용으로 답하지 않는다
    shutil.copy(TRAVEL_PDF, docs / "travel.pdf")
    assert run(("upsert", "travel.pdf", 1), ("upsert", "travel.pdf", 3)) == ["stale", "indexed"]


def test_상한을_넘게_커진_파일은_옛_내용도_뺀다(docs, run, monkeypatch):
    (docs / "a.md").write_text("작은 문서", encoding="utf-8")
    run(("upsert", "a.md", 1))
    (docs / "a.md").write_text("큰 문서 " * 1000, encoding="utf-8")
    monkeypatch.setenv("INGEST_MAX_CHARS", "100")
    assert run(("upsert", "a.md", 2)) == ["unreadable"]
    assert texts("a.md") == []


def test_너무_오래_걸리는_파일은_옛_내용도_뺀다(docs, run, monkeypatch):
    shutil.copy(TRAVEL_PDF, docs / "travel.pdf")
    assert run(("upsert", "travel.pdf", 1)) == ["indexed"]
    monkeypatch.setenv("INGEST_MAX_SECONDS", "0")  # 어떤 파일이든 넘는다
    assert run(("upsert", "travel.pdf", 2)) == ["unreadable"]
    assert texts("travel.pdf") == []
    monkeypatch.delenv("INGEST_MAX_SECONDS")
    assert run(("upsert", "travel.pdf", 3)) == ["indexed"]


@pytest.mark.parametrize("python", ["/bin/false", "/없는/python"])  # 바로 죽음, 실행 파일 없음
def test_파싱_프로세스를_띄우지_못하면_색인을_지우지_않고_실패한다(docs, run, monkeypatch, python):
    # 파일 탓이 아니다. 읽을 수 없는 파일로 보면 색인이 파일마다 지워진다
    shutil.copy(TRAVEL_PDF, docs / "travel.pdf")
    run(("upsert", "travel.pdf", 1))
    isolated._parser.close()
    monkeypatch.setattr(isolated.sys, "executable", python)
    with pytest.raises(RuntimeError, match="띄우지 못했습니다"):
        run(("upsert", "travel.pdf", 2))
    assert texts("travel.pdf") != []


def test_폴더_밖을_가리키는_링크는_색인하지_않는다(docs, run, tmp_path):
    (tmp_path / "secret.md").write_text("비밀", encoding="utf-8")
    (docs / "link.md").symlink_to(tmp_path / "secret.md")
    assert run(("upsert", "link.md", 1)) == ["unreadable"]
    assert texts("link.md") == []


def test_폴더_밖을_가리키게_바뀐_파일은_옛_내용을_뺀다(docs, run, tmp_path):
    (docs / "a.md").write_text("예전 내용", encoding="utf-8")
    run(("upsert", "a.md", 1))
    (tmp_path / "secret.md").write_text("비밀", encoding="utf-8")
    (docs / "a.md").unlink()
    (docs / "a.md").symlink_to(tmp_path / "secret.md")
    assert run(("upsert", "a.md", 2)) == ["unreadable"]
    assert texts("a.md") == []


@pytest.mark.parametrize(
    "message",
    [
        [],
        {"type": "rename", "source": "a.md", "version": 1},
        {"type": "upsert", "source": "../secret.md", "version": 1},
        {"type": "upsert", "source": "/etc/passwd", "version": 1},
        {"type": "upsert", "source": "a\\..\\..\\b.md", "version": 1},
        {"type": "upsert", "source": "", "version": 1},
        {"type": "upsert", "source": "a.md", "version": -1},
        {"type": "upsert", "source": "a.md", "version": True},
        {"type": "upsert", "source": "a.md", "version": "1"},
        {"type": "upsert", "source": "a.md"},
    ],
)
def test_잘못된_이벤트는_ValueError(message):
    with pytest.raises(ValueError):
        FileEvent.parse(message)


@pytest.mark.parametrize("kind", index_events.KINDS)
def test_이벤트를_JSON으로_주고받아도_같다(kind):
    event = FileEvent(kind, "policies/leave.md", 7)
    assert FileEvent.parse(json.loads(json.dumps(event.to_message()))) == event


def test_작업자는_메시지를_반영하고_결과를_남긴다(docs, tmp_path):
    (docs / "a.md").write_text("내용", encoding="utf-8")
    db = str(tmp_path / "index.db")
    message = {"type": "upsert", "source": "a.md", "version": 1}
    assert index_worker.handle(message, docs, db) == "indexed"
    assert index_worker.handle(message, docs, db) == "stale"


def test_작업자는_Kafka_메시지를_순서대로_반영한다(docs, tmp_path, monkeypatch):
    (docs / "a.md").write_text("내용", encoding="utf-8")
    monkeypatch.setenv("INDEX_DB", str(tmp_path / "index.db"))
    seen = {}

    async def consume(handle, **kwargs):
        seen.update(kwargs)
        await handle({"type": "upsert", "source": "a.md", "version": 1})
        await handle({"type": "delete", "source": "a.md", "version": 2})

    monkeypatch.setattr(index_worker.bus, "consume", consume)
    asyncio.run(index_worker.amain(docs, 400, 80))
    assert seen == {"name": "file-events", "group": "rag-indexers"}
    assert texts("a.md") == []


# 맞춰 보기: 잃은 이벤트로 어긋난 폴더와 색인을 찾아 sync 이벤트로 고친다


def ledger_version(tmp_path, source: str) -> int | None:
    with closing(index_events.connect(str(tmp_path / "index.db"))) as conn:
        row = conn.execute("SELECT version FROM indexed WHERE source = ?", (source,)).fetchone()
    return row["version"] if row else None


def drift(docs, **settings) -> list[tuple[str, str]]:
    return [(d.source, d.reason) for d in index_events.drift(docs, **settings)]


def test_잃은_이벤트로_어긋난_파일을_찾고_sync로_고친다(docs, run):
    for name in ("same", "edited", "deleted", "broken"):
        (docs / f"{name}.md").write_text(f"{name} 내용", encoding="utf-8")
    run(*((("upsert", f"{n}.md", 1)) for n in ("same", "edited", "deleted", "broken")))
    # 아래 변경은 이벤트 없이 일어났다 (파일 서비스가 못 보냈거나 DLQ로 갔다)
    (docs / "new.md").write_text("새 문서", encoding="utf-8")
    (docs / "edited.md").write_text("고친 내용", encoding="utf-8")
    (docs / "deleted.md").unlink()
    (docs / "broken.md").write_bytes(b"\xff\xfe")
    (docs / "empty.md").write_text("  \n", encoding="utf-8")  # 빈 파일은 청크가 없는 것이 맞다

    found = drift(docs)
    assert found == [
        ("broken.md", "unreadable"),
        ("deleted.md", "gone"),
        ("edited.md", "changed"),
        ("new.md", "missing"),
    ]
    assert texts("edited.md") == ["edited 내용"]  # 맞춰 보기는 색인을 바꾸지 않는다

    outcomes = run(*(("sync", source, 0) for source, _ in found))
    assert outcomes == ["unreadable", "deleted", "indexed", "indexed"]
    assert drift(docs) == []
    assert texts("edited.md") == ["고친 내용"]


def test_sync는_version을_보지_않고_장부의_version도_바꾸지_않는다(docs, run, tmp_path):
    (docs / "a.md").write_text("처음", encoding="utf-8")
    run(("upsert", "a.md", 5))
    (docs / "a.md").write_text("이벤트 없이 고침", encoding="utf-8")
    assert run(("sync", "a.md", 0)) == ["indexed"]  # 0 < 5지만 반영한다
    assert ledger_version(tmp_path, "a.md") == 5
    # 파일 서비스의 다음 이벤트는 그대로 받고, 옛 이벤트는 그대로 거른다
    assert run(("upsert", "a.md", 5), ("upsert", "a.md", 6)) == ["stale", "unchanged"]


def test_sync로_처음_색인한_파일은_어떤_이벤트보다_옛것으로_남긴다(docs, run, tmp_path):
    (docs / "a.md").write_text("내용", encoding="utf-8")
    assert run(("sync", "a.md", 0)) == ["indexed"]
    assert ledger_version(tmp_path, "a.md") == -1
    assert run(("delete", "a.md", 0)) == ["deleted"]  # version 0인 첫 이벤트도 받는다


def test_rag_ingest로_넣은_색인도_내용이_같으면_어긋나지_않는다(docs):
    from playground.rag.ingest import ingest

    (docs / "a.md").write_text("연차 규정", encoding="utf-8")
    ingest(docs)
    assert drift(docs) == []
    # 작업자와 청크 설정이 다르면 모두 어긋나 보인다
    assert drift(docs, size=200, overlap=40) == [("a.md", "changed")]


def test_맞춰_보기_명령은_보내지_않으면_1로_끝나고_보내면_sync_이벤트를_넣는다(
    docs, run, monkeypatch, capsys
):
    sent = []

    async def publish(items):
        sent.extend(items)

    monkeypatch.setattr(index_worker, "publish", publish)
    assert index_worker.reconcile([str(docs)]) == 0
    assert "어긋난 파일 없음" in capsys.readouterr().out

    (docs / "a.md").write_text("내용", encoding="utf-8")
    assert index_worker.reconcile([str(docs)]) == 1
    assert "a.md: 폴더에 있는데 색인에 없음" in capsys.readouterr().out
    assert sent == []
    assert index_worker.reconcile([str(docs), "--send"]) == 0
    assert sent == [FileEvent("sync", "a.md", 0)]


def test_폴더_밖을_가리키게_바뀐_색인_파일은_어긋났다고_하고_sync로_뺀다(docs, run, tmp_path):
    (docs / "a.md").write_text("예전 내용", encoding="utf-8")
    run(("upsert", "a.md", 1))
    (tmp_path / "secret.md").write_text("비밀", encoding="utf-8")
    (docs / "outside.md").symlink_to(tmp_path / "secret.md")  # 색인한 적 없는 링크는 조용히 넘긴다
    (docs / "a.md").unlink()
    (docs / "a.md").symlink_to(tmp_path / "secret.md")
    assert drift(docs) == [("a.md", "unreadable")]
    assert run(("sync", "a.md", 0)) == ["unreadable"]
    assert texts("a.md") == [] and drift(docs) == []


def test_폴더_안_디렉터리_링크_아래로_색인한_파일은_있는_것으로_본다(docs, run):
    (docs / "real").mkdir()
    (docs / "real" / "a.md").write_text("링크 아래 문서", encoding="utf-8")
    (docs / "alias").symlink_to(docs / "real", target_is_directory=True)
    run(("upsert", "alias/a.md", 1))
    assert ("alias/a.md", "gone") not in drift(docs)
