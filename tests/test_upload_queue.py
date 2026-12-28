"""올린 파일을 큐로 색인하기: 상태, 아웃박스, 중복·순서·실패 (Kafka 대신 메모리로 주고받는다).

KAFKA_TEST=1이면 실제 Kafka(KAFKA_BOOTSTRAP)로도 한 번 끝까지 돌린다.
"""

import asyncio
import os
import uuid

import pytest

from playground.jobs import bus
from playground.rag import acl, opensearch, store, upload_state, upload_worker, uploads
from test_api import files_client
from test_store import FakeEmbedding, temp_store  # noqa: F401  (autouse)


@pytest.fixture(autouse=True)
def queue(tmp_path, monkeypatch, temp_store):  # noqa: F811
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
    monkeypatch.setenv("INDEX_DB", str(tmp_path / "index.db"))
    monkeypatch.setattr(uploads, "queued", lambda: True)  # 색인 코드는 두 저장소에서 같다


def put(name="a.md", text: str | bytes = "출장비 5만원", **options) -> str:
    with uploads.incoming() as received:
        received.write_bytes(text.encode() if isinstance(text, str) else text)
        return uploads.put("kim", name, received, **options)


def deliver() -> list[dict]:
    """중계가 보낼 메시지를 보낸 것으로 하고 돌려준다"""
    messages = []
    for event in upload_state.due():
        messages.append(event.to_message())
        upload_state.sent(event.source, event.version)
    return messages


def work() -> list[str]:
    return [upload_worker.handle(m) for m in deliver()]


def found(query="출장비") -> list[str]:
    return [h.text for h in store.search(query, mode="keyword", scope=acl.scope_for("kim"))]


def states() -> dict[str, str]:
    return {f["name"]: f["state"] for f in uploads.files("kim")}


def later(monkeypatch, seconds: float) -> None:
    now = upload_state.time.time
    monkeypatch.setattr(upload_state.time, "time", lambda: now() + seconds)


def test_올리면_대기했다가_작업자가_색인하면_찾는다():
    assert put() == "queued"
    assert states() == {"a.md": "queued"} and found() == []
    assert work() == ["indexed"]
    assert states() == {"a.md": "done"} and found() == ["출장비 5만원"]
    assert uploads.files("kim")[0]["chunks"] == 1
    assert deliver() == []


def test_같은_메시지가_또_와도_다시_색인하지_않는다():
    put()
    [message] = deliver()
    assert upload_worker.handle(message) == "indexed"
    FakeEmbedding.fail = True
    assert upload_worker.handle(message) == "skipped"
    assert states() == {"a.md": "done"}


def test_색인하는_동안_또_바꾸면_새_것의_상태를_덮지_않는다(monkeypatch):
    put()
    [first] = deliver()
    index = uploads._index

    def changed_meanwhile(path, force=False):
        outcome = index(path, force)
        monkeypatch.setattr(uploads, "_index", index)
        put(text="출장비 6만원", replace=True)
        return outcome

    monkeypatch.setattr(uploads, "_index", changed_meanwhile)
    upload_worker.handle(first)
    assert states() == {"a.md": "queued"}
    assert upload_worker.handle(first) == "skipped"  # 옛 메시지로는 하지 않는다
    assert work() == ["indexed"] and found() == ["출장비 6만원"]


def test_파일을_다_옮기기_전에는_보내지_않고_옮기다_죽으면_나중에_보낸다(monkeypatch):
    put()
    work()

    def killed(*args):
        assert deliver() == []  # 여기서 보내면 작업자가 옛 파일을 보고 끝났다고 적는다
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(uploads.os, "replace", killed)
        with pytest.raises(KeyboardInterrupt):
            put(text="출장비 6만원", replace=True)
    assert deliver() == []
    later(monkeypatch, upload_state.SAVING_SECONDS + 1)
    assert work() == ["indexed"] and found() == ["출장비 5만원"]


def test_파일을_옮기는_사이에_다시_시켜도_새_파일이_색인된다(monkeypatch):
    put()
    work()
    move = os.replace

    def retried_meanwhile(*args):
        assert uploads.retry("kim", "a.md")
        assert work() == ["indexed"]  # 아직 옛 파일이다
        move(*args)

    with monkeypatch.context() as m:
        m.setattr(uploads.os, "replace", retried_meanwhile)
        put(text="출장비 6만원", replace=True)
    assert states() == {"a.md": "queued"}
    assert work() == ["indexed"] and found() == ["출장비 6만원"]


def test_Kafka가_메시지를_잃으면_다시_보낸다(monkeypatch):
    put()
    lost = deliver()
    assert len(lost) == 1 and deliver() == []
    later(monkeypatch, upload_state.RESEND_SECONDS + 1)
    assert deliver() == lost


def test_작업자가_먼저_끝낸_일은_보냈다고_적어도_되살아나지_않는다(monkeypatch):
    put()
    [event] = upload_state.due()
    upload_worker.handle(event.to_message())
    upload_state.sent(event.source, event.version)
    later(monkeypatch, upload_state.RESEND_SECONDS + 1)
    assert deliver() == []


def test_지우면_작업자를_기다리지_않고_바로_사라진다():
    put()
    work()
    assert uploads.remove("kim", "a.md")
    assert states() == {} and found() == []
    assert work() == ["deleted"]
    assert upload_state.of(uploads.home("kim")) == {}


def test_색인하는_동안_지운_파일은_도로_들어가도_다시_빠진다(monkeypatch):
    put()
    [message] = deliver()
    read = uploads.index_events._read

    def removed_meanwhile(root, source):
        pages = read(root, source)
        monkeypatch.setattr(uploads.index_events, "_read", read)
        uploads.remove("kim", "a.md")
        return pages

    monkeypatch.setattr(uploads.index_events, "_read", removed_meanwhile)
    upload_worker.handle(message)
    assert work() == ["deleted"] and found() == []


def test_검색_서버가_꺼져_있어도_지울_수_있다(monkeypatch):
    put()
    work()

    def broken(*args):
        raise ConnectionError("꺼짐")

    with monkeypatch.context() as m:
        m.setattr(store, "remove_source", broken)
        assert uploads.remove("kim", "a.md")
    assert work() == ["deleted"] and found() == []


def test_깨진_파일은_실패로_남고_옛_내용은_검색되지_않는다():
    put()
    work()
    put(text=b"\x00\xff\xfe\x00", replace=True)
    assert work() == ["unreadable"] and found() == []
    [file] = uploads.files("kim")
    assert file["state"] == "failed" and "읽을 수 없는" in file["reason"]


def test_계속_실패하면_이유를_남기고_다시_시킬_수_있다(monkeypatch):
    async def no_relay():
        pass

    monkeypatch.setattr(upload_worker, "run_relay", no_relay)
    put()
    [message] = deliver()
    FakeEmbedding.fail = True
    with pytest.raises(RuntimeError):
        upload_worker.handle(message)
    assert states() == {"a.md": "indexing"}
    asyncio.run(upload_worker.on_dead(message, "RuntimeError"))
    assert states() == {"a.md": "failed"} and deliver() == []
    FakeEmbedding.fail = False
    with files_client() as client:  # 익명이라 kim의 파일은 없는 것이다
        assert client.put("/uploads/files/a.md/index").status_code == 404
        assert client.put("/uploads/files/a.exe/index").status_code == 404
    assert uploads.retry("kim", "a.md")
    assert uploads.files("kim")[0]["reason"] is None  # 다시 시키면 옛 이유는 없다
    assert work() == ["indexed"]
    assert states() == {"a.md": "done"}


def test_한꺼번에_다시_시킨다(monkeypatch, capsys):
    for name in ("a.md", "b.md", "c.md"):
        put(name)
    messages = deliver()
    upload_worker.handle(messages[0])
    for message in messages[1:]:
        asyncio.run(upload_worker.on_dead(message, "X"))
    monkeypatch.setattr("sys.argv", ["rag-upload-worker", "--retry-failed"])
    upload_worker.main()
    assert "2개" in capsys.readouterr().out
    assert sorted(m["source"][-4:] for m in deliver()) == ["b.md", "c.md"]


def test_시계가_뒤로_가도_버전은_커진다(monkeypatch):
    first = upload_state.begin("a.md")
    monkeypatch.setattr(upload_state.time, "time_ns", lambda: 1)
    assert upload_state.begin("a.md") == first + 1


def test_오래_대기하면_알린다(monkeypatch):
    put()
    assert not uploads.files("kim")[0]["slow"]
    later(monkeypatch, uploads.SLOW_SECONDS + 1)
    assert uploads.files("kim")[0]["slow"]


def test_중계는_Kafka가_꺼졌다_켜져도_밀린_것을_보낸다(monkeypatch):
    sent, tries = [], []

    class Producer:
        def __init__(self, *args, **kwargs):
            tries.append(1)

        async def __aenter__(self):
            if len(tries) == 1:
                raise ConnectionError("꺼짐")
            return self.publish

        async def __aexit__(self, *args):
            pass

        async def publish(self, message):
            sent.append(message)

    async def no_topic(*args):
        pass

    monkeypatch.setattr(bus, "ensure_topic", no_topic)
    monkeypatch.setattr(bus, "producer", Producer)
    monkeypatch.setattr(upload_worker, "RECONNECT_SECONDS", 0.01)
    monkeypatch.setattr(upload_worker, "POLL_SECONDS", 0.01)
    put()

    async def until_sent():
        task = asyncio.create_task(upload_worker.run_relay())
        async with asyncio.timeout(5):
            while not sent:
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(until_sent())
    assert len(sent) == 1 and len(tries) == 2


def test_HTTP로_올리면_중계가_보내고_앱을_닫으면_멈춘다(monkeypatch):
    log = []

    async def relay():
        try:
            log.append("켬")
            await asyncio.sleep(2)
        except asyncio.CancelledError:
            log.append("끔")

    monkeypatch.setattr(upload_worker, "run_relay", relay)
    with files_client() as client:
        assert client.put("/uploads/files/a.md", content="출장비").json() == {"state": "queued"}
        [file] = client.get("/uploads/files").json()["files"]
        assert file["state"] == "queued" and log == ["켬"]

        def in_use(*args):
            raise PermissionError

        monkeypatch.setattr(uploads.os, "replace", in_use)  # 윈도우: 작업자가 읽고 있는 파일
        assert client.put("/uploads/files/a.md", content="새것").status_code == 409
    assert log == ["켬", "끔"]


@pytest.mark.parametrize(
    "database, how, expected",
    [
        (None, None, True),  # 기본: OpenSearch + 큐
        ("opensearch", "direct", False),
        ("chroma", None, False),
        ("chroma", "queue", None),  # 두 프로세스가 한 폴더를 함께 쓰게 된다
        ("mysql", None, None),
        (None, "kafka", None),
    ],
)
def test_설정(monkeypatch, database, how, expected):
    monkeypatch.undo()
    for name, value in (
        ("SEARCH_DB", database),
        ("UPLOAD_INDEXING", how),
        ("OPENSEARCH_URL", None),
    ):
        monkeypatch.delenv(name, raising=False)
        if value:
            monkeypatch.setenv(name, value)
    if expected is None:
        with pytest.raises(ValueError, match="SEARCH_DB|UPLOAD_INDEXING"):
            uploads.queued()
    else:
        assert uploads.queued() is expected
        assert opensearch.url() == (None if database == "chroma" else "http://localhost:9200")


@pytest.mark.skipif(not os.getenv("KAFKA_TEST"), reason="KAFKA_TEST가 없음")
def test_실제_Kafka로_끝까지(monkeypatch):
    monkeypatch.setenv("UPLOAD_EVENTS_TOPIC", f"test-{uuid.uuid4().hex}")
    monkeypatch.setattr(upload_worker, "GROUP", f"test-{uuid.uuid4().hex}")

    async def until_done():
        tasks = [
            asyncio.create_task(run()) for run in (upload_worker.amain, upload_worker.run_relay)
        ]
        async with asyncio.timeout(60):
            while set(states().values()) != {"done"}:
                assert not tasks[0].done(), tasks[0]
                await asyncio.sleep(0.1)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    for n in range(5):
        put(f"{n}.md", f"출장비 {n}만원")
    asyncio.run(until_done())
    assert len(found()) == 4  # k의 기본값
