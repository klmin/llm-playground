"""대화 기록: 서버를 다시 띄워도 이어 묻고, 지난 대화를 열고 지운다 (가짜 모델, API 호출 없음)."""

import asyncio
import sqlite3
from contextlib import closing

import aiosqlite
import pytest
from fastapi.testclient import TestClient

from playground import llm
from playground.workflows import api, chats, graph_agent
from playground.workflows.agent_tools import local_tool
from test_api import approve, cited, events, notes, paused, write_note
from test_auth import KEY, bearer
from test_graph_multiturn import FakeModel, calls, final, texts

BUILD = graph_agent.build


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    notes.clear()


def server(monkeypatch, *turns, key=None, model=None) -> TestClient:
    """실제 서버처럼 CHATS_DB에 기록을 남기는 서버. 부를 때마다 새로 띄운 것과 같다"""
    model = model or FakeModel(*turns)

    async def tools(stack):
        return [local_tool(cited), local_tool(write_note, read_only=False)]

    monkeypatch.setattr(graph_agent, "default_tools", tools)
    monkeypatch.setattr(graph_agent, "build", lambda t, **kw: BUILD(t, **kw, chat=model))
    client = TestClient(api.create_app(auth_key=key))
    client.model = model
    return client


def ask(client, question="?", run_id=None, headers=None, **body):
    path = f"/runs/{run_id}/messages" if run_id else "/runs"
    return events(client.post(path, json={"question": question, **body}, headers=headers))


def stored_threads() -> set[str]:
    with closing(sqlite3.connect(chats.path())) as conn:
        return {
            row[0]
            for table in ("checkpoints", "writes")
            for row in conn.execute(f"SELECT DISTINCT thread_id FROM {table}")
        }


def test_서버를_다시_띄워도_대화를_열고_이어_묻는다(monkeypatch):
    look = calls("cited", {"query": "휴가"})
    with server(monkeypatch, look, final("15일")) as client:
        run_id = ask(client, "연차는\n며칠?", files=["a.md"])[0][1]["run_id"]
    with server(monkeypatch, final("네")) as client:
        [chat] = client.get("/runs").json()["runs"]
        assert (chat["id"], chat["title"]) == (run_id, "연차는 며칠?")
        first = {
            "question": "연차는\n며칠?",
            "answer": "15일",
            "files": ["a.md"],
            "sources": ["docs/휴가.pdf p.3"],
        }
        assert client.get(f"/runs/{run_id}").json() == {
            "id": run_id,
            "title": "연차는 며칠?",
            "state": "done",
            "turns": [first],
            "approval": None,
        }
        assert ask(client, "반차도 돼?", run_id)[-1] == ("answer", {"text": "네"})
        assert texts(client.model.seen[0])[-2:] == ["15일", "반차도 돼?"]
        second = {"question": "반차도 돼?", "answer": "네", "files": None, "sources": []}
        assert client.get(f"/runs/{run_id}").json()["turns"] == [first, second]


def test_서버를_다시_띄워도_기다리던_승인을_이어_간다(monkeypatch):
    with server(monkeypatch, calls("write_note", {"text": "A"})) as client:
        got = ask(client, "적어 줘")
        run_id, approval_id = paused(got)
    with server(monkeypatch, final("남겼습니다")) as client:
        chat = client.get(f"/runs/{run_id}").json()
        assert chat["state"] == "approval"
        assert chat["approval"] == got[-1][1]  # 처음 물었을 때와 같은 내용
        assert [(t["question"], t["answer"]) for t in chat["turns"]] == [("적어 줘", None)]
        done = events(approve(client, run_id, [True], approval_id))
        assert done[-1] == ("answer", {"text": "남겼습니다"})
        assert client.get(f"/runs/{run_id}").json()["state"] == "done"
    assert notes == ["A"]


def test_오류로_멈춘_대화는_열_수_있지만_잇지_못한다(monkeypatch):
    with server(monkeypatch, final("1"), llm.RateLimitError("한도")) as client:
        run_id = ask(client, "첫 질문")[0][1]["run_id"]
        assert ask(client, "둘째", run_id)[-1][0] == "error"
        chat = client.get(f"/runs/{run_id}").json()
        assert (chat["state"], [t["answer"] for t in chat["turns"]]) == ("stopped", ["1", None])
        assert client.post(f"/runs/{run_id}/messages", json={"question": "?"}).status_code == 409


def test_첫_기록을_남기기_전에_꺼진_대화도_열고_지운다(monkeypatch):
    with server(monkeypatch, final("답")) as client:
        ask(client)
        chats.create("lost", None, "질문", "claude")
        chat = client.get("/runs/lost").json()
        assert (chat["state"], chat["turns"]) == ("stopped", [])
        assert client.delete("/runs/lost").status_code == 204


def test_지우면_목록에서도_기록에서도_사라진다(monkeypatch):
    with server(monkeypatch, final("1"), final("2")) as client:
        gone, kept = (ask(client)[0][1]["run_id"] for _ in range(2))
        assert stored_threads() == {gone, kept}
        assert client.delete(f"/runs/{gone}").status_code == 204
        assert [c["id"] for c in client.get("/runs").json()["runs"]] == [kept]
        assert client.get(f"/runs/{gone}").status_code == 404
        assert client.delete(f"/runs/{gone}").status_code == 404
    assert stored_threads() == {kept}


def test_답이_끝나면_마지막_체크포인트만_남긴다(monkeypatch):
    def count() -> dict[str, int]:
        with closing(sqlite3.connect(chats.path())) as conn:
            return dict(
                conn.execute("SELECT thread_id, count(*) FROM checkpoints GROUP BY thread_id")
            )

    turns = [final("1"), calls("write_note", {"text": "A"}), final("2")]
    with server(monkeypatch, *turns, llm.RateLimitError("한도")) as client:
        done = ask(client)[0][1]["run_id"]
        run_id, approval_id = paused(ask(client))
        assert count() == {done: 1, run_id: 1}
        assert events(approve(client, run_id, [True], approval_id))[-1][0] == "answer"
        assert count() == {done: 1, run_id: 1}
        assert ask(client, "?", run_id)[-1][0] == "error"
        assert count()[done] == 1  # 다른 대화는 건드리지 않는다


def test_정리하지_못해도_답은_정상으로_끝난다(monkeypatch):
    async def broken(self, thread_ids, **_):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(chats.Saver, "aprune", broken)
    with server(monkeypatch, final("답")) as client:
        assert ask(client)[-1] == ("answer", {"text": "답"})


def test_확인한_뒤에_지운_대화는_돌리지_않는다(monkeypatch):
    with server(monkeypatch, final("1")) as client:
        run_id = ask(client)[0][1]["run_id"]
        monkeypatch.setattr(chats, "touch", lambda id_: False)
        assert ask(client, "?", run_id) == [("error", {"message": "지운 대화입니다"})]
        assert len(client.model.seen) == 1


def test_남의_대화는_보이지도_열리지도_지워지지도_않는다(monkeypatch):
    kim, park = bearer("kim"), bearer("park")
    with server(monkeypatch, final("비밀"), key=KEY) as client:
        run_id = ask(client, headers=kim)[0][1]["run_id"]
        assert client.get("/runs").status_code == 401
        assert client.get("/runs", headers=park).json() == {"runs": []}
        assert client.get(f"/runs/{run_id}", headers=park).status_code == 404
        assert client.delete(f"/runs/{run_id}", headers=park).status_code == 404
        assert client.get(f"/runs/{run_id}", headers=kim).json()["turns"][0]["answer"] == "비밀"
    # 인증을 끄고 띄워도(익명) 주인이 있는 대화는 열리지 않는다
    with server(monkeypatch) as client:
        assert client.get("/runs").json() == {"runs": []}
        assert client.get(f"/runs/{run_id}").status_code == 404


def test_다른_LLM_회사로_바꾸면_열_수는_있지만_잇지_못한다(monkeypatch):
    with server(monkeypatch, calls("write_note", {"text": "A"})) as client:
        run_id, approval_id = paused(ask(client))
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    with server(monkeypatch) as client:
        assert client.get(f"/runs/{run_id}").json()["state"] == "approval"
        assert approve(client, run_id, [True], approval_id).status_code == 409
        assert client.post(f"/runs/{run_id}/messages", json={"question": "?"}).status_code == 409


def test_목록은_마지막으로_쓴_대화부터_50개(monkeypatch):
    clock = iter(range(1000))
    monkeypatch.setattr(chats.time, "time", lambda: next(clock))
    for n in range(52):
        chats.create(str(n), None, "가" * 200, "claude")
    assert chats.touch("3") and not chats.touch("없음")
    found = chats.recent(None)
    assert [c["id"] for c in found[:3]] == ["3", "51", "50"] and len(found) == 50
    assert found[0]["title"] == "가" * 100


def test_체크포인터가_쓰는_동안_시작해도_막히지_않는다(monkeypatch):
    """다른 대화가 쓰기 잠금을 쥔 채 이벤트 루프를 기다려도, 풀리면 바로 이어 간다"""
    with server(monkeypatch, final("1")) as client:
        chats.recent(None)  # 표를 만들어 둔다

        async def hold(started: asyncio.Event) -> None:
            async with aiosqlite.connect(chats.path()) as conn:
                await conn.execute("BEGIN IMMEDIATE")
                started.set()
                await asyncio.sleep(0.3)  # 루프가 막히면 여기서 깨어나지 못해 잠금이 안 풀린다
                await conn.commit()

        async def go() -> float:
            started = asyncio.Event()
            task = asyncio.create_task(hold(started))
            await started.wait()
            loop = asyncio.get_running_loop()
            began = loop.time()
            start = next(r for r in client.app.routes if getattr(r, "name", "") == "start")
            await start.endpoint(api.RunRequest(question="?"), None)
            await task
            return loop.time() - began

        assert asyncio.run(go()) < 5


def test_답하는_중인_대화는_그렇게_알리고_지우지_못한다(monkeypatch):
    seen = []

    class Peeking(FakeModel):
        def __call__(self, messages, **options):
            [chat] = client.get("/runs").json()["runs"]
            seen.append(client.get(f"/runs/{chat['id']}").json()["state"])
            seen.append(client.delete(f"/runs/{chat['id']}").status_code)
            return super().__call__(messages, **options)

    with server(monkeypatch, model=Peeking(final("답"))) as client:
        assert ask(client)[-1] == ("answer", {"text": "답"})
    assert seen == ["running", 409]
