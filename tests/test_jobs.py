"""비동기 작업: 상태 전이, 작업자의 중복 메시지 처리, 승인, 작업자 재시작 (Kafka·API 키 없음).

Kafka 대신 보낸 메시지를 리스트에 모으고, 작업자의 handle을 직접 부른다.
"""

import asyncio
import logging
from contextlib import asynccontextmanager, closing

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from playground import llm
from playground.jobs import api, dlq, store, worker
from playground.workflows import graph_agent
from playground.workflows.agent_tools import local_tool
from test_graph_agent import FakeModel, calls, final, find


@pytest.fixture(autouse=True)
def claude_provider(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")


notes: list[str] = []


def write_note(text: str) -> str:
    """메모를 남긴다 (쓰기 도구).

    Args:
        text: 내용.
    """
    notes.append(text)
    return "저장함"


TOOLS = [local_tool(find), local_tool(write_note, read_only=False)]


class Queue:
    """Kafka 대신. 보낸 메시지를 모으고, fail이면 보내기에 실패한다."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.fail = False

    @asynccontextmanager
    async def publisher(self):
        async def publish(message):
            if self.fail:
                raise ConnectionError("브로커에 연결할 수 없음")
            self.sent.append(message)

        yield publish


@pytest.fixture
def env(tmp_path):
    notes.clear()
    queue = Queue()
    db_path = str(tmp_path / "jobs.db")
    client = TestClient(api.create_app(db_path, queue.publisher))
    with client:
        yield client, queue, db_path


def deliver(message, graph, db_path):
    asyncio.run(worker.handle(message, graph=graph, db_path=db_path))


def job(client, job_id) -> dict:
    response = client.get(f"/jobs/{job_id}")
    assert response.status_code == 200
    return response.json()


def submit(client, question="?") -> str:
    response = client.post("/jobs", json={"question": question})
    assert response.status_code == 202
    return response.json()["job_id"]


def approve(client, job_id, decisions, approval_id):
    body = {"approval_id": approval_id, "decisions": decisions}
    return client.post(f"/jobs/{job_id}/approval", json=body)


def test_작업을_넣으면_작업자가_돌려_답을_남긴다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(calls(("find", {"q": 1})), final("15일")))
    job_id = submit(client, "연차?")
    assert queue.sent == [{"type": "start", "job_id": job_id}]
    assert job(client, job_id)["status"] == "queued"

    deliver(queue.sent[0], graph, db_path)

    done = job(client, job_id)
    assert done["status"] == "done"
    assert done["answer"] == "15일"
    assert done["events"] == [{"type": "tool_call", "name": "find", "args": {"q": 1}}]


def test_승인을_기다렸다가_이어_가고_중복은_한_번만_처리한다(env):
    client, queue, db_path = env
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("남겼습니다"))
    graph = graph_agent.build(TOOLS, chat=model)
    job_id = submit(client)
    deliver(queue.sent[0], graph, db_path)

    waiting = job(client, job_id)
    assert waiting["status"] == "waiting_approval"
    assert waiting["approval"]["calls"] == [{"name": "write_note", "args": {"text": "메모"}}]
    assert waiting["approval"]["read"] == []
    approval_id = waiting["approval"]["id"]
    assert notes == []

    assert approve(client, job_id, [True], approval_id).status_code == 202
    assert approve(client, job_id, [True], approval_id).status_code == 409  # 두 번째는 막는다
    resume = queue.sent[-1]
    assert resume == {
        "type": "resume",
        "job_id": job_id,
        "approval_id": approval_id,
        "decisions": [True],
    }
    deliver(resume, graph, db_path)
    assert job(client, job_id)["status"] == "done"
    assert notes == ["메모"]

    # Kafka가 같은 메시지를 다시 줘도(최소 한 번 전달) 다시 실행하지 않는다
    deliver(resume, graph, db_path)
    deliver(queue.sent[0], graph, db_path)
    assert notes == ["메모"]
    assert len(model.seen) == 2


def test_작업자가_다시_떠도_승인을_기다리던_작업을_이어_간다(env, tmp_path):
    client, queue, db_path = env
    checkpoints = str(tmp_path / "checkpoints.db")
    job_id = submit(client)

    async def first_worker():
        async with AsyncSqliteSaver.from_conn_string(checkpoints) as saver:
            model = FakeModel(calls(("write_note", {"text": "메모"})))
            graph = graph_agent.build(TOOLS, chat=model, checkpointer=saver)
            await worker.handle(queue.sent[0], graph=graph, db_path=db_path)

    asyncio.run(first_worker())  # 승인을 기다리며 끝난 작업자 (프로세스가 내려갔다고 본다)
    approval_id = job(client, job_id)["approval"]["id"]
    assert approve(client, job_id, [True], approval_id).status_code == 202

    async def second_worker():
        async with AsyncSqliteSaver.from_conn_string(checkpoints) as saver:
            model = FakeModel(final("남겼습니다"))
            graph = graph_agent.build(TOOLS, chat=model, checkpointer=saver)
            await worker.handle(queue.sent[-1], graph=graph, db_path=db_path)
            return model

    model = asyncio.run(second_worker())
    assert job(client, job_id)["status"] == "done"
    assert notes == ["메모"]
    # 새 작업자도 앞서 쌓인 대화(질문, 도구 호출, 결과)를 이어 받았다
    assert "저장함" in model.results(0)[0]["content"]


def test_잘못된_승인은_거른다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(calls(("write_note", {"text": "메모"}))))
    job_id = submit(client)
    assert approve(client, job_id, [True], "x").status_code == 409  # 아직 승인을 기다리지 않음
    deliver(queue.sent[0], graph, db_path)
    approval_id = job(client, job_id)["approval"]["id"]

    assert approve(client, "없는-작업", [True], approval_id).status_code == 404
    assert approve(client, job_id, [True], "다른-id").status_code == 409
    assert approve(client, job_id, [True, True], approval_id).status_code == 422
    assert approve(client, job_id, ["yes"], approval_id).status_code == 422
    assert client.post("/jobs", json={"question": ""}).status_code == 422
    assert client.get("/jobs/없는-작업").status_code == 404
    assert job(client, job_id)["status"] == "waiting_approval"
    assert len(queue.sent) == 1


def test_큐에_넣지_못하면_503이고_상태를_정리한다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(calls(("write_note", {"text": "메모"}))))
    job_id = submit(client)
    deliver(queue.sent[0], graph, db_path)
    approval_id = job(client, job_id)["approval"]["id"]

    queue.fail = True
    # 승인을 보내지 못하면 다시 승인할 수 있게 되돌린다
    assert approve(client, job_id, [True], approval_id).status_code == 503
    assert job(client, job_id)["status"] == "waiting_approval"
    assert client.post("/jobs", json={"question": "?"}).status_code == 503
    with closing(store.connect(db_path)) as conn:
        statuses = [r[0] for r in conn.execute("SELECT status FROM jobs ORDER BY created_at")]
    assert sorted(statuses) == ["failed", "waiting_approval"]


def test_실패는_작업에_남기고_비밀값은_로그에서_가린다(env, caplog):
    client, queue, db_path = env

    def limit(messages, *, system, tools):
        raise llm.LLMError("반복 상한(6회)까지 도구만 부르다 끝났습니다")

    def crash(messages, *, system, tools):
        raise RuntimeError("Authorization: Bearer sk-ant-secret")

    first, second = submit(client), submit(client)
    deliver(queue.sent[0], graph_agent.build(TOOLS, chat=limit), db_path)
    with caplog.at_level(logging.ERROR, logger="playground.jobs.worker"):
        deliver(queue.sent[1], graph_agent.build(TOOLS, chat=crash), db_path)

    assert job(client, first)["error"] == "반복 상한(6회)까지 도구만 부르다 끝났습니다"
    failed = job(client, second)
    assert failed["status"] == "failed"
    assert failed["error"] == "에이전트 실행 중 오류가 났습니다 (RuntimeError)"
    assert "sk-ant-secret" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_모르는_메시지는_건너뛴다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(final("끝")))
    job_id = submit(client)
    for message in [
        {"type": "start"},
        {"type": "start", "job_id": "없는-작업"},
        {"type": "reset", "job_id": job_id},
        {"type": "resume", "job_id": job_id, "approval_id": "x", "decisions": [True]},
    ]:
        deliver(message, graph, db_path)
    assert job(client, job_id)["status"] == "queued"


def test_상태는_기대한_상태일_때만_바뀐다(tmp_path):
    with closing(store.connect(str(tmp_path / "j.db"))) as conn:
        job_id = store.create(conn, "?")["id"]
        assert not store.transition(conn, job_id, expect="running", to="done")
        assert store.transition(conn, job_id, expect="queued", to="running")
        approval = {"id": "a1", "calls": []}
        assert store.transition(
            conn, job_id, expect="running", to="waiting_approval", approval=approval
        )
        assert not store.transition(
            conn, job_id, expect="waiting_approval", to="resuming", approval_id="a2"
        )
        assert store.transition(
            conn, job_id, expect="waiting_approval", to="resuming", approval_id="a1"
        )
        store.add_event(conn, job_id, {"type": "tool_call", "name": "find", "args": {}})
        got = store.get(conn, job_id)
        assert got["status"] == "resuming"
        assert got["approval"] == approval
        assert got["events"] == [{"type": "tool_call", "name": "find", "args": {}}]
        with pytest.raises(ValueError):
            store.transition(conn, job_id, expect="resuming", to="done", status="x")


def test_답을_저장한_뒤_죽었으면_다시_온_메시지로_답을_복원한다(env):
    client, queue, db_path = env
    model = FakeModel(final("15일"))
    graph = graph_agent.build(TOOLS, chat=model)
    job_id = submit(client)

    async def crash_after_graph():
        # 작업자가 그래프를 끝까지 돌리고(체크포인트에 답 저장) 상태를 바꾸기 전에 죽은 상황
        with closing(store.connect(db_path)) as conn:
            store.transition(conn, job_id, expect="queued", to="running")
        config = {"configurable": {"thread_id": job_id}}
        async for _ in graph_agent.events(graph, graph_agent.initial_state("?"), config):
            pass

    asyncio.run(crash_after_graph())
    deliver(queue.sent[0], graph, db_path)  # Kafka가 같은 start를 다시 준다
    done = job(client, job_id)
    assert (done["status"], done["answer"]) == ("done", "15일")
    assert len(model.seen) == 1  # 모델을 다시 부르지 않는다


def test_승인_대기에서_죽었으면_다시_온_메시지로_승인_대기를_복원한다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(calls(("write_note", {"text": "메모"}))))
    job_id = submit(client)

    async def crash_at_approval():
        with closing(store.connect(db_path)) as conn:
            store.transition(conn, job_id, expect="queued", to="running")
        config = {"configurable": {"thread_id": job_id}}
        async for _ in graph_agent.events(graph, graph_agent.initial_state("?"), config):
            pass

    asyncio.run(crash_at_approval())
    deliver(queue.sent[0], graph, db_path)
    waiting = job(client, job_id)
    assert waiting["status"] == "waiting_approval"
    assert waiting["approval"]["calls"] == [{"name": "write_note", "args": {"text": "메모"}}]
    assert notes == []


def test_첫_체크포인트_전에_죽었으면_질문으로_처음부터_다시_돈다(env):
    client, queue, db_path = env
    model = FakeModel(final("15일"))
    graph = graph_agent.build(TOOLS, chat=model)
    job_id = submit(client, "연차?")
    with closing(store.connect(db_path)) as conn:  # running으로 바꾼 직후 죽은 상황
        assert store.transition(conn, job_id, expect="queued", to="running")

    deliver(queue.sent[0], graph, db_path)
    done = job(client, job_id)
    assert (done["status"], done["answer"]) == ("done", "15일")
    assert model.seen[0] == [{"role": "user", "content": "연차?"}]


def test_체크포인트가_다른_승인을_기다리면_예전_결정을_쓰지_않는다(env):
    client, queue, db_path = env
    model = FakeModel(
        calls(("write_note", {"text": "첫째"})),
        calls(("write_note", {"text": "둘째"})),
        final("끝"),
    )
    graph = graph_agent.build(TOOLS, chat=model)
    job_id = submit(client)
    deliver(queue.sent[0], graph, db_path)
    first = job(client, job_id)["approval"]
    assert approve(client, job_id, [True], first["id"]).status_code == 202
    resume_first = queue.sent[-1]
    deliver(resume_first, graph, db_path)
    second = job(client, job_id)["approval"]
    assert second["id"] != first["id"] and notes == ["첫째"]

    # 둘째 승인을 저장하기 전에 실패해 DLQ에서 첫째 resume을 다시 넣은 상황을 만든다
    with closing(store.connect(db_path)) as conn:
        assert store.transition(
            conn, job_id, expect="waiting_approval", to="resuming", approval=first
        )
    deliver(resume_first, graph, db_path)

    waiting = job(client, job_id)
    assert waiting["status"] == "waiting_approval"
    assert waiting["approval"]["calls"] == [{"name": "write_note", "args": {"text": "둘째"}}]
    assert notes == ["첫째"]  # 첫째 결정이 둘째 쓰기를 승인하지 않았다


def test_DLQ에서_다시_넣은_start는_체크포인트에서_이어_간다(env):
    client, queue, db_path = env
    model = FakeModel(calls(("write_note", {"text": "메모"})))
    graph = graph_agent.build(TOOLS, chat=model)
    job_id = submit(client)

    async def dead_at_approval():
        # 승인에서 멈춘 뒤 waiting_approval 저장이 계속 실패해 DLQ로 옮겨진 상황
        with closing(store.connect(db_path)) as conn:
            store.transition(conn, job_id, expect="queued", to="running")
        config = {"configurable": {"thread_id": job_id}}
        async for _ in graph_agent.events(graph, graph_agent.initial_state("?"), config):
            pass
        await worker.dead_lettered(queue.sent[0], "OperationalError", db_path)

    asyncio.run(dead_at_approval())
    with closing(store.connect(db_path)) as conn:
        assert dlq.reset_job(conn, queue.sent[0]) == "queued"
    deliver(queue.sent[0], graph, db_path)

    waiting = job(client, job_id)
    assert waiting["status"] == "waiting_approval"
    assert waiting["approval"]["calls"] == [{"name": "write_note", "args": {"text": "메모"}}]
    assert len(model.seen) == 1  # 질문을 덧붙여 모델을 다시 부르지 않는다


# ---------------------------------------------------------------- 이어 묻기 (멀티턴)


def follow_up(client, job_id, question="?"):
    return client.post(f"/jobs/{job_id}/messages", json={"question": question})


def texts(messages) -> list[str]:
    return [m["content"] for m in messages if isinstance(m["content"], str)]


def test_끝난_작업에_이어_물으면_같은_대화의_새_작업이_앞_대화를_이어_받는다(env):
    client, queue, db_path = env
    model = FakeModel(final("15일입니다"), final("반차는 0.5일로 셉니다"))
    graph = graph_agent.build(TOOLS, chat=model)
    first = submit(client, "연차는 며칠?")
    deliver(queue.sent[0], graph, db_path)

    response = follow_up(client, first, "반차는?")
    assert response.status_code == 202
    second = response.json()["job_id"]
    assert second != first
    assert response.json()["thread_id"] == first  # 첫 작업의 id가 대화 id
    assert queue.sent[-1] == {"type": "start", "job_id": second}
    deliver(queue.sent[-1], graph, db_path)

    done = job(client, second)
    assert (done["status"], done["answer"], done["thread_id"]) == (
        "done",
        "반차는 0.5일로 셉니다",
        first,
    )
    assert texts(model.seen[1]) == ["연차는 며칠?", "15일입니다", "반차는?"]
    assert job(client, first)["answer"] == "15일입니다"  # 앞 작업의 답은 그대로 남는다
    thread = client.get(f"/threads/{first}").json()
    assert [j["id"] for j in thread] == [first, second]

    # 대화 안의 어느 작업 id로 물어도 같은 대화에 붙는다. 같은 메시지가 다시 와도 한 번만 돈다
    third = follow_up(client, first, "그럼 하루 반은?").json()["job_id"]
    deliver(queue.sent[-1], graph, db_path)
    deliver(queue.sent[-1], graph, db_path)
    assert job(client, third)["thread_id"] == first
    assert len(model.seen) == 3
    assert texts(model.seen[2])[-1] == "그럼 하루 반은?"


def test_대화의_마지막_작업이_끝나지_않았으면_이어_묻지_않는다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(final("끝")))
    first = submit(client)
    assert follow_up(client, first).status_code == 409  # 아직 queued
    deliver(queue.sent[0], graph, db_path)
    second = follow_up(client, first).json()["job_id"]
    response = follow_up(client, first)  # 앞 작업(second)이 아직 queued
    assert response.status_code == 409 and second in response.json()["detail"]

    waiting = graph_agent.build(TOOLS, chat=FakeModel(calls(("write_note", {"text": "메모"}))))
    deliver(queue.sent[-1], waiting, db_path)
    assert job(client, second)["status"] == "waiting_approval"
    assert "승인" in follow_up(client, second).json()["detail"]

    def crash(messages, *, system, tools):
        raise RuntimeError("모델 오류")

    other = submit(client)
    deliver(queue.sent[-1], graph_agent.build(TOOLS, chat=crash), db_path)
    assert "실패" in follow_up(client, other).json()["detail"]

    assert follow_up(client, "없는-작업").status_code == 404
    assert follow_up(client, first, "").status_code == 422
    assert client.get("/threads/없는-대화").status_code == 404
    assert len(queue.sent) == 3  # 거절한 요청은 큐에 넣지 않았다


def test_이어_묻기를_큐에_넣지_못하면_지우고_다시_물을_수_있다(env):
    client, queue, db_path = env
    graph = graph_agent.build(TOOLS, chat=FakeModel(final("끝")))
    first = submit(client)
    deliver(queue.sent[0], graph, db_path)

    queue.fail = True
    assert follow_up(client, first).status_code == 503
    assert [j["id"] for j in client.get(f"/threads/{first}").json()] == [first]
    queue.fail = False
    assert follow_up(client, first).status_code == 202


def test_이어_묻는_작업이_시작한_뒤_죽었으면_질문을_다시_덧붙이지_않고_이어_간다(env):
    client, queue, db_path = env
    model = FakeModel(final("15일"), calls(("write_note", {"text": "메모"})))
    graph = graph_agent.build(TOOLS, chat=model)
    first = submit(client, "연차?")
    deliver(queue.sent[0], graph, db_path)
    second = follow_up(client, first, "메모해 줘").json()["job_id"]

    async def crash_at_approval():
        # 이어 묻는 작업이 승인에서 멈춘 뒤 상태를 바꾸기 전에 작업자가 죽은 상황
        with closing(store.connect(db_path)) as conn:
            store.transition(conn, second, expect="queued", to="running")
            config = worker._config(store.get(conn, second))
        async for _ in graph_agent.events(graph, graph_agent.initial_state("메모해 줘"), config):
            pass

    asyncio.run(crash_at_approval())
    deliver(queue.sent[-1], graph, db_path)  # Kafka가 같은 start를 다시 준다

    waiting = job(client, second)
    assert waiting["status"] == "waiting_approval"
    assert len(model.seen) == 2  # 모델을 다시 부르지 않았다
    assert texts(model.seen[1]).count("메모해 줘") == 1


def test_thread_id가_없던_작업_DB에_칸을_덧붙인다(tmp_path):
    import sqlite3

    path = str(tmp_path / "old.db")
    with closing(sqlite3.connect(path)) as old:
        # thread_id 칸이 생기기 전의 표
        old.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, question TEXT NOT NULL, status TEXT NOT NULL,"
            " approval TEXT, answer TEXT, error TEXT, events TEXT NOT NULL DEFAULT '[]',"
            " created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        old.execute(
            "INSERT INTO jobs (id, question, status, created_at, updated_at)"
            " VALUES ('j1', '?', 'done', 'x', 'x')"
        )
        old.commit()
    with closing(store.connect(path)) as conn:
        assert store.get(conn, "j1")["thread_id"] == "j1"
        assert store.follow_up(conn, "j1", "이어서")["thread_id"] == "j1"
    store.connect(path).close()  # 두 번 열어도 된다
