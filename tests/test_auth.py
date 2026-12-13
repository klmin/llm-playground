"""인증: JWT 검사, 남의 실행·작업 막기, 인증한 사용자로 문서 검색 (가짜 모델, 네트워크 없음)."""

import asyncio
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from playground import auth, llm
from playground.jobs import api as jobs_api
from playground.jobs import worker
from playground.rag import acl
from playground.workflows import api as agent_api
from playground.workflows import graph_agent
from playground.workflows.agent_tools import local_tool
from test_graph_agent import FakeModel, calls, final
from test_jobs import Queue

KEY = "test-secret-" + "x" * 64
users: list[str | None] = []


def lookup(query: str) -> str:
    """문서를 찾는다 (누구의 권한으로 찾았는지 남긴다).

    Args:
        query: 검색어.
    """
    users.append(acl.current_user())
    return "발췌"


def write_note(text: str) -> str:
    """메모를 남긴다 (쓰기 도구).

    Args:
        text: 내용.
    """
    return "저장함"


TOOLS = [local_tool(lookup), local_tool(write_note, read_only=False)]


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    users.clear()


def bearer(user: str, key: str = KEY, **claims) -> dict[str, str]:
    now = datetime.now(UTC)
    payload = {"sub": user, "iat": now, "exp": now + timedelta(minutes=5), **claims}
    return {"Authorization": f"Bearer {jwt.encode(payload, key, algorithm='HS256')}"}


# --- 토큰 검사 -------------------------------------------------------------


def test_서명한_토큰의_사용자를_읽는다():
    assert auth.verify(auth.issue("kim", KEY), KEY) == "kim"


def expired() -> str:
    past = datetime.now(UTC) - timedelta(hours=2)
    return jwt.encode({"sub": "kim", "exp": past + timedelta(hours=1)}, KEY, algorithm="HS256")


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(auth.issue("kim", "other-" + "y" * 32), id="다른 키"),
        pytest.param(jwt.encode({"sub": "kim"}, KEY, algorithm="HS256"), id="exp 없음"),
        pytest.param(
            jwt.encode({"exp": datetime.now(UTC) + timedelta(hours=1)}, KEY, algorithm="HS256"),
            id="sub 없음",
        ),
        pytest.param(
            jwt.encode(
                {"sub": " ", "exp": datetime.now(UTC) + timedelta(hours=1)}, KEY, algorithm="HS256"
            ),
            id="빈 sub",
        ),
        pytest.param(
            jwt.encode(
                {"sub": "kim", "exp": datetime.now(UTC) + timedelta(hours=1)},
                KEY,
                algorithm="HS512",
            ),
            id="HS256이 아닌 알고리즘",
        ),
        pytest.param(
            jwt.encode(
                {"sub": "kim", "exp": datetime.now(UTC) + timedelta(hours=1)},
                None,
                algorithm="none",
            ),
            id="서명 없음(alg none)",
        ),
        pytest.param("not-a-token", id="모양이 틀림"),
    ],
)
def test_틀린_토큰은_거부한다(token):
    with pytest.raises(auth.InvalidToken):
        auth.verify(token, KEY)


def test_만료된_토큰은_거부한다():
    with pytest.raises(auth.InvalidToken):
        auth.verify(expired(), KEY)


def test_짧은_키는_쓰지_않는다(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "short")
    with pytest.raises(ValueError, match="32바이트"):
        auth.secret()
    monkeypatch.setenv("AUTH_SECRET", "")
    assert auth.secret() is None


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.0.10", "example.com", "::"])
def test_인증_없이_이_PC_밖에_열지_않는다(host):
    with pytest.raises(ValueError, match="AUTH_SECRET"):
        auth.check_exposure(host, None)
    auth.check_exposure(host, KEY)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_이_PC에서만_열면_인증_없이도_된다(host):
    auth.check_exposure(host, None)


# --- agent-api -------------------------------------------------------------


def agent_client(model, key=KEY) -> TestClient:
    async def make_graph(stack):
        return graph_agent.build(TOOLS, chat=model)

    return TestClient(agent_api.create_app(make_graph, auth_key=key))


def run_id_of(response) -> str:
    assert response.status_code == 200
    first = response.text.split("\n\n")[0]
    return first.split('"run_id": "')[1].split('"')[0]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic a2ltOnB3"},
        {"Authorization": "Bearer "},
        {"Authorization": f"Bearer {expired()}"},
    ],
    ids=["헤더 없음", "Bearer 아님", "빈 토큰", "만료"],
)
def test_agent_api는_토큰이_없거나_틀리면_401(headers):
    with agent_client(FakeModel(final("답"))) as client:
        response = client.post("/runs", json={"question": "?"}, headers=headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json() == {"detail": "인증이 필요합니다"}  # 어느 검사에서 막혔는지 숨긴다


def test_agent_api는_인증한_사용자의_권한으로_문서를_찾는다():
    model = FakeModel(calls(("lookup", {"query": "연차"})), final("15일"))
    with agent_client(model) as client:
        response = client.post("/runs", json={"question": "?"}, headers=bearer("kim"))
    assert "event: answer" in response.text
    assert users == ["kim"]


def test_agent_api는_남의_실행에_승인도_이어_묻기도_못한다():
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("남김"))
    with agent_client(model) as client:
        response = client.post("/runs", json={"question": "?"}, headers=bearer("kim"))
        run_id = run_id_of(response)
        approval_id = response.text.split('"approval_id": "')[1].split('"')[0]
        body = {"approval_id": approval_id, "decisions": [True]}

        other = client.post(f"/runs/{run_id}/approval", json=body, headers=bearer("park"))
        assert other.status_code == 404  # 있는지도 알리지 않는다
        follow = client.post(
            f"/runs/{run_id}/messages", json={"question": "?"}, headers=bearer("park")
        )
        assert follow.status_code == 404

        mine = client.post(f"/runs/{run_id}/approval", json=body, headers=bearer("kim"))
        assert "event: answer" in mine.text


def test_agent_api는_인증을_끄면_익명으로_예전처럼_돈다():
    model = FakeModel(calls(("lookup", {"query": "연차"})), final("15일"))
    with agent_client(model, key=None) as client:
        response = client.post("/runs", json={"question": "?"})
    assert "event: answer" in response.text
    assert users == [None]


# --- jobs-api와 작업자 ------------------------------------------------------


@pytest.fixture
def jobs(tmp_path):
    queue = Queue()
    db_path = str(tmp_path / "jobs.db")
    with TestClient(jobs_api.create_app(db_path, queue.publisher, auth_key=KEY)) as client:
        yield client, queue, db_path


def deliver(message, graph, db_path):
    asyncio.run(worker.handle(message, graph=graph, db_path=db_path))


def test_jobs_api는_토큰이_없으면_401(jobs):
    client, queue, _ = jobs
    assert client.post("/jobs", json={"question": "?"}).status_code == 401
    assert client.get("/jobs/x").status_code == 401
    assert client.get("/threads/x").status_code == 401
    assert queue.sent == []


def test_작업자는_메시지가_아니라_작업에_저장한_사용자로_찾는다(jobs):
    client, queue, db_path = jobs
    response = client.post("/jobs", json={"question": "?"}, headers=bearer("kim"))
    job_id = response.json()["job_id"]
    assert client.get(f"/jobs/{job_id}", headers=bearer("kim")).json()["owner"] == "kim"

    graph = graph_agent.build(TOOLS, chat=FakeModel(calls(("lookup", {"query": "x"})), final("답")))
    # 메시지에 다른 사용자를 끼워 넣어도 쓰지 않는다
    deliver({**queue.sent[0], "user": "park", "owner": "park"}, graph, db_path)
    assert users == ["kim"]
    assert client.get(f"/jobs/{job_id}", headers=bearer("kim")).json()["status"] == "done"


def test_jobs_api는_남의_작업을_보거나_승인하거나_이어_묻지_못한다(jobs):
    client, queue, db_path = jobs
    response = client.post("/jobs", json={"question": "?"}, headers=bearer("kim"))
    job_id, thread_id = response.json()["job_id"], response.json()["thread_id"]
    graph = graph_agent.build(
        TOOLS, chat=FakeModel(calls(("write_note", {"text": "m"})), final("끝"))
    )
    deliver(queue.sent[0], graph, db_path)
    waiting = client.get(f"/jobs/{job_id}", headers=bearer("kim")).json()
    assert waiting["status"] == "waiting_approval"
    body = {"approval_id": waiting["approval"]["id"], "decisions": [True]}

    park = bearer("park")
    assert client.get(f"/jobs/{job_id}", headers=park).status_code == 404
    assert client.get(f"/threads/{thread_id}", headers=park).status_code == 404
    assert client.post(f"/jobs/{job_id}/approval", json=body, headers=park).status_code == 404
    assert (
        client.post(f"/jobs/{job_id}/messages", json={"question": "?"}, headers=park).status_code
        == 404
    )
    assert len(queue.sent) == 1  # 남의 요청으로는 아무것도 보내지 않았다

    assert (
        client.post(f"/jobs/{job_id}/approval", json=body, headers=bearer("kim")).status_code == 202
    )
    deliver(queue.sent[-1], graph, db_path)
    assert client.get(f"/jobs/{job_id}", headers=bearer("kim")).json()["status"] == "done"
    follow = client.post(f"/jobs/{job_id}/messages", json={"question": "?"}, headers=bearer("kim"))
    assert follow.status_code == 202
    assert len(client.get(f"/threads/{thread_id}", headers=bearer("kim")).json()) == 2


def test_인증_전에_넣은_익명_작업은_인증을_켜면_아무도_보지_못한다(tmp_path):
    queue = Queue()
    db_path = str(tmp_path / "jobs.db")
    with TestClient(jobs_api.create_app(db_path, queue.publisher, auth_key=None)) as anonymous:
        job_id = anonymous.post("/jobs", json={"question": "?"}).json()["job_id"]
        assert anonymous.get(f"/jobs/{job_id}").status_code == 200
    with TestClient(jobs_api.create_app(db_path, queue.publisher, auth_key=KEY)) as client:
        assert client.get(f"/jobs/{job_id}", headers=bearer("kim")).status_code == 404
