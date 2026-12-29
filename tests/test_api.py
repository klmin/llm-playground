"""에이전트 API: SSE 이벤트, HTTP 승인, 잘못된 요청 (가짜 모델, API 호출 없음)."""

import json
import logging

import pytest
from fastapi.testclient import TestClient
from opensearchpy import OpenSearchException

from playground import auth, llm
from playground.rag import acl, store
from playground.rag.homes import home
from playground.workflows import agent, api, graph_agent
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


def client_for(model) -> TestClient:
    async def make_graph(stack):
        tools = [local_tool(find), local_tool(write_note, read_only=False)]
        return graph_agent.build(tools, chat=model)

    return TestClient(api.create_app(make_graph))


def events(response) -> list[tuple[str, dict]]:
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def start(client, question="?") -> list[tuple[str, dict]]:
    return events(client.post("/runs", json={"question": question}))


def approve(client, run_id, decisions, approval_id):
    body = {"approval_id": approval_id, "decisions": decisions}
    return client.post(f"/runs/{run_id}/approval", json=body)


def paused(got) -> tuple[str, str]:
    """approval 이벤트에서 (run_id, approval_id)."""
    kind, data = got[-1]
    assert kind == "approval"
    return data["run_id"], data["approval_id"]


def test_도구_호출과_답을_이벤트로_흘려보낸다():
    model = FakeModel(calls(("find", {"query": "연차"})), final("15일"))
    with client_for(model) as client:
        got = start(client, "연차?")
    assert [kind for kind, _ in got] == ["run", "tool_call", "answer"]
    assert got[1][1] == {"name": "find", "args": {"query": "연차"}}
    assert got[2][1] == {"text": "15일"}


def cited(query: str) -> str:
    """문서를 찾는다.

    Args:
        query: 검색어.
    """
    return f"[source: docs/{query}.pdf p.3]\n발췌\n\n[source: docs/{query}.pdf p.3]\n또 발췌"


def test_도구가_읽은_문서를_답보다_먼저_알린다():
    async def make_graph(stack):
        return graph_agent.build([local_tool(cited)], chat=model)

    model = FakeModel(calls(("cited", {"query": "휴가"})), final("15일"))
    with TestClient(api.create_app(make_graph)) as client:
        got = start(client)
    assert got[2:] == [
        ("sources", {"sources": ["docs/휴가.pdf p.3"]}),
        ("answer", {"text": "15일"}),
    ]


def test_쓰기_도구는_멈췄다가_승인하면_실행한다():
    notes.clear()
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("남겼습니다"))
    with client_for(model) as client:
        got = start(client)
        run_id, approval_id = paused(got)
        assert run_id == got[0][1]["run_id"]
        assert got[-1][1]["calls"] == [{"name": "write_note", "args": {"text": "메모"}}]
        assert got[-1][1]["read"] == []  # 이번 질문에서 그 전에 실행한 도구 없음
        assert notes == []  # 승인 전에는 실행하지 않는다

        resumed = events(approve(client, run_id, [True], approval_id))
        assert resumed == [("answer", {"text": "남겼습니다"})]
        assert notes == ["메모"]

        # 끝난 실행에 같은 승인을 다시 보내도 두 번 실행하지 않는다
        assert approve(client, run_id, [True], approval_id).status_code == 409
    assert notes == ["메모"]


def test_예전_승인을_다시_보내도_다음_승인_요청에_붙지_않는다():
    notes.clear()
    model = FakeModel(
        calls(("write_note", {"text": "A"})),
        calls(("write_note", {"text": "B"})),
        final("끝"),
    )
    with client_for(model) as client:
        run_id, first = paused(start(client))
        run_id, second = paused(events(approve(client, run_id, [True], first)))
        assert second != first
        assert notes == ["A"]

        # A의 승인을 재전송(응답 유실 뒤 재시도 등)해도 B는 실행하지 않는다
        assert approve(client, run_id, [True], first).status_code == 409
        assert notes == ["A"]

        assert events(approve(client, run_id, [False], second))[-1] == ("answer", {"text": "끝"})
    assert notes == ["A"]


def test_쓰기_호출이_많아도_한꺼번에_승인한다():
    notes.clear()
    many = [("write_note", {"text": str(i)}) for i in range(25)]
    model = FakeModel(calls(*many), final("끝"))
    with client_for(model) as client:
        run_id, approval_id = paused(start(client))
        assert events(approve(client, run_id, [True] * 25, approval_id))[-1][0] == "answer"
    assert len(notes) == 25


def test_거절하면_실행하지_않고_모델에_알린다():
    notes.clear()
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("취소했습니다"))
    with client_for(model) as client:
        run_id, approval_id = paused(start(client))
        resumed = events(approve(client, run_id, [False], approval_id))
        assert resumed[-1] == ("answer", {"text": "취소했습니다"})
    assert notes == []
    assert model.results(1)[0]["content"] == graph_agent.DENIED


def test_잘못된_요청은_거른다():
    model = FakeModel(calls(("write_note", {"text": "메모"})), final("끝"))
    with client_for(model) as client:
        assert client.post("/runs", json={"question": ""}).status_code == 422
        assert approve(client, "없는-실행", [True], "x").status_code == 404
        run_id, approval_id = paused(start(client))
        assert approve(client, run_id, [True], "다른-id").status_code == 409
        assert approve(client, run_id, [True, True], approval_id).status_code == 422  # 물은 건 1개
        assert approve(client, run_id, ["yes"], approval_id).status_code == 422
        body = {"decisions": [True]}  # approval_id 없음
        assert client.post(f"/runs/{run_id}/approval", json=body).status_code == 422
        assert client.get("/health").json() == {"status": "ok"}


def test_실패는_error_이벤트로_알리고_내부_내용은_숨긴다(caplog):
    def limit(messages, *, system, tools):
        raise llm.LLMError("반복 상한(6회)까지 도구만 부르다 끝났습니다")

    with client_for(limit) as client:
        assert start(client)[-1] == (
            "error",
            {"message": "반복 상한(6회)까지 도구만 부르다 끝났습니다"},
        )

    def crash(messages, *, system, tools):
        raise RuntimeError("Authorization: Bearer sk-ant-secret")

    with caplog.at_level(logging.ERROR, logger="playground.workflows.api"):
        with client_for(crash) as client:
            kind, data = start(client)[-1]
    # 로그에는 남기되 비밀값은 가린다
    assert "RuntimeError" in caplog.text
    assert "sk-ant-secret" not in caplog.text
    assert "[가림: Bearer 토큰]" in caplog.text
    assert kind == "error"
    assert data["message"] == "에이전트 실행 중 오류가 났습니다 (RuntimeError)"
    assert "sk-ant" not in data["message"]


@pytest.mark.parametrize("path", ["/", "/files", "/uploads"])
def test_화면은_토큰_없이_열리고_바깥과_통하지_않는다(path):
    async def make_graph(stack):
        return None

    with TestClient(api.create_app(make_graph, auth_key="k" * 32)) as client:
        page = client.get(path)
        assert client.post("/runs", json={"question": "?"}).status_code == 401
        assert client.get("/files/search?q=연차").status_code == 401
    assert page.status_code == 200
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy
    assert "frame-ancestors 'none'" in policy  # 다른 사이트가 품어 승인 버튼을 누르게 하지 못한다


@pytest.mark.parametrize("path", [api.CHAT_PAGE, api.FILES_PAGE, api.UPLOADS_PAGE])
def test_화면은_받은_글을_HTML로_넣지_않는다(path):
    page = path.read_text(encoding="utf-8")
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in page


def test_고른_파일은_그_질문에만_쓰고_승인_뒤에도_이어진다(monkeypatch):
    asked = []
    monkeypatch.setattr(agent, "search", lambda *args, files, **_: asked.append(files) or [])

    async def make_graph(stack):
        tools = [local_tool(agent.search_docs), local_tool(write_note, read_only=False)]
        return graph_agent.build(tools, chat=model)

    look = calls(("search_docs", {"query": "연차"}))
    model = FakeModel(
        calls(("write_note", {"text": "A"})), look, final("1"), look, final("2"), look, final("3")
    )
    with TestClient(api.create_app(make_graph)) as client:
        body = {"question": "요약해줘", "files": ["docs/a.md", "b.pdf"]}
        run_id, approval_id = paused(events(client.post("/runs", json=body)))
        events(approve(client, run_id, [True], approval_id))
        for files in ({"files": ["c.md"]}, {}):
            events(client.post(f"/runs/{run_id}/messages", json={"question": "그럼?", **files}))
    assert asked == [["docs/a.md", "b.pdf"], ["c.md"], None]
    # 어느 파일을 말하는지 모델도 안다. 모델이 바꿀 수 있는 도구 인자는 아니다
    sent = [json.dumps(m, ensure_ascii=False) for m in model.seen[0]]
    assert "docs/a.md, b.pdf" in sent[0]
    assert "files" not in json.dumps(llm.Tool.from_function(agent.search_docs).input_schema)


@pytest.mark.parametrize("files", [[], [""], ["a.md"] * 21, ["a" * 1001], "a.md"])
def test_잘못_고른_파일은_422(files):
    with files_client() as client:
        body = {"question": "?", "files": files}
        assert client.post("/runs", json=body).status_code == 422


def files_client(auth_key=None) -> TestClient:
    async def make_graph(stack):
        return None

    return TestClient(api.create_app(make_graph, auth_key=auth_key))


def test_파일_찾기는_요청한_사용자의_권한으로_찾는다(monkeypatch, tmp_path):
    rules = {"default": [], "docs": {"a.md": ["kim"]}}
    (tmp_path / "acl.json").write_text(json.dumps(rules), encoding="utf-8")
    monkeypatch.setenv("ACL_PATH", str(tmp_path / "acl.json"))
    asked = []
    monkeypatch.setattr(store, "find_files", lambda *args: asked.append(args) or {"total": 0})
    key = "k" * 32
    with files_client(key) as client:
        for user in ("kim", "lee"):
            headers = {"Authorization": f"Bearer {auth.issue(user, key)}"}
            got = client.get("/files/search?q=연차&type=pdf&page=2", headers=headers)
            assert got.json() == {"total": 0}
    assert asked == [
        ("연차", "pdf", 2, acl.Scope("in", frozenset({"a.md"}), home("kim"))),
        ("연차", "pdf", 2, acl.Scope("in", frozenset(), home("lee"))),
    ]


@pytest.mark.parametrize("query", ["", "q=", "q=a&page=0", "q=a&page=101", "q=" + "a" * 201])
def test_잘못된_파일_찾기_요청은_422(query):
    with files_client() as client:
        assert client.get(f"/files/search?{query}").status_code == 422


def test_검색_서버가_없거나_실패하면_503이고_내부_내용은_알리지_않는다(monkeypatch, caplog):
    with files_client() as client:
        got = client.get("/files/search?q=연차")
        assert got.status_code == 503 and "SEARCH_DB" in got.json()["detail"]

        def broken(*args):
            raise OpenSearchException("http://admin:pw@search 내부 내용")

        monkeypatch.setattr(store, "find_files", broken)
        got = client.get("/files/search?q=연차")
        assert got.status_code == 503 and "내부" not in got.text
        assert "OpenSearchException" in caplog.text
        assert "내부" not in caplog.text and "pw" not in caplog.text


def test_서버가_뜰_때_리랭킹_모델을_미리_읽는다(monkeypatch):
    warmed = []
    monkeypatch.setattr(api.rerank, "warm_up", lambda: warmed.append(True))
    with files_client():
        assert warmed == [True]
