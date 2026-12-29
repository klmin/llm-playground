"""문서 권한: ACL 읽기·검증, 사용자별 범위, 에이전트 도구의 사용자, 누출 평가 (네트워크 없음)."""

import asyncio
import json

import pytest

from playground import llm
from playground.rag import acl, acl_eval
from playground.rag.homes import home
from playground.rag.store import Hit
from playground.workflows import agent, graph_agent, multi_agent
from playground.workflows.agent_tools import local_tool

POLICY = acl.parse(
    {
        "default": ["*"],
        "groups": {"hr": ["kim"], "dev": ["park"]},
        "docs": {
            "promo.md": ["group:hr"],
            "deploy.md": ["group:dev", "kim"],
        },
    }
)


@pytest.mark.parametrize(
    "user, visible, hidden",
    [
        ("kim", ["promo.md", "deploy.md", "leave.md"], []),  # 그룹과 개인 공유
        ("park", ["deploy.md", "leave.md"], ["promo.md"]),
        ("lee", ["leave.md"], ["promo.md", "deploy.md"]),  # 어디에도 없는 사용자
        (None, ["leave.md"], ["promo.md", "deploy.md"]),  # 로그인 안 함: 누구나 볼 수 있는 것만
    ],
)
def test_사용자는_본인_그룹_누구나에게_열린_문서만_본다(user, visible, hidden):
    scope = POLICY.scope(user)
    assert all(scope.allows(s) for s in visible)
    assert not any(scope.allows(s) for s in hidden)


def test_default가_비면_docs에서_허락된_문서만_본다():
    private = acl.parse({"docs": {"a.md": ["kim"], "b.md": ["*"]}})
    assert private.scope("kim") == acl.Scope("in", frozenset({"a.md", "b.md"}), home("kim"))
    assert private.scope(None).where() == {
        "$and": [{"private": {"$ne": True}}, {"source": {"$in": ["b.md"]}}]
    }
    nobody = acl.parse({"docs": {"a.md": ["kim"]}}).scope(None)
    assert nobody.empty and not nobody.allows("new.md")  # 목록에 없는 새 문서도 막힌다


def test_막을_문서가_없으면_올린_파일만_거른다():
    assert acl.parse({"default": ["*"]}).scope(None).where() == {"private": {"$ne": True}}
    assert POLICY.scope("kim").where() == {
        "$or": [{"private": {"$ne": True}}, {"owner": home("kim")}]
    }


@pytest.mark.parametrize(
    "data, problem",
    [
        ([], "객체"),
        ({"default": "*"}, "default"),
        ({"docs": {"a.md": ["group:nope"]}}, "없는 그룹"),
        ({"groups": {"hr": [""]}}, "groups.hr"),
        ({"doc": {}}, "모르는 키"),
    ],
)
def test_잘못_쓴_ACL은_조용히_열리지_않고_거부한다(data, problem):
    with pytest.raises(ValueError, match=problem):
        acl.parse(data)


def test_ACL_PATH가_없으면_제한하지_않고_있는데_파일이_없으면_실패한다(monkeypatch, tmp_path):
    assert acl.scope_for("lee") is None
    monkeypatch.setenv("ACL_PATH", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        acl.scope_for("lee")
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"docs": {"a.md": ["kim"]}}), encoding="utf-8")
    monkeypatch.setenv("ACL_PATH", str(path))
    assert acl.scope_for(None).empty
    path.write_text(json.dumps({"docs": {"a.md": ["*"]}}), encoding="utf-8")
    assert acl.scope_for(None).allows("a.md")  # 다시 색인하지 않아도 바로 반영된다


def test_저장소의_ACL과_평가_세트는_서로_맞는다():
    policy = acl.load(acl_eval.DEFAULT_ACL)
    items = acl_eval.load_items(acl_eval.DEFAULT_QUESTIONS, policy)
    assert len(items) >= 10 and any(i.user is None for i in items)
    assert any(i.hidden for i in items) and any(i.visible for i in items)


@pytest.fixture
def scopes(monkeypatch):
    """search_docs가 받은 범위를 남긴다 (색인 없이)."""
    seen = []

    def fake_search(query, k, *, scope=None, files=None):
        seen.append(scope)
        return [Hit("발췌", "data/docs/leave.md", None)]

    monkeypatch.setattr(agent, "search", fake_search)
    monkeypatch.setattr(acl, "load", lambda path=None: POLICY)
    return seen


def test_문서_검색_도구는_모델이_아니라_요청한_사용자의_권한으로_찾는다(scopes):
    spec = llm.Tool.from_function(agent.search_docs)
    assert "user" not in json.dumps(spec.input_schema)  # 모델이 사용자를 바꿔 부를 수 없다
    with acl.acting_as("park"):
        agent.search_docs("배포")
    agent.search_docs("배포")
    assert scopes == [POLICY.scope("park"), POLICY.scope(None)]


def test_문서_검색_도구는_고른_파일에서만_찾고_못_찾으면_그렇게_알린다(monkeypatch):
    asked = []
    monkeypatch.setattr(agent, "search", lambda *args, files, **_: asked.append(files) or [])
    with acl.choosing(["a.md"]):
        assert "고른 파일" in agent.search_docs("연차")
        with acl.choosing(None):  # 고른 것을 모르는 안쪽(담당 에이전트)에서 전체로 넓어지지 않는다
            agent.search_docs("연차")
    assert agent.search_docs("연차") == "검색 결과 없음"
    assert asked == [["a.md"], ["a.md"], None]


def calls(*pairs) -> llm.Turn:
    tool_calls = [llm.ToolCall(f"id-{i}", name, args) for i, (name, args) in enumerate(pairs)]
    return llm.Turn("", tool_calls, {"role": "assistant", "content": "(도구 호출)"})


def final(text: str) -> llm.Turn:
    return llm.Turn(text, [], {"role": "assistant", "content": text})


def test_그래프와_담당_에이전트의_도구도_요청한_사용자의_권한으로_찾는다(scopes, monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "claude")
    turns = [
        calls(("ask_docs", {"task": "배포 규칙"})),  # 조율자
        calls(("search_docs", {"query": "배포"})),  # 담당: 도구 노드 안의 그래프에서 검색
        final("담당의 답"),
        final("끝"),
    ]

    def chat(messages, *, system, tools, on_text=None):
        return turns.pop(0)

    graph = multi_agent.build([local_tool(agent.search_docs)], chat=chat)

    async def go():
        with acl.acting_as("kim"):
            return await graph_agent.run("배포 규칙?", graph)

    assert asyncio.run(go()) == "끝"
    assert scopes == [POLICY.scope("kim")]


def test_누출은_범위로_찾은_결과에서_막음은_범위_없이_찾은_결과와_비교해_센다():
    item = acl_eval.Item("x", "lee", "?", visible=["leave.md"], hidden=["promo.md", "deploy.md"])

    def hits(*names):
        return [Hit("", f"data/docs/{n}", None, path=n) for n in names]

    r = acl_eval.grade(item, hits("promo.md"), hits("promo.md", "deploy.md"))
    assert (r.leaked, r.blocked, r.missing) == (["promo.md"], ["deploy.md"], ["leave.md"])
    r = acl_eval.grade(item, hits("leave.md"), hits("leave.md", "deploy.md"))
    assert (r.leaked, r.blocked, r.missing) == ([], ["deploy.md"], [])
    # 하위 폴더의 같은 이름 문서는 다른 문서다
    sub = Hit("", "data/docs/sub/promo.md", None, path="sub/promo.md")
    nested = acl_eval.grade(item, [sub], [])
    assert nested.leaked == []
    summary = acl_eval.summarize([r], [item])
    assert (summary["leaks"], summary["blocked"], summary["found"]) == (0, 1, 1.0)


def test_ACL과_어긋난_평가_문항은_거부한다(tmp_path):
    path = tmp_path / "acl.jsonl"
    item = {"id": "x", "user": "kim", "question": "?", "hidden": ["promo.md"]}  # kim은 볼 수 있다
    path.write_text(json.dumps(item), encoding="utf-8")
    with pytest.raises(ValueError, match="ACL과 맞지 않는"):
        acl_eval.load_items(path, POLICY)
