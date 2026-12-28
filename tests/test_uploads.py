"""파일 올리기: 저장·색인·되돌리기, 올린 사람만 찾기, HTTP (임시 폴더, 두 저장소에서 똑같이)."""

import json
from datetime import timedelta

import pytest

from playground import auth
from playground.rag import acl, homes, store, uploads
from playground.rag.ingest import ingest
from playground.rag.readers import Unreadable
from test_api import files_client
from test_store import FakeEmbedding, temp_store  # noqa: F401  (autouse)

KEY = "k" * 32
# 구절로 나뉠 만큼 긴 글. 벡터 검색은 청크가 아니라 구절에서 찾아 올 수도 있다
LONG = "출장비는 하루 5만원까지 쓸 수 있다. " * 8


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch, temp_store):  # noqa: F811
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
    monkeypatch.setenv("INDEX_DB", str(tmp_path / "index.db"))
    monkeypatch.setenv("UPLOAD_INDEXING", "direct")
    return tmp_path / "up"


@pytest.fixture
def private(tmp_path, monkeypatch):
    """권한을 켠다. 따로 적지 않은 문서는 누구나 본다"""
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"default": ["*"]}), encoding="utf-8")
    monkeypatch.setenv("ACL_PATH", str(path))


def put(user, name, text: str | bytes = "출장비는 5만원", **options) -> str:
    with uploads.incoming() as received:
        received.write_bytes(text.encode() if isinstance(text, str) else text)
        return uploads.put(user, name, received, **options)


def found(user, query="출장비") -> list[str]:
    """찾은 글. 어떤 방식으로 찾아도 같아야 한다 (권한을 거르는 길이 방식마다 다르다)"""
    scope = acl.scope_for(user)
    by_mode = [
        sorted(h.text for h in store.search(query, k=10, mode=mode, scope=scope))
        for mode in store.SEARCH_MODES
    ]
    assert all(texts == by_mode[0] for texts in by_mode)
    return by_mode[0]


def names(user) -> list[str]:
    return [f["name"] for f in uploads.files(user)]


def test_올리면_바로_찾고_지우면_사라진다(folder):
    assert put("kim", "출장.md") == "done"
    assert found("kim") == ["출장비는 5만원"] and names("kim") == ["출장.md"]
    assert uploads.remove("kim", "출장.md") and not uploads.remove("kim", "출장.md")
    assert found("kim") == [] and names("kim") == []
    assert [p for p in folder.rglob("*") if p.is_file()] == []  # 임시 파일도 남지 않는다


def test_같은_이름은_바꾸겠다고_해야_바꾼다():
    put("kim", "Memo.md", "출장비 옛것")
    with pytest.raises(uploads.AlreadyExists):
        put("kim", "memo.md", "출장비 새것")  # 윈도우에서는 같은 파일이다
    assert found("kim") == ["출장비 옛것"]
    put("kim", "memo.md", "출장비 새것", replace=True)
    assert found("kim") == ["출장비 새것"] and names("kim") == ["Memo.md"]


def test_맥이_풀어_보낸_한글_이름도_같은_파일이다():
    put("kim", "\u1112\u1161\u11ab.md")  # ㅎㅏㄴ
    assert names("kim") == ["한.md"]


def test_권한을_켜면_올린_사람만_찾는다(private, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("출장비 규정", encoding="utf-8")
    ingest(tmp_path / "docs")
    put("kim", "a.md", "출장비 김")
    put("lee", "a.md", "출장비 이")
    put(None, "a.md", "출장비 공용")
    everyone = ["출장비 공용", "출장비 규정"]
    assert found("kim") == [*everyone, "출장비 김"]
    assert found("lee") == [*everyone, "출장비 이"]
    assert found("park") == found(None) == everyone


def test_검색_범위를_정한_뒤에_올라온_남의_파일도_나오지_않는다(private):
    scope = acl.scope_for("lee")
    put("kim", "a.md", LONG)
    assert store._passages().count() > 0
    assert [store.search("출장비", mode=m, scope=scope) for m in store.SEARCH_MODES] == [[], [], []]


def test_모두에게_막힌_설정에서도_내_파일은_찾는다(private, tmp_path):
    (tmp_path / "acl.json").write_text("{}", encoding="utf-8")
    put("kim", "a.md")
    put(None, "b.md", "출장비 공용")
    assert found("kim") == ["출장비는 5만원"] and found("lee") == found(None) == []


def test_폴더째_다시_색인해도_주인은_그대로다(private, folder):
    put("kim", "a.md")
    ingest(folder)
    assert found("kim") and not found("lee")


def test_참조는_남이_올린_파일이_없는_것처럼_따라간다(private):
    put(None, "안내.md", "# 안내\n\n휴직은 급여 규정 문서를 따른다")

    def followed(user) -> list[str]:
        hits = store.search("휴직", k=2, mode="keyword", scope=acl.scope_for(user))
        return [h.path for h in hits[1:]]

    put("kim", "급여.md", "# 급여 규정\n\n연봉표")
    assert followed("kim") == [f"{homes.home('kim')}/급여.md"] and followed("lee") == []
    put("lee", "급여.md", "# 급여 규정\n\n연봉표")
    assert followed("kim") == [f"{homes.home('kim')}/급여.md"]  # 같은 제목이어도 내 것을 따른다


@pytest.mark.parametrize("broken", ["읽기", "색인"])
@pytest.mark.parametrize("before", [None, "출장비 옛것"])
def test_실패하면_올리기_전으로_되돌린다(before, broken):
    if before:
        put("kim", "a.md", before)
    FakeEmbedding.fail = broken == "색인"
    with pytest.raises(RuntimeError if broken == "색인" else Unreadable):
        put("kim", "a.md", "출장비 새것" if broken == "색인" else b"\x00\xff\xfe\x00", replace=True)
    FakeEmbedding.fail = False
    assert found("kim") == ([before] if before else [])
    assert names("kim") == (["a.md"] if before else [])


def test_청크를_쓰다_실패하면_먼저_쓴_구절도_되돌린다(monkeypatch):
    put("kim", "a.md", LONG)

    def passages() -> list:
        got = store._passages().query(
            query_embeddings=store.embed([LONG]), n_results=50, include=["distances"]
        )
        return sorted(zip(got["ids"][0], got["distances"][0], strict=True))

    before, upsert, failed = passages(), type(store.collection()).upsert, []

    def fail_once(col, *args, **kwargs):
        if kwargs.get("documents") and not failed:
            failed.append(True)
            raise ConnectionError("꺼짐")
        upsert(col, *args, **kwargs)

    monkeypatch.setattr(type(store.collection()), "upsert", fail_once)
    with pytest.raises(ConnectionError):
        put("kim", "a.md", LONG.replace("하루", "이틀 동안"), replace=True)
    assert before and passages() == before and found("kim") == [LONG.strip()]


def test_지우다_실패하면_파일이_남는다(monkeypatch):
    put("kim", "a.md")

    def broken(*args):
        raise ConnectionError("꺼짐")

    with monkeypatch.context() as m:
        m.setattr(store, "remove_source", broken)
        with pytest.raises(ConnectionError):
            uploads.remove("kim", "a.md")
    assert names("kim") == ["a.md"] and found("kim")


@pytest.mark.parametrize(
    "name",
    ["", "../a.md", "a/b.md", "a\\b.md", ".a.md", "a.md:b.md", "CON.md", "a\n.md", "a.exe", "md"]
    + ["가" * 70 + ".md"],
)
def test_폴더를_벗어나거나_색인하지_못할_이름은_받지_않는다(name):
    with pytest.raises(uploads.InvalidName):
        uploads.check_name(name)


def test_이름이_비슷한_사용자도_폴더가_다르다():
    users = ["kim", "kim ", "kim/", "kim_", "../kim", "shared", None]
    assert len({homes.home(u) for u in users}) == len(users)
    assert not any("/" in homes.home(u) or "." in homes.home(u) for u in users)


def test_HTTP로_올리고_보고_지운다(private):
    def as_(user):
        return {"Authorization": f"Bearer {auth.issue(user, KEY)}"}

    path = "/uploads/files/출장.md"
    with files_client(KEY) as client:
        assert client.put(path, content="출장비").status_code == 401
        assert client.delete(path).status_code == client.get("/uploads/files").status_code == 401
        got = client.put(path, content="출장비", headers=as_("kim"))
        assert got.json() == {"state": "done"}
        again = client.put(path, content="새것", headers=as_("kim") | {"If-None-Match": "*"})
        assert again.status_code == 412
        assert client.put(path, content="출장비 새것", headers=as_("kim")).status_code == 200
        listed = client.get("/uploads/files", headers=as_("kim")).json()
        assert listed["private"] and [f["name"] for f in listed["files"]] == ["출장.md"]
        assert client.get("/uploads/files", headers=as_("lee")).json()["files"] == []
        assert client.delete(path, headers=as_("lee")).status_code == 404
        assert found("kim") == ["출장비 새것"]
        assert client.delete(path, headers=as_("kim")).status_code == 204
        assert client.delete("/uploads/files/a.exe", headers=as_("kim")).status_code == 404


def test_HTTP_오류는_이유를_알리고_아무것도_남기지_않는다(monkeypatch, folder):
    monkeypatch.setenv("INGEST_MAX_MB", "1")
    with files_client() as client:
        assert not client.get("/uploads/files").json()["private"]
        big = client.put("/uploads/files/a.md", content=b"a" * (1024 * 1024 + 1))
        assert big.status_code == 413 and "1MB" in big.json()["detail"]
        kind = client.put("/uploads/files/a.exe", content=b"a")
        assert kind.status_code == 422 and ".pdf" in kind.json()["detail"]
        broken = client.put("/uploads/files/a.pdf", content=b"not a pdf")
        assert broken.status_code == 422 and "읽을 수 없는" in broken.json()["detail"]
    assert [p for p in folder.rglob("*") if p.is_file()] == []


def test_올린_파일을_잠깐_쓸_주소로_연다(private):
    def as_(user):
        return {"Authorization": f"Bearer {auth.issue(user, KEY)}"}

    put("kim", "출장.md")
    path = uploads.files("kim")[0]["path"]
    with files_client(KEY) as client:
        link = f"/files/link?path={path}"
        assert client.get(link).status_code == 401
        assert client.get(link, headers=as_("lee")).status_code == 404
        got = client.get(link, headers=as_("kim")).json()
        assert got["view"]
        opened = client.get(got["url"])  # 새 탭이라 헤더가 없다
        assert opened.text == "출장비는 5만원"
        assert opened.headers["content-type"] == "text/plain; charset=utf-8"
        assert opened.headers["x-content-type-options"] == "nosniff"
        assert opened.headers["content-disposition"].startswith("inline")

        ticket = got["url"].rpartition("ticket=")[2]
        login = auth.issue("kim", KEY)
        stale = auth.issue_link("kim", path, KEY, timedelta(seconds=-1))
        for bad in ("", "x", login, stale, auth.issue_link("kim", "다른.md", KEY)):
            assert client.get(f"/files/open?path={path}&ticket={bad}").status_code == 401
        # 주소에 남은 표로 로그인하지 못한다
        headers = {"Authorization": f"Bearer {ticket}"}
        assert client.get("/uploads/files", headers=headers).status_code == 401

        uploads.remove("kim", "출장.md")
        assert client.get(got["url"]).status_code == 404


def test_색인하지_못한_내_파일도_열고_볼_수_없는_형식은_내려받는다(folder):
    home = folder / homes.home(None)
    home.mkdir(parents=True)
    (home / "깨짐.docx").write_bytes(b"broken")
    (folder / "비밀.md").write_text("다른 폴더", encoding="utf-8")
    [file] = uploads.files(None)
    with files_client() as client:
        got = client.get("/files/link", params={"path": file["path"]}).json()
        assert not got["view"]
        opened = client.get(got["url"])
        assert opened.content == b"broken"
        assert opened.headers["content-disposition"].startswith("attachment")
        base = file["path"].removesuffix("/shared/깨짐.docx")
        for path in (
            f"{base}/shared/../비밀.md",
            f"{base}/비밀.md",
            f"{base}/shared/..",
            "깨짐.docx",
        ):
            assert client.get("/files/link", params={"path": path}).status_code == 404


def test_주소를_받은_뒤_권한을_잃으면_열지_못한다(private, tmp_path):
    docs = tmp_path / "규정"
    docs.mkdir()
    (docs / "승진.md").write_text("승진 심사는 3월", encoding="utf-8")
    ingest(docs)
    [hit] = store.search("승진", k=1)
    headers = {"Authorization": f"Bearer {auth.issue('kim', KEY)}"}
    with files_client(KEY) as client:
        url = client.get("/files/link", params={"path": hit.source}, headers=headers).json()["url"]
        assert client.get(url).text == "승진 심사는 3월"
        rules = {"default": ["*"], "docs": {"승진.md": ["lee"]}}
        (tmp_path / "acl.json").write_text(json.dumps(rules), encoding="utf-8")
        assert client.get(url).status_code == 404
        (tmp_path / "acl.json").write_text('{"default": []}', encoding="utf-8")
        assert client.get(url).status_code == 404


def test_원본을_찾을_때_볼_수_없는_문서는_저장소에서부터_거른다(private, monkeypatch):
    put("kim", "출장.md")
    path = uploads.files("kim")[0]["path"]
    got = []
    read = store.collection().get
    monkeypatch.setattr(
        type(store.collection()), "get", lambda _, **kw: got.append(read(**kw)) or got[-1]
    )
    assert store.original(path, acl.scope_for("kim")) and got.pop()["ids"]
    assert store.original(path, acl.scope_for("lee")) is None and not got.pop()["ids"]
