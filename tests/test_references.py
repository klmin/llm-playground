"""참조 따라가기의 순수 함수 (제목 읽기, 참조 찾기, 결과에 끼워 넣기)."""

from playground.rag.references import (
    doc_title,
    follow,
    pick_target,
    referenced_titles,
    title_key,
)
from playground.rag.store import Hit


def hit(source: str, text: str = "", id_: str | None = None) -> Hit:
    return Hit(text=text, source=source, distance=0.1, id=id_ or source)


def test_제목은_첫_줄의_괄호_설명을_뺀다():
    assert doc_title("# 정보보안 규정 (연습용 예시 문서)\n\n본문") == "정보보안 규정"
    assert doc_title("\n# 출장 규정\n본문") == "출장 규정"
    assert doc_title("## 절 제목\n본문") == ""
    assert doc_title("") == ""


def test_본문에_나온_순서대로_중복_없이_찾는다():
    text = (
        "보안은 정보보안 규정 문서를 따른다. 횟수는 사내 근무 규정 문서를, 또 정보보안 규정 문서를"
    )
    assert referenced_titles(text, ["사내 근무 규정", "정보보안 규정", "출장 규정"]) == [
        "정보보안 규정",
        "사내 근무 규정",
    ]


def test_짧은_제목이_긴_제목의_끝이면_긴_쪽만_센다():
    assert referenced_titles("사내 근무 규정 문서를 따른다", ["근무 규정", "사내 근무 규정"]) == [
        "사내 근무 규정"
    ]
    assert referenced_titles("문서 없이 정보보안 규정만", ["정보보안 규정"]) == []


def test_띄어쓰기가_달라도_같은_제목으로_본다():
    # PDF에서 뽑은 글은 낱말 사이 공백이 빠지기도 한다
    assert title_key(" 출장  규정\n") == "출장규정"
    assert referenced_titles("출장중주차비는출장규정문서를따른다", ["출장 규정"]) == ["출장 규정"]
    assert referenced_titles("출장 규정 문서를 따른다", ["출장규정"]) == ["출장규정"]
    assert referenced_titles("사내근무 규정문서를", ["근무 규정", "사내 근무 규정"]) == [
        "사내 근무 규정"
    ]
    # 긴 제목이 차지한 자리는 띄어쓰기를 뺀 길이다 (바로 뒤의 참조를 건너뛰지 않는다)
    text = "정보보안업무규정문서출장규정문서를"
    assert referenced_titles(text, ["정보 보안 업무 규정", "출장 규정"]) == [
        "정보 보안 업무 규정",
        "출장 규정",
    ]


PLACES = {"정보보안 규정": "sec.md", "사내 근무 규정": "policy.md", "장비 안내": "equip.md"}
TITLES = list(PLACES)


def locate(h, title):
    return PLACES[title]


def test_가리킨_문서의_청크를_참조_청크_바로_뒤에_넣고_k개로_자른다():
    pointer = hit("equip.md", "분실 신고는 정보보안 규정 문서를 따른다")
    other = hit("other.md", "관계없는 내용")
    target = hit("sec.md", "1시간 안에 보안팀에 신고", id_="sec#1")
    asked = []

    def find(path):
        asked.append(path)
        return target

    assert follow([pointer, other], 2, TITLES, locate, find) == [pointer, target]
    assert asked == ["sec.md"]


def test_이미_결과에_있거나_자기_문서면_다시_찾지_않는다():
    pointer = hit("equip.md", "장비 안내 문서 참고. 보안은 정보보안 규정 문서를 따른다")
    already = hit("sec.md", "보안 규정 본문", id_="sec#0")

    def find(path):
        raise AssertionError(f"찾지 않아야 함: {path}")

    assert follow([pointer, already], 3, TITLES, locate, find) == [pointer, already]


def test_찾지_못하면_원래_순서대로_둔다():
    pointer = hit("equip.md", "사내 근무 규정 문서를 따른다")
    other = hit("other.md")
    assert follow([pointer, other], 2, TITLES, locate, lambda p: None) == [pointer, other]
    assert follow([pointer], 0, TITLES, locate, lambda p: None) == []


def test_가리킨_문서를_정할_수_없으면_건너뛴다():
    pointer = hit("equip.md", "정보보안 규정 문서를 따른다")

    def find(path):
        raise AssertionError(f"찾지 않아야 함: {path}")

    assert follow([pointer], 2, TITLES, lambda h, t: None, find) == [pointer]


def test_같은_제목이_여럿이면_같은_폴더의_문서를_고른다():
    both = [("/a", "a/sec.md"), ("/b", "b/sec.md")]
    assert pick_target(both, "/a") == "a/sec.md"
    assert pick_target(both, "/b") == "b/sec.md"


def test_같은_제목이_여럿인데_같은_폴더에_없으면_고르지_않는다():
    assert pick_target([("/a", "a/sec.md"), ("/b", "b/sec.md")], "/c") is None
    assert pick_target([("/a", "a/sec.md"), ("/a", "a/sec2.md")], "/a") is None
    # 하나뿐이면 다른 폴더라도 따라간다
    assert pick_target([("/b", "b/sec.md")], "/a") == "b/sec.md"
    assert pick_target([], "/a") is None


def test_k개가_채워지면_남은_참조는_찾지_않는다():
    pointer = hit("equip.md", "보안은 정보보안 규정 문서를, 근무는 사내 근무 규정 문서를 따른다")
    asked = []

    def find(path):
        asked.append(path)
        return hit(path, id_=f"{path}#0")

    assert [h.source for h in follow([pointer], 2, TITLES, locate, find)] == ["equip.md", "sec.md"]
    assert asked == ["sec.md"]
