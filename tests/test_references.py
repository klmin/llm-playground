"""참조 따라가기의 순수 함수 (제목 읽기, 참조 찾기, 결과에 끼워 넣기)."""

from playground.rag.references import doc_title, follow, referenced_titles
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


TITLES = {"정보보안 규정": "sec.md", "사내 근무 규정": "policy.md", "장비 안내": "equip.md"}


def test_가리킨_문서의_청크를_참조_청크_바로_뒤에_넣고_k개로_자른다():
    pointer = hit("equip.md", "분실 신고는 정보보안 규정 문서를 따른다")
    other = hit("other.md", "관계없는 내용")
    target = hit("sec.md", "1시간 안에 보안팀에 신고", id_="sec#1")
    asked = []

    def find(title):
        asked.append(title)
        return target

    assert follow([pointer, other], 2, TITLES, find) == [pointer, target]
    assert asked == ["정보보안 규정"]


def test_이미_결과에_있거나_자기_문서면_다시_찾지_않는다():
    pointer = hit("equip.md", "장비 안내 문서 참고. 보안은 정보보안 규정 문서를 따른다")
    already = hit("sec.md", "보안 규정 본문", id_="sec#0")

    def find(title):
        raise AssertionError(f"찾지 않아야 함: {title}")

    assert follow([pointer, already], 3, TITLES, find) == [pointer, already]


def test_찾지_못하면_원래_순서대로_둔다():
    pointer = hit("equip.md", "사내 근무 규정 문서를 따른다")
    other = hit("other.md")
    assert follow([pointer, other], 2, TITLES, lambda t: None) == [pointer, other]
    assert follow([pointer], 0, TITLES, lambda t: None) == []
