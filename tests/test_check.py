"""문서 점검: 의심스러운 곳 찾기, 원본과 PDF 대조, 글을 싣지 않는 출력 (모델·네트워크 없음)."""

import shutil
from pathlib import Path

import pytest
from docx import Document

from playground.rag import check
from playground.rag.check import Spot, collect, compare, find_original, find_spots
from playground.rag.chunking import Page

FIXTURES = Path(__file__).parent / "fixtures"
BODY = "\n모든 직원은 일 년에 한 번 종합 건강검진을 받을 수 있다."


def kinds(text: str, suffix: str = ".md") -> list[str]:
    return [spot.kind for spot in find_spots([Page(f"# 제목\n{text}")], suffix)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("모든직원은일년에한번종합건강검진을받는다", ["띄어쓰기가 빠진 듯"]),
        ("개인정보보호책임자지정에 관한 규정", []),
        ("사 내 여 비 규 정", ["글자마다 띄어진 듯"]),
        ("이 중 한 번", []),
        ("비용을 낸\n다. 그리고", ["낱말 가운데서 끊긴 줄"]),
        ("결혼에\n는 휴가를 준다", ["낱말 가운데서 끊긴 줄"]),
        ("비용을 낸다.\n다음 달부터\n의견을 받는다", []),  # 조사로 시작하는 다른 낱말
        ("가. 신청\n나. 승인\n다. 지급", []),  # 목록의 "다."
        ("가. 신청\n나. 승인에\n는 사흘", ["낱말 가운데서 끊긴 줄"]),
        ("제10조\n과 제(11)\n의", ["낱말 가운데서 끊긴 줄"]),  # 한글 뒤에서만
        ("제목 \uf0b7 항목 \ufffd\ufffd", ["알 수 없는 글자"] * 2),
        ("\u1100\u1161\u11a8 규정", ["자모로 풀린 한글"]),
    ],
)
def test_글만_보고_의심스러운_곳을_찾는다(text, expected):
    assert kinds(text) == expected


def test_제목이_없거나_글이_없으면_알린다():
    assert [s.kind for s in find_spots([Page("본문")], ".docx")] == ["제목을 알아보지 못함"]
    assert find_spots([Page("본문")], ".txt") == []  # 제목 표시가 없는 형식
    assert find_spots([Page(" ")], ".docx") == [Spot("글이 없음")]


def test_글이_거의_없는_쪽과_번호가_빈_쪽을_알린다():
    pages = [Page(f"# 제목{BODY}", 2), Page("그림 1", 3), Page(BODY, 5), Page("끝", 6)]
    sparse = [s.page for s in find_spots(pages, ".pdf") if s.kind == "글이 거의 없는 쪽"]
    assert sparse == [1, 3, 4, 6]


def test_여러_쪽에_되풀이되는_줄은_처음_나온_쪽을_알린다():
    travel = "# 출장\n출장비를 정산하는 방법과 기한을 아래와 같이 정한다"
    hotel = "숙박비 한도와 예외를 승인하는 사람을 아래와 같이 정한다"
    meal = "식비는 하루에 세 번까지 청구하고 영수증을 함께 낸다"
    leave = "연차는 사흘 전까지 신청하고 팀장의 승인을 받아야 한다"
    club = "사내 동호회는 다섯 명이 넘으면 활동비를 지원받을 수 있다"
    pages = [
        Page(travel, 1),
        Page(f"{hotel}\n회사 기밀 2쪽\n{hotel}", 2),  # 한 쪽 안의 되풀이는 세지 않는다
        Page(f"{meal}\n회사 기밀 3쪽", 3),
    ]
    assert find_spots(pages, ".pdf") == [Spot("되풀이되는 줄이 남은 듯", 2, "회사 기밀 2쪽")]
    # 두 쪽뿐이면 되풀이인지 알 수 없고, 다섯 쪽 중 두 쪽이면 적다
    assert find_spots([pages[0], Page(travel, 2)], ".pdf") == []
    assert find_spots([*pages, Page(leave, 4), Page(club, 5)], ".pdf") == []


TRUTH = "모든 직원은 종합 건강검진을 받는다.\n\n비용은 회사가 부담하기로 한다."


@pytest.mark.parametrize(
    ("extracted", "mistakes"),
    [
        (TRUTH, []),
        (TRUTH.replace("종합 건강", "종합\n건강"), []),  # 낱말 사이에서 바뀐 줄
        (TRUTH.replace("종합 건강", "종합건강"), [("빠진 띄어쓰기", "원은종합[]건강검진")]),
        (TRUTH.replace("검진을", "검 진을"), [("없던 띄어쓰기", "합건강검[ ]진을받는")]),
        (TRUTH.replace("검진을", "검\n진을"), [("낱말 가운데 줄바꿈", "합건강검[⏎]진을받는")]),
        (TRUTH.replace("다.\n\n비", "다.비"), [("붙은 문단", "받는다.[]비용은회")]),
    ],
)
def test_원본과_다른_사이를_종류별로_센다(extracted, mistakes):
    result = compare(Path("a.docx"), TRUTH, extracted)
    assert [(s.kind, s.excerpt) for s in result.mistakes] == mistakes
    assert result.found == result.places
    assert result.spaces == 5  # 글 끝에서 네 글자 안쪽은 견주지 않는다


def test_되풀이되는_자리는_빼고_차례가_달라도_같은_자리끼리_대조한다():
    first, second = "출장비는 다녀온 뒤 신청한다. ", "숙박비는 영수증을 함께 낸다. "
    assert compare(Path("a.md"), first + second, second + first).mistakes == []
    # 같은 글이 두 번 나오면 어느 자리와 견줄지 모른다
    once = "승인을 받아야 한다. "
    assert "승인을받아야한다" in check._gaps(once)
    assert "승인을받아야한다" not in check._gaps(once * 2)
    assert compare(Path("a.md"), "", "").found == 0
    assert check._gaps("가나다라 마바사아") == {"가나다라마바사아": " "}  # 글의 양 끝에 닿는다


def test_같은_폴더의_이름이_같은_원본을_짝으로_고른다():
    paths = [Path(p) for p in ("d/a.md", "d/a.DOCX", "d/a.pdf", "d/b.docx", "e/a.hwp", "d/c.pdf")]
    assert find_original(Path("d/a.pdf"), paths) == Path("d/a.DOCX")
    assert find_original(Path("e/a.pdf"), paths) == Path("e/a.hwp")  # 다른 폴더의 a.DOCX가 아니다
    assert find_original(Path("d/c.pdf"), paths) is None
    assert find_original(Path("d/a.md"), paths) is None


@pytest.fixture
def docs(tmp_path) -> Path:
    """원본과 PDF 한 쌍, 깨진 파일, 색인하지 않는 파일이 든 폴더"""
    root = tmp_path / "비밀규정"
    root.mkdir()
    shutil.copy(FIXTURES / "handbook.pdf", root / "안내서.pdf")
    doc = Document()
    doc.add_paragraph("이 문서는 테스트를 위해 지어낸 예시다. 실제회사 규정이 아니다.")
    doc.save(root / "안내서.docx")
    (root / "깨짐.pdf").write_bytes(b"%PDF-1.7 garbage")
    (root / "표.xlsx").touch()
    (root / "2024.인사평가").touch()
    (root / ".DS_Store").touch()
    return root


def test_파일마다_결과를_알리고_원본과_대조한다(docs, capsys):
    check.main([str(docs), "--show"])
    out = capsys.readouterr().out
    assert "깨짐.pdf\n  ✗ 읽지 못함: " in out
    assert "안내서.docx과 대조: " in out and "안내서.pdf  3쪽 " in out
    assert "    없던 띄어쓰기: 1곳\n      다.실제[ ]회사규정" in out


def test_글을_보이라고_하지_않으면_글을_요약에는_파일_이름도_싣지_않는다(docs, capsys):
    check.main([str(docs)])
    out = capsys.readouterr().out
    assert "없던 띄어쓰기: 1곳" in out and "제목을 알아보지 못함: 1곳" in out
    assert "실제" not in out and "이 문서는" not in out
    summary = out[out.rindex("요약 (") :]
    assert not any(name in summary for name in ("안내서", "깨짐", "비밀규정", "인사평가"))
    assert "  .pdf: 2개, 읽지 못함 1개" in summary
    assert "원본 대조: 1쌍" in summary and "    없던 띄어쓰기: 1곳" in summary
    assert ".xlsx 1개" in summary and "그 밖 1개" in summary


def test_뽑은_글을_쪽마다_나눠_점검할_폴더_밖에_저장한다(docs, tmp_path):
    check.main([str(docs), "--text", str(tmp_path / "뽑은글")])
    saved = {p.name.split("-", 1)[1]: p.read_text() for p in (tmp_path / "뽑은글").iterdir()}
    assert saved.keys() == {"안내서.docx.txt", "안내서.pdf.txt"}
    assert "--- p.2 ---\n" in saved["안내서.pdf.txt"]
    with pytest.raises(SystemExit):
        check.main([str(docs), "--text", str(docs / "뽑은글")])
    with pytest.raises(SystemExit):
        check.main([str(docs / "없음")])


def test_겹쳐_준_경로의_파일은_한_번만_점검한다(docs):
    files, skipped = collect([docs, docs / "깨짐.pdf", docs])
    assert len(files) == 3 and skipped == {".xlsx": 1, "그 밖": 1}


def test_문서에_든_제어_문자를_터미널에_내지_않는다():
    [spot] = find_spots([Page("# 제목\n앞 \x1b[2J 뒤")], ".md")
    assert spot.kind == "알 수 없는 글자" and spot.excerpt.isprintable()


def test_이어진_쪽은_묶어_보인다():
    assert check._ranges([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"


def test_요약은_종류마다_파일_수와_곳의_수를_센다():
    spots = [Spot("알 수 없는 글자", 1), Spot("알 수 없는 글자", 2)]
    reports = [check.Report(Path("a.pdf"), spots=spots), check.Report(Path("b.pdf"), spots=spots)]
    assert "    알 수 없는 글자: 2개 파일, 4곳" in check.summarize(reports, check.Counter())


@pytest.mark.parametrize(("extracted", "doubt"), [(TRUTH, False), ("다른 문서의 글이다.", True)])
def test_자리를_거의_찾지_못하면_짝이_아닐_수_있다고_알린다(extracted, doubt):
    score = check._score([compare(Path("a.docx"), TRUTH, extracted)])
    assert ("서로 다른 문서" in score) == doubt


def test_OCR은_색인용_환경_변수가_아니라_달라고_할_때만_켠다(docs, monkeypatch, capsys):
    limits = []
    real = check.read
    monkeypatch.setattr(check, "read", lambda path, got: limits.append(got) or real(path, got))
    monkeypatch.setenv("INGEST_MAX_OCR_PAGES", "50")
    monkeypatch.setenv("INGEST_MAX_PAGES", "7")  # 다른 상한은 색인할 때와 같다
    check.main([str(docs)])
    assert limits and {(given.max_ocr_pages, given.max_pages) for given in limits} == {(0, 7)}
    limits.clear()
    check.main([str(docs), "--ocr", "3"])
    assert 3 in {given.max_ocr_pages for given in limits}
