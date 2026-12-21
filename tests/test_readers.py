"""파일 형식별 읽기: PDF 쪽 번호, DOCX 제목·표, 읽을 수 없는 파일 (모델·네트워크 없음)."""

import tracemalloc
import zipfile
from pathlib import Path

import pytest
from docx import Document
from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from playground.rag import readers
from playground.rag.chunking import Page, chunk_pages
from playground.rag.readers import MB, Limits, Unreadable, read
from playground.rag.references import doc_title

TRAVEL_PDF = Path(__file__).parent / "fixtures" / "travel.pdf"


def test_PDF는_쪽마다_읽고_쪽_번호를_남긴다():
    pages = read(TRAVEL_PDF)
    assert [p.number for p in pages] == [1, 2]
    assert "국내 출장 숙박비" in pages[0].text and "해외" not in pages[0].text
    assert "해외 출장 숙박비" in pages[1].text


def test_PDF_글자의_겹친_공백과_줄_끝_공백을_정리한다():
    # 글꼴이 바뀌는 자리(한글 사이의 숫자 등)에서 공백이 겹쳐 나온다
    raw = "  1  박에\t10\u00a0 만 원 \n\n  다음 줄  "
    assert readers._tidy(raw) == "1 박에 10 만 원\n\n다음 줄"


def test_PDF_한글_뒤에_따로_그린_닫는_문장부호_앞의_공백만_뺀다():
    # 따로 그린 문장부호는 앞 조각의 끝을 짧게 잡아 공백이 붙어 나온다 (WORD_SPACE)
    pieces = ["아니다", " .", "\n커피 ", ",", " 차 (예시", " )", " · ", "인사총무팀"]
    # 원문일 수 있는 공백: 한 조각 안("pip install ."), 한글 뒤가 아닌 자리("cd ..")
    pieces += ["\n그리고", " ...", "\npip install .", "\ncd", " ..", " [ -f config", " ]"]
    # 문장부호만 그린 조각이 아니거나, 앞 조각이 한글로 끝나지 않으면 그대로
    pieces += ["\n비용", " 항목.", "\n예시 RAG", " ."]
    drawn = [D(Run(text, 10), 0, 0) for text in pieces]
    assert readers._join(drawn) == (
        "아니다.\n커피, 차 (예시) · 인사총무팀\n그리고...\npip install .\ncd .. [ -f config ]"
        "\n비용 항목.\n예시 RAG ."
    )


HANDBOOK_PDF = Path(__file__).parent / "fixtures" / "handbook.pdf"


def test_PDF_쪽마다_되풀이되는_머리글_바닥글은_처음_한_번만_남긴다():
    pages = read(HANDBOOK_PDF)
    assert [p.number for p in pages] == [1, 2, 3]
    joined = "".join("".join(p.text.split()) for p in pages)
    assert joined.count("사내규정집·인사총무팀") == 1 and joined.count("대외비-") == 1
    assert pages[0].text.startswith("# 신입 안내서 (연습용 예시 문서)\n사내 규정집")
    assert pages[0].text.endswith("대외비 - 1 -")
    assert pages[1].text.startswith("장비") and pages[2].text.startswith("수습")


def test_PDF_첫_쪽의_큰_글자를_제목으로_알아본다():
    # 참조 따라가기가 이 제목으로 문서 이름을 알아본다
    assert doc_title(read(HANDBOOK_PDF)[0].text) == "신입 안내서"


def test_PDF_낱말_사이_간격과_따로_그린_공백_글자를_읽는_순서대로_띄운다():
    # LibreOffice PDF: 낱말 사이는 TJ 간격으로만 띄우고, 공백 글자는 줄 오른쪽에 따로 먼저 그린다
    text = read(HANDBOOK_PDF)[0].text
    assert "이 문서는 테스트를 위해 지어낸 예시다. 실제 회\n사 규정이 아니다." in text
    assert "첫날 아침 9시에 1층 안내 데스크에서 출입증을" in text


def write_text_pdf(path: Path, *contents: str) -> Path:
    """contents(쪽마다 PDF 그리기 명령)를 Helvetica 글꼴 F1로 그린 PDF"""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    fonts = DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    for content in contents:
        page = writer.add_blank_page(width=300, height=300)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        stream = DecodedStreamObject()
        stream.set_data(content.encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    return path


def test_PDF_글자_크기는_글꼴_크기에_글자_행렬과_변환_행렬의_배율을_곱한_값이다(tmp_path):
    # 글꼴 크기 1 × 글자 행렬 10배 × 변환 행렬 2배 = 20pt. 본문은 10pt
    content = (
        "q 2 0 0 2 0 0 cm BT /F1 1 Tf 10 0 0 10 10 120 Tm (Travel Policy) Tj ET Q "
        "BT /F1 10 Tf 20 150 Td (Body text of the travel policy.) Tj "
        "0 -14 Td (More body text for the weight.) Tj ET"
    )
    text = read(write_text_pdf(tmp_path / "a.pdf", content))[0].text
    assert text.startswith("# Travel Policy\n")


def test_PDF_회전된_글자도_두_행렬을_합성한_세로_배율로_크기를_잰다():
    drawn: list[readers.Drawn] = []
    visit = readers._drawn_visitor(drawn)
    # 글자 행렬이 90도 돌아 세로 벡터가 (-1, 0)이 되면 변환 행렬의 세로 2배는 닿지 않는다
    visit("회전", [1, 0, 0, 2, 0, 0], [0, 1, -1, 0, 0, 0], None, 10)
    visit("확대", [2, 0, 0, 2, 0, 5], [10, 0, 0, 10, 7, 100], None, 1)
    visit("", [1, 0, 0, 1, 0, 0], [1, 0, 0, 1, 0, 0], None, 1)  # 낸 글이 없으면 남기지 않는다
    assert [d.run.size for d in drawn] == [10.0, 20.0]
    assert [d.height for d in drawn] == [0.0, 205.0]  # 원점 높이 100 × 2 + 5
    assert [d.x for d in drawn] == [0.0, 14.0]  # 원점 가로 7 × 2 + 0


def write_wide_space_pdf(path: Path, content: str) -> Path:
    """코드 32의 폭이 1000인 글꼴로 그린 PDF (서브셋 글꼴에서 코드 32가 한글 글자인 경우)"""
    path = write_text_pdf(path, content)
    reader = PdfReader(path)
    writer = PdfWriter(clone_from=reader)
    font = writer.pages[0]["/Resources"]["/Font"]["/F1"].get_object()
    font[NameObject("/FirstChar")] = NumberObject(32)
    font[NameObject("/LastChar")] = NumberObject(126)
    font[NameObject("/Widths")] = ArrayObject([NumberObject(1000)] * 95)
    writer.write(path)
    return path


def test_PDF_한_BT_안에서_글꼴을_다시_정하며_차례대로_그린_공백은_남긴다(tmp_path):
    # pypdf는 Tf마다 조각을 내보내지만 Tj가 나아간 거리를 자리에 더하지 않아 셋 다 x가 같다
    content = "BT /F1 10 Tf 20 150 Td (Travel) Tj /F1 10 Tf ( ) Tj /F1 10 Tf (policy) Tj ET"
    assert read(write_text_pdf(tmp_path / "a.pdf", content))[0].text == "Travel policy"


def test_PDF_코드_32의_폭이_넓은_글꼴에서도_TJ_간격을_띄어쓰기로_본다(tmp_path):
    # 공백 폭을 코드 32의 폭(1000)으로 잡으면 공백 글자 폭(317)만큼의 간격을 놓친다
    pdf = write_wide_space_pdf(
        tmp_path / "a.pdf", "BT /F1 10 Tf 20 150 Td [(Travel) -317 (policy) -30 (s)] TJ ET"
    )
    assert read(pdf)[0].text == "Travel policys"  # 글자 사이 좁은 간격(kerning)은 띄우지 않는다


def test_PDF_첫_쪽의_공백_조각은_머리글_자리를_가리는_가장자리_줄로_세지_않는다(tmp_path):
    # 맨 위에 공백만 그린 줄이 있어도 머리글은 가장자리 줄이다 (머리글이 제목보다 크다)
    header = "BT /F1 24 Tf 20 270 Td (Company Rules) Tj ET "
    body = "BT /F1 10 Tf 20 150 Td (Body text about {}.) Tj ET"
    blanks = "BT /F1 10 Tf 20 295 Td ( ) Tj ET BT /F1 10 Tf 20 290 Td ( ) Tj ET "
    title = "BT /F1 18 Tf 20 230 Td (Travel Policy) Tj ET "
    first = blanks + header + title + body.format("hotels")
    rest = [header + body.format(topic) for topic in ("trains", "meals")]
    pages = read(write_text_pdf(tmp_path / "a.pdf", first, *rest))
    assert pages[0].text.startswith("# Travel Policy\nCompany Rules\n")


Run, Title, D = readers.Run, readers.Title, readers.Drawn


def test_읽는_순서_밖에서_그린_공백_조각만_뺀다():
    drawn = [
        D(Run("  ", 11), 300, 50),  # 줄 오른쪽에 먼저 그린 공백: 뒤의 글이 왼쪽에서 시작
        D(Run("모든 직원은", 11), 300, 28),
        D(Run(" ", 11), 300, 90),  # 차례대로 그린 공백: 뒤의 글이 오른쪽에서 시작
        D(Run("1", 11), 300, 95),
        D(Run("   ", 11), 300, 140),
        D(Run("년에", 11), 300, 100),
        D(Run(" ", 11), 300, 120),  # 같은 자리: 한 BT 안에서 차례대로 그린 공백일 수 있다
        D(Run("한 번", 11), 300, 120),
        D(Run(" \n", 11), 300, 150),  # 줄을 바꾸는 조각은 남긴다
        D(Run("  ", 11), 280, 60),  # 다음 줄의 글: 높이가 다르면 남긴다
        D(Run("받는다", 11), 260, 28),
        D(Run("  ", 11), 260, 80),  # 뒤에 글이 없다
    ]
    kept = readers._in_reading_order(drawn)
    assert [d.run.text for d in kept] == [
        "모든 직원은", " ", "1", "년에", " ", "한 번", " \n", "  ", "받는다", "  "
    ]


def test_PDF_머리글과_같은_글이라도_가장자리가_아닌_큰_글자는_제목이다(tmp_path):
    header = "BT /F1 9 Tf 20 280 Td (Travel Policy) Tj ET "
    lines = "".join(f"BT /F1 10 Tf 20 {y} Td (Line about {w}.) Tj ET " for y, w in [
        (150, "hotels"), (136, "trains"), (122, "meals")
    ])
    first = header + "BT /F1 10 Tf 20 260 Td (Draft) Tj ET "
    first += "BT /F1 18 Tf 20 230 Td (Travel Policy) Tj ET " + lines
    rest = [header + f"BT /F1 10 Tf 20 150 Td (Page {w}.) Tj ET " for w in ("two", "three")]
    text = read(write_text_pdf(tmp_path / "a.pdf", first, *rest))[0].text
    # 첫 줄의 머리글은 남고 넷째 줄의 제목이 "# 제목"이 된다
    assert text.startswith("# Travel Policy\nTravel Policy\nDraft\nLine about hotels.")


def test_PDF_쪽마다_되풀이되는_머리글은_제목보다_커도_제목이_아니다(tmp_path):
    # 머리글 한 줄도 글꼴이 바뀌는 자리에서 여러 조각으로 그려진다
    header = "BT /F1 24 Tf 20 270 Td (Company ) Tj /F1 22 Tf (Rules) Tj ET "
    body = "BT /F1 10 Tf 20 150 Td (Body text about {}.) Tj ET"
    first = header + "BT /F1 18 Tf 20 230 Td (Travel Policy) Tj ET " + body.format("hotels")
    rest = [header + body.format(topic) for topic in ("trains", "meals")]
    pages = read(write_text_pdf(tmp_path / "a.pdf", first, *rest))
    assert pages[0].text == "# Travel Policy\nCompany Rules\nBody text about hotels."
    assert [p.text for p in pages[1:]] == ["Body text about trains.", "Body text about meals."]



def test_머리글_조각은_가장자리에서_이어_붙여_줄과_똑같을_때만_크기_후보에서_뺀다():
    running = {"사내규정집·인사총무팀", "대외비-#-"}
    drawn = [
        D(Run("사내 규정집 ", 9), 280),
        D(Run("· 인사총무팀", 9), 280),
        D(Run("초안", 10), 260),
        D(Run("사내 규정집 · 인사총무팀", 18), 240),  # 머리글과 같은 글이지만 가장자리가 아니다
        D(Run("규정", 18), 220),  # 머리글 안에 있는 글이지만 머리글 줄은 아니다
        D(Run("사내 규정집", 9), 40),  # 머리글 앞부분만
        D(Run("대외비 - 3 -", 9), 20),
    ]
    assert readers._hide_running(drawn, running) == [
        Run("사내 규정집 ", 0),
        Run("· 인사총무팀", 0),
        Run("초안", 10),
        Run("사내 규정집 · 인사총무팀", 18),
        Run("규정", 18),
        Run("사내 규정집", 9),
        Run("대외비 - 3 -", 0),
    ]
    assert readers._hide_running(drawn, set()) == [d.run for d in drawn]
    # 머리글로 시작하는 제목 줄은 줄 전체가 머리글이 아니다
    drawn = [
        D(Run("Company", 24), 280),
        D(Run("Company", 18), 250),
        D(Run(" Policy", 18), 250),
        D(Run("본문 " * 20, 10), 200),
    ]
    runs = readers._hide_running(drawn, {"Company"})
    assert runs[0] == Run("Company", 0) and runs[1:] == [d.run for d in drawn[1:]]
    assert readers.find_title(runs) == Title("Company Policy", offset=len("Company"))


def test_제목은_본문보다_확실히_큰_글자로_처음_이어진_조각이다():
    runs = [
        Run("사내 규정집", 9),
        Run("출장", 18),
        Run(" 규정", 18),
        Run("본문 " * 20, 10),
        Run("다른 큰 글자", 18),
    ]
    assert readers.find_title(runs) == Title("출장 규정", offset=len("사내규정집"))
    paragraphs = [Run("출장", 18), Run("규정", 18), Run("본문 " * 20, 10)]
    assert readers.find_title(paragraphs, sep=" ") == Title("출장 규정")  # 한글 문서는 문단 단위


def test_큰_글자가_없거나_너무_길면_제목이_아니다():
    assert readers.find_title([Run("조금 큰 글자", 11.9), Run("본문 " * 20, 10)]) is None
    assert readers.find_title([Run("큰 글자", 12), Run("본문 " * 20, 10)]) == Title("큰 글자")
    long = Run("가" * (readers.TITLE_MAX_CHARS + 1), 20)
    assert readers.find_title([long, Run("본문 " * 200, 10)]) is None
    assert readers.find_title([Run("  ", 30), Run("본문", 0)]) is None
    assert readers.find_title([]) is None


def test_본문_크기는_글자_수가_가장_많은_크기다():
    # 큰 글자 조각이 더 많아도 글자 수가 많은 쪽이 본문이다
    runs = [Run("가", 20), Run("나", 20), Run("다", 20), Run("본문입니다", 10)]
    assert readers.find_title(runs) == Title("가나다")
    # 본문보다 작은 글자만 있으면 제목이 없다
    assert readers.find_title([Run("주석", 8), Run("본문입니다", 10)]) is None


def test_제목_줄을_찾아_맨_앞에_제목_표시를_둔다():
    text = "사내 규정집\n\n출장\n규정\n본문 첫 줄"
    title = Title("출장 규정", offset=len("사내규정집"))
    assert readers.mark_title(text, title) == "# 출장 규정\n사내 규정집\n\n본문 첫 줄"
    # 띄어쓰기가 달라도 같은 줄로 본다
    assert readers.mark_title("출장규정\n본문", Title("출장 규정")) == "# 출장 규정\n본문"


def test_제목_줄은_제목_앞_글의_글자_수가_같은_자리에서만_찾는다():
    # 조각은 글을 낸 순서대로다. 앞쪽 본문에 같은 글이 있어도 그 줄은 제목 줄이 아니다
    runs = [Run("적용 대상", 10), Run("본문 " * 20, 10), Run("적용 대상", 20)]
    title = readers.find_title(runs, sep=" ")
    assert title == Title("적용 대상", offset=len("적용대상") + len("본문") * 20)
    text = "적용 대상\n" + "본문 " * 20 + "\n적용 대상"
    assert readers.mark_title(text, title) == "# 적용 대상\n적용 대상\n" + ("본문 " * 20).strip()
    # 크기를 모르는 조각(머리글·글상자)도 글에는 있으므로 자리에 넣는다
    unknown = [Run("적용 대상", 0), Run("본문 " * 20, 10), Run("적용 대상", 20)]
    assert readers.find_title(unknown) == title
    # 그 자리의 줄이 앞쪽 줄 밖이면 그대로 둔다
    far = "적용 대상\n" + "본문\n" * readers.TITLE_SEARCH_LINES + "적용 대상"
    assert readers.mark_title(far, Title("적용 대상", offset=len(_squash(far)) - 4)) == far
    # 문단 안의 줄 바꿈이나 제목을 품은 긴 글이 앞에 있어도 자리는 글자 수로 정해진다
    lines = "적용 대상\n안내 문구\n적용 대상 안내\n적용 대상\n본문"
    title = Title("적용 대상", offset=len("적용대상안내문구적용대상안내"))
    marked = "# 적용 대상\n적용 대상\n안내 문구\n적용 대상 안내\n본문"
    assert readers.mark_title(lines, title) == marked


def test_제목_자리에_제목_줄이_없으면_글을_그대로_둔다():
    # 자리가 줄 가운데이거나(조각 순서와 글 순서가 어긋남) 그 자리의 줄이 제목이 아니다
    text = "가나 적용 대상\n본문"
    assert readers.mark_title(text, Title("적용 대상", offset=2)) == text
    assert readers.mark_title(text, Title("본문", offset=0)) == text


def _squash(text: str) -> str:
    return "".join(text.split())


def test_제목_줄을_찾지_못하면_글을_그대로_둔다():
    text = "출장 규정 안내\n본문"
    assert readers.mark_title(text, Title("출장 규정")) == text  # 줄 일부만 맞으면 제목 줄이 아니다
    lines = "\n".join(f"줄 {n}" for n in range(readers.TITLE_SEARCH_LINES)) + "\n출장 규정"
    assert readers.mark_title(lines, Title("출장 규정")) == lines  # 앞쪽 줄에만 제목이 있다


def running(*texts: str) -> list[str]:
    return [p.text for p in strip([Page(t, n) for n, t in enumerate(texts, 1)])]


def strip(pages: list[Page]) -> list[Page]:
    return readers._strip_running(pages, readers._running(pages))


def test_머리글은_쪽_번호만_달라도_같은_줄로_보고_가장자리에서만_뺀다():
    pages = running(
        "보고서 3쪽 중 1\n서론\n본문 가\n- 1 -",
        "보고서 3쪽 중 2\n본문 나\n보고서 3쪽 중 2\n가운데\n끝\n- 2 -",
        "보고서 3쪽 중 3\n본문 다\n- 3 -",
    )
    # 둘째 쪽 셋째 줄은 위·아래 두 줄 밖(가운데)이라 남는다
    assert pages == [
        "보고서 3쪽 중 1\n서론\n본문 가\n- 1 -",
        "본문 나\n보고서 3쪽 중 2\n가운데\n끝",
        "본문 다",
    ]


def test_숫자만_다른_본문_줄은_쪽_번호처럼_늘지_않으면_머리글이_아니다():
    pages = running(
        "급여 명세\n기본급: 3000000원\n가",
        "급여 명세\n기본급: 4000000원\n나",
        "급여 명세\n기본급: 5000000원\n다",
    )
    assert pages == [
        "급여 명세\n기본급: 3000000원\n가",
        "기본급: 4000000원\n나",
        "기본급: 5000000원\n다",
    ]


def test_쪽_번호는_어긋나도_간격이_같고_전체_쪽_수는_쪽마다_같다():
    # 표지 때문에 인쇄된 쪽 번호가 1씩 작다. "/ 3"은 모든 쪽에서 같은 수
    pages = running("본문 가\n1 / 3", "본문 나\n2 / 3", "본문 다\n3 / 3")
    assert pages == ["본문 가\n1 / 3", "본문 나", "본문 다"]
    shifted = [Page(t, n) for n, t in [(2, "가\n- 1 -"), (3, "나\n- 2 -"), (4, "다\n- 3 -")]]
    assert [p.text for p in strip(shifted)] == ["가\n- 1 -", "나", "다"]


def test_되풀이가_적거나_쪽이_하나면_그대로_둔다():
    texts = ("머리\n가", "머리\n나", "다른 머리\n다", "또 다른\n라")  # 4쪽 중 2쪽 = 50%
    assert running(*texts) == list(texts)
    # 쪽이 하나거나, 한 쪽의 위·아래에만 같은 줄이 있으면 되풀이가 아니다
    assert running("같은 줄\n본문\n같은 줄") == ["같은 줄\n본문\n같은 줄"]
    assert running("같은 줄\n가\n같은 줄", "나", "다") == ["같은 줄\n가\n같은 줄", "나", "다"]


def test_머리글만_남은_쪽은_빼고_빈_줄은_그대로_둔다():
    assert running("머리\n\n가\n\n나", "머리", "머리\n다") == ["머리\n\n가\n\n나", "다"]
    assert running("머리\n가", "머리\n나") == ["머리\n가", "나"]  # 짧은 쪽도 처음 것은 남긴다


def test_청크는_쪽을_이어_쪼개고_시작_쪽과_끝_쪽을_남긴다():
    # 쪽 경계에서 주제가 갈리지 않게 줄바꿈 하나로 이어 쪼갠다
    pages = [Page("가" * 30, 1), Page("나" * 30, 2), Page("다" * 5, 3)]
    chunks = chunk_pages(pages, "a.pdf", size=20, overlap=0)
    assert [(c.index, c.page, c.last_page) for c in chunks] == [
        (0, 1, 1), (1, 1, 2), (2, 2, 2), (3, 2, 3)
    ]
    assert chunks[1].text == "가" * 10 + "\n" + "나" * 9
    assert chunks[3].text == "나\n" + "다" * 5


def test_쪽이_없는_문서의_청크는_쪽도_없다():
    chunks = chunk_pages([Page("  가나다라 마바사  ")], "a.md", size=4, overlap=0)
    assert [(c.text, c.page, c.last_page) for c in chunks] == [
        ("가나다라", None, None), ("마바사", None, None)
    ]


def test_DOCX는_제목을_마크다운으로_표를_행으로_본문_순서대로_읽는다(tmp_path):
    doc = Document()
    doc.add_heading("출장비 규정", level=1)
    doc.add_paragraph("숙박비는 아래 표를 따른다.")
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("구분", "한도"), ("국내", "10만 원")], strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    doc.add_heading("정산", level=2)
    doc.add_paragraph("   ")  # 빈 문단은 뺀다
    doc.save(tmp_path / "a.docx")

    [page] = read(tmp_path / "a.docx")
    assert page.number is None
    assert page.text == (
        "# 출장비 규정\n\n숙박비는 아래 표를 따른다.\n\n구분 | 한도\n\n국내 | 10만 원\n\n## 정산"
    )


def test_DOCX_병합한_셀은_한_번만_쓴다(tmp_path):
    doc = Document()
    table = doc.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "합친 칸"
    table.cell(0, 2).text = "끝"
    doc.save(tmp_path / "a.docx")
    assert read(tmp_path / "a.docx")[0].text == "합친 칸 | 끝"


def test_DOCX_병합하지_않은_셀은_글이_같거나_비어도_남긴다(tmp_path):
    doc = Document()
    table = doc.add_table(rows=1, cols=4)
    for cell, value in zip(table.rows[0].cells, ["숙박비", "10만 원", "10만 원", ""], strict=True):
        cell.text = value
    doc.save(tmp_path / "a.docx")
    assert read(tmp_path / "a.docx")[0].text == "숙박비 | 10만 원 | 10만 원 | "


def test_글자_층이_없는_PDF는_읽지_못한다(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)  # 스캔한 쪽처럼 글자가 없다
    writer.write(tmp_path / "scan.pdf")
    with pytest.raises(Unreadable, match="OCR"):
        read(tmp_path / "scan.pdf")


def test_암호가_걸린_PDF는_읽지_못하고_빈_암호면_읽는다(tmp_path):
    for name, password in [("locked.pdf", "secret"), ("open.pdf", "")]:
        writer = PdfWriter(clone_from=PdfReader(TRAVEL_PDF))
        writer.encrypt(user_password=password, owner_password="owner")
        writer.write(tmp_path / name)
    with pytest.raises(Unreadable, match="암호"):
        read(tmp_path / "locked.pdf")
    assert len(read(tmp_path / "open.pdf")) == 2


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("broken.pdf", b"%PDF-1.7 garbage"),
        ("broken.docx", b"PK not a zip"),
        ("bad.md", b"\xff\xfe"),
        ("broken.hwp", b"HWP Document File but not OLE"),
        ("broken.hwpx", b"PK not a zip"),
    ],
)
def test_깨진_파일은_형식을_가리지_않고_Unreadable(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(Unreadable):
        read(tmp_path / name)


def test_없는_파일은_그대로_FileNotFoundError(tmp_path):
    # 증분 색인은 이것을 지운 파일로 다룬다 (읽지 못한 파일과 구분)
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "gone.pdf")


def test_모르는_형식은_ValueError_확장자는_대소문자를_가리지_않는다(tmp_path):
    with pytest.raises(ValueError):
        read(tmp_path / "a.png")
    assert readers.supported("A.PDF") and readers.supported("b.Docx")
    assert readers.supported("c.HWP") and readers.supported("d.Hwpx")
    assert not readers.supported("e.hwt")


# 상한 (Limits): 올린 파일 하나가 메모리·시간·임베딩 비용을 다 쓰지 못하게


def test_상한을_넘는_파일은_열지_않고_건너뛴다(tmp_path):
    (tmp_path / "big.md").write_text("가" * 100, encoding="utf-8")  # 300바이트
    with pytest.raises(Unreadable, match="파일이 너무 큽니다"):
        read(tmp_path / "big.md", Limits(max_bytes=299))
    assert read(tmp_path / "big.md", Limits(max_bytes=300))


def test_쪽이_너무_많은_PDF는_글을_뽑기_전에_건너뛴다(monkeypatch):
    extracted = []
    monkeypatch.setattr(PageObject, "extract_text", lambda self, **kw: extracted.append(1) or "")
    with pytest.raises(Unreadable, match="쪽이 너무 많습니다 \\(2쪽, 상한 1쪽\\)"):
        read(TRAVEL_PDF, Limits(max_pages=1))
    assert extracted == []


def test_뽑은_글이_너무_길면_남은_쪽은_뽑지_않는다(monkeypatch):
    calls = []
    real = PageObject.extract_text

    def counting(self, *args, **kwargs):
        calls.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", counting)
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(TRAVEL_PDF, Limits(max_chars=10))
    assert len(calls) == 1  # 1쪽에서 넘어 2쪽은 뽑지 않았다


def test_글자_수_상한은_모든_형식에_걸린다(tmp_path):
    (tmp_path / "a.md").write_text("가나다라마", encoding="utf-8")
    with pytest.raises(Unreadable, match="상한 4자"):
        read(tmp_path / "a.md", Limits(max_chars=4))


def test_텍스트는_글자_수_상한까지만_읽는다(tmp_path):
    (tmp_path / "big.txt").write_text("가" * 3_000_000, encoding="utf-8")  # 9MB, 300만 자
    tracemalloc.start()
    try:
        with pytest.raises(Unreadable, match="상한 1,000자"):
            read(tmp_path / "big.txt", Limits(max_chars=1_000))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < MB  # 다 읽었다면 문자열만 수 MB


def test_DOCX는_문단을_모으다가_글자_수_상한을_넘으면_멈춘다(tmp_path, monkeypatch):
    doc = Document()
    for i in range(100):
        doc.add_paragraph(f"문단 {i:02d}")  # 5자
    doc.save(tmp_path / "a.docx")
    seen = []
    monkeypatch.setattr(readers, "_heading_mark", lambda style: seen.append(style) or "")
    with pytest.raises(Unreadable, match="상한 20자"):
        read(tmp_path / "a.docx", Limits(max_chars=20))
    assert len(seen) == 4  # 5 + 2 + 5 + 2 + 5 + 2 + 5 = 26자에서 멈춘다
    assert read(tmp_path / "a.docx", Limits(max_chars=5 * 100 + 2 * 99))  # 딱 맞으면 읽는다


def test_풀면_너무_커지는_DOCX는_열지_않는다(tmp_path):
    path = tmp_path / "bomb.docx"
    Document().save(path)
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/media/zeros.bin", b"\0" * (2 * MB))  # 압축하면 몇 KB
    assert path.stat().st_size < MB
    with pytest.raises(Unreadable, match="압축 폭탄"):
        read(path, Limits(max_unzipped=MB))
    assert read(path, Limits(max_unzipped=3 * MB)) == [Page("")]


def test_상한은_환경_변수로_바꾸고_주지_않으면_기본값(tmp_path, monkeypatch):
    for name in ("INGEST_MAX_MB", "INGEST_MAX_PAGES", "INGEST_MAX_UNZIPPED_MB", "INGEST_MAX_CHARS"):
        monkeypatch.delenv(name, raising=False)
    assert Limits.from_env() == Limits()
    monkeypatch.setenv("INGEST_MAX_MB", "0.5")
    monkeypatch.setenv("INGEST_MAX_PAGES", "3")
    monkeypatch.setenv("INGEST_MAX_UNZIPPED_MB", "")  # 빈 값은 기본값
    assert Limits.from_env() == Limits(max_bytes=MB // 2, max_pages=3)

    monkeypatch.setenv("INGEST_MAX_CHARS", "2")  # read에 limits를 주지 않으면 환경 변수를 따른다
    (tmp_path / "a.md").write_text("가나다", encoding="utf-8")
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(tmp_path / "a.md")
