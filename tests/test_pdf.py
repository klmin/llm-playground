"""PDF 글자 자리로 줄·띄어쓰기·줄바꿈 되살리기, 압축 폭탄 (모델·네트워크 없음)."""

import tracemalloc
import zlib
from dataclasses import replace
from pathlib import Path

import pytest
from pdfminer.pdfdevice import PDFDevice
from pdfminer.pdfinterp import PDFPageInterpreter
from pdfminer.pdftypes import PDFStream
from pdfminer.psparser import KWD, LIT
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    StreamObject,
)

from playground.rag import pdf
from playground.rag.pdf import Glyph, Grid, Line, breaks, marks_spaces, to_lines
from playground.rag.readers import MB, Limits, Unreadable, read


def glyphs(text: str, x: float = 0, y: float = 100, size: float = 10) -> list[Glyph]:
    """text를 차례로 그린 글자들: 한글은 폭이 글자 크기, 나머지는 절반. 공백도 글자로 그린다"""
    drawn = []
    for char in text:
        width = size if "가" <= char <= "힣" else size / 2
        drawn.append(Glyph(char, x, x + width, y, size))
        x += width
    return drawn


def texts(drawn: list[Glyph]) -> list[str]:
    return [line.text for line in to_lines(drawn)]


def test_공백_글자를_먼저_모아_그려도_자리대로_띄운다():
    line = glyphs("모든 직원은 1년에")
    blanks = [g for g in line if g.text == " "]
    solid = [g for g in line if g.text != " "]
    assert texts(blanks + solid) == ["모든 직원은 1년에"]


@pytest.mark.parametrize(
    ("before", "after", "gap", "expected"),
    [
        ("년", "2", 0.2, "년2"),  # 워드프로세서가 한글과 숫자 사이에 두는 간격
        ("년", "2", 0.25, "년 2"),
        ("2", "년", 0.2, "2년"),
        ("a", "b", 0.2, "a b"),  # 라틴 글자의 공백은 좁다
        ("a", "b", 0.1, "ab"),  # kerning
        ("a", "b", -0.1, "ab"),
    ],
)
def test_공백_글자_없이_벌린_간격은_글자에_따라_띄어쓰기로_본다(before, after, gap, expected):
    first = glyphs(before)
    assert texts(first + glyphs(after, x=first[-1].end + gap * 10)) == [expected]


def test_첨자는_같은_줄이고_단마다_이어_그린_글은_섞이지_않는다():
    note = glyphs("각주") + glyphs("1", x=20, y=104, size=6) + glyphs("참고", x=23)
    assert texts(note) == ["각주1참고"]
    left = glyphs("왼쪽 위", y=100) + glyphs("왼쪽 아래", y=85)
    right = glyphs("오른쪽 위", x=150, y=100) + glyphs("오른쪽 아래", x=150, y=85)
    assert texts(left + right) == ["왼쪽 위", "왼쪽 아래", "오른쪽 위", "오른쪽 아래"]


def test_조금씩_내려가는_줄들을_한_줄로_묶지_않는다():
    lines = [glyphs("같은 글", y=100 - 4 * n) for n in range(4)]
    grouped = to_lines([g for line in lines for g in line])
    # 줄의 첫 글자와 견주므로 어긋남이 쌓이지 않고, 겹쳐도 자리가 다른 글자는 지우지 않는다
    assert [line.height for line in grouped] == [100, 92]
    assert "".join(line.text for line in grouped).count("글") == 4


def test_같은_자리에서_높이만_올린_글자를_겹쳐_그린_것으로_보지_않는다(tmp_path):
    # 분자와 분모가 같은 숫자인 식. 첨자만큼 조금 올린 글자는 같은 줄이다
    at = "BT /F1 10 Tf 20 100 Td"
    content = f"{at} (1) Tj ET {at} 20 Ts (1) Tj ET {at} 60 0 Td 0 Ts (m) Tj 4 Ts (2) Tj ET"
    path = write_stream_pdf(tmp_path / "a.pdf", zlib.compress(content.encode()), "FlateDecode")
    [lines] = pdf.Pdf(path, MB).pages(lambda count: None)
    assert [(line.text, line.height) for line in lines] == [("1", 100), ("1", 120), ("m2", 100)]
    # 돌려 쓴 글은 글자 행렬의 세로축으로 올린다
    _, [raised] = draw(FakeFont(vertical=False), (0, 1, -1, 0, 50, 20), 10, ord("a"), 5)
    assert (raised.start, raised.baseline) == (20, -45)


def test_굵게_보이려고_겹쳐_그린_글자는_한_번만_남긴다():
    bold = glyphs("출장 규정") + glyphs("출장 규정", x=0.3)
    assert texts(bold) == ["출장 규정"]
    assert texts(glyphs("ball 가가")) == ["ball 가가"]  # 되풀이되는 글자는 남는다
    # 폭을 모르는 글꼴은 모두 같은 자리로 나온다
    assert texts([replace(g, start=0, end=0) for g in glyphs("ball")]) == ["ball"]


def test_줄의_크기는_가장_많은_글자의_크기이고_공백만_있는_줄은_뺀다():
    drawn = glyphs("출장 규정") + glyphs("(1)", x=45, size=6) + glyphs("  ", y=50)
    [line] = to_lines(drawn)
    assert (line.text, line.size, line.height) == ("출장 규정(1)", 10, 100)
    [line] = to_lines(glyphs("첫", size=30) + glyphs("글자만 크다", x=30))
    assert line.size == 10
    assert to_lines([]) == []


@pytest.mark.parametrize(
    ("shown", "expected"),
    [
        ("םולש", "שלום"),
        ("abc 12 םולש", "שלום abc 12"),  # 오른쪽부터 읽는 줄 안의 라틴 글자·숫자
        ("!םלוע ,םולש", "שלום, עולם!"),
        ("the word םלוע 12 םולש here.", "the word שלום 12 עולם here."),  # 왼쪽부터
        ("first םולש second םלוע", "first שלום second עולם"),
        ("45 رفسلا", "السفر 45"),  # 아랍어
        ("abc 12, 34", "abc 12, 34"),
    ],
)
def test_오른쪽에서_왼쪽으로_쓴_글은_읽는_차례로_되돌린다(shown, expected):
    assert texts(glyphs(shown)) == [expected]


def test_글자_위에_겹쳐_그린_부호는_그_글자를_따라간다():
    # 보이는 차례 "ב", "ש" + 모음 부호. 부호는 줄의 방향을 돌려도 "ש" 뒤에 남는다
    base = glyphs("בש")
    mark = Glyph("\u05b8", base[1].start + 1, base[1].start + 2, 100, 10)
    assert texts([*base, mark]) == ["ש\u05b8ב"]


def test_방향이_다른_글은_같은_줄로_묶지_않는다():
    turned = [replace(g, direction=(0.0, 1.0)) for g in glyphs("옆글", x=50)]
    assert texts(glyphs("본문") + turned) == ["본문", "옆글"]


ACCENT = 0x301  # 앞 글자 위에 겹쳐 그리는 악센트


class FakeFont:
    """코드가 1이면 무슨 글자인지 모르고, 악센트는 폭이 0인 글꼴"""

    def __init__(self, vertical: bool) -> None:
        self.is_vertical = lambda: vertical

    def char_width(self, cid: int) -> float:
        if cid == ACCENT:
            return 0
        return -1.0 if self.is_vertical() else 0.5

    def to_unichr(self, cid: int) -> str:
        if cid == 1:
            raise pdf.PDFUnicodeNotDefined(None, cid)
        return chr(cid)


def draw(font: FakeFont, *args) -> tuple[float, list[Glyph]]:
    device = pdf._GlyphDevice(None, lambda count: None)
    matrix, size, cid, *rise = args
    advance = device.render_char(matrix, font, size, 1.0, *(rise or [0]), cid, None, None)
    return advance, device.take()[0]


def test_글자의_방향은_글이_나아가는_쪽이다():
    at = (1, 0, 0, 1, 30, 200)
    advance, [across] = draw(FakeFont(vertical=False), at, 10, ord("a"))
    assert advance == 5
    assert across == Glyph("a", 30, 35, 200, 10, (1, 0))
    # 세로쓰기는 아래로 나아간다
    advance, [down] = draw(FakeFont(vertical=True), at, 10, ord("가"))
    assert advance == -10
    assert down == Glyph("가", -200, -190, 30, 10, (0, -1))
    # 글꼴 크기와 글자 행렬이 모두 뒤집힌 글은 바로 선 글이다
    _, [upright] = draw(FakeFont(vertical=False), (-1, 0, 0, -1, 30, 200), -10, ord("a"))
    assert upright == Glyph("a", 30, 35, 200, 10, (1, 0))


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize(
    ("matrix", "size"),
    [((1, 0, 0, 1, 9, 9), 10), ((0, 1, -1, 0, 9, 9), 10), ((-1, 0, 0, -1, 9, 9), -10)],
)
def test_폭이_0인_글자도_앞_글자와_같은_방향이다(vertical, matrix, size):
    font = FakeFont(vertical)
    _, [letter] = draw(font, matrix, size, ord("e"))
    _, [accent] = draw(font, matrix, size, ACCENT)
    assert accent.direction == letter.direction and accent.start == accent.end
    assert texts([letter, accent]) == ["e\u0301"]


def test_무슨_글자인지_모르는_글자는_빼고_자리만_나아간다():
    assert draw(FakeFont(vertical=False), (1, 0, 0, 1, 0, 0), 10, 1) == (5, [])


# 낱말 가운데 줄바꿈. 줄 폭 100, 글자 크기 10

SPACED = Line("모든 직원은 규정을", 10, 100, 0, 95, ends_blank=True)
SPLIT = Line("받을 수 있다. 실제 회", 10, 85, 0, 98)
END = Line("사 규정이다", 10, 70, 0, 55)


def test_꽉_찬_줄의_끝에_공백_글자가_없으면_다음_줄과_잇는다():
    lines = [SPACED, SPLIT, END]
    assert marks_spaces([lines])
    assert breaks(lines, wraps_mark_spaces=True) == ["\n", "", "\n"]
    assert breaks([replace(SPLIT, text="그해 1"), replace(END, text="월까지")], True)[0] == ""


def test_줄_끝에_공백_글자를_그리지_않는_문서는_잇지_않는다():
    # 낱말 사이에서 바뀐 줄인지 가운데서 바뀐 줄인지 알 수 없다
    lines = [replace(SPACED, ends_blank=False), SPLIT, END]
    assert not marks_spaces([lines])
    assert breaks(lines, wraps_mark_spaces=False) == ["\n"] * 3
    # 꽉 차지 않은 줄(문단 끝)의 공백은 증거가 아니다
    assert not marks_spaces([[replace(SPACED, right=60), SPLIT, END]])


@pytest.mark.parametrize(
    ("line", "after"),
    [
        ({"right": 75}, {}),  # 문단 끝: 꽉 차지 않았다
        ({"text": "받을 수 있다."}, {}),
        ({}, {"text": "- 항목"}),
        ({"size": 14}, {}),  # 제목과 본문
        ({"columns": True}, {}),  # 표의 행
        ({}, {"columns": True}),
        ({}, {"height": 40}),  # 문단 사이가 벌어졌다
        ({}, {"height": 700}),  # 다음 단의 첫 줄
        ({}, {"left": 150, "right": 200}),  # 옆 단
        ({}, {"left": -50, "right": -5}),
        ({}, {"direction": (0.0, 1.0)}),
    ],
)
def test_한_문단의_꽉_찬_줄이_아니면_잇지_않는다(line, after):
    lines = [SPACED, replace(SPLIT, **line), replace(END, **after)]
    assert breaks(lines, wraps_mark_spaces=True)[1] == "\n"


def test_단의_오른쪽_끝은_가로로_겹치는_줄로만_잰다():
    beside = Line("오른쪽 단", 10, 100, 150, 250)
    assert breaks([SPACED, SPLIT, END, beside], wraps_mark_spaces=True)[1] == ""


def test_표의_행은_칸_사이가_벌어져_있다():
    [row] = to_lines(glyphs("사원") + glyphs("팀장", x=80))
    assert row.columns and row.text == "사원 팀장"
    assert not to_lines(glyphs("사원 팀장"))[0].columns


# 표 칸. 칸은 x 0~104, 여백 6이라 글이 들어갈 폭은 92, 글자 크기 10


def grid(*boxes: tuple[float, float, float, float], area: float = 100_000) -> Grid:
    """boxes: 칸마다 왼쪽, 아래, 오른쪽, 위"""
    drawn = Grid(area)
    for x0, y0, x1, y1 in boxes:
        drawn.add(x0, y0, x0, y1)
        drawn.add(x1, y1, x1, y0)
        drawn.add(x0, y0, x1, y0)
        drawn.add(x1, y1, x0, y1)
    return drawn


CELL = (0, 60, 104, 115)
BODY = glyphs("본문은 표보다 넓어 칸이 꽉 차도 쪽의 끝까지 오지 않는다", y=200)
FIRST = glyphs("모든 직원은 실제회", x=6)  # 폭 90


def joined(*drawn: list[Glyph], cells: Grid) -> str:
    lines = to_lines([g for part in drawn for g in part], cells)
    ends = breaks(lines, wraps_mark_spaces=True)
    return "".join(line.text + end for line, end in zip(lines, ends, strict=True)).strip()


def test_표_칸에서는_칸이_꽉_찼는지_본다():
    after = glyphs("사 규정을", x=6, y=85)
    assert joined(BODY, FIRST, after, cells=grid(CELL)).endswith("실제회사 규정을")
    assert joined(BODY, FIRST, after, cells=Grid()).endswith("실제회\n사 규정을")
    # 첫 글자가 들어갈 자리가 남았으면 새 문단이다
    short = glyphs("모든 직원은 실제", x=6)
    assert joined(short, after, cells=grid(CELL)) == "모든 직원은 실제\n사 규정을"


def test_뒤에_붙은_문장부호까지_들어가지_않으면_꽉_찬_것이다():
    # 남은 폭 12에 "다"는 들어가고 "다."는 들어가지 않는다
    short = glyphs("모든 직원은 실제", x=6)
    assert joined(short, glyphs("다. 또", x=6, y=85), cells=grid(CELL)) == "모든 직원은 실제다. 또"
    assert joined(short, glyphs("다 또", x=6, y=85), cells=grid(CELL)) == "모든 직원은 실제\n다 또"
    tight = grid((0, 60, 102.5, 115))  # 0.5가 남는 것은 오차다
    assert joined(short, glyphs("다 또", x=6, y=85), cells=tight) == "모든 직원은 실제다 또"


def test_표_칸에서_공백_뒤에_바뀐_줄도_공백을_그리는_문서라는_증거다():
    after = glyphs("회사 규정을", x=6, y=85)  # 남은 폭 12에 "회"는 들어가고 " 회"는 들어가지 않는다
    assert marks_spaces([to_lines(glyphs("모든 직원은 실제 ", x=6) + after, grid(CELL))])
    # 문단 끝에 친 공백은 증거가 아니다
    assert not marks_spaces([to_lines(glyphs("모든 직원은 회 ", x=6) + after, grid(CELL))])


def test_다른_칸의_줄은_잇지_않는다():
    rows = grid((0, 95, 104, 115), (0, 60, 104, 95))
    assert joined(FIRST, glyphs("사 규정을", x=6, y=85), cells=rows).count("\n") == 1
    columns = grid(CELL, (104, 60, 208, 115))
    assert joined(FIRST, glyphs("사 규정을", x=110, y=85), cells=columns).count("\n") == 1
    for edge in ((0, 95, 104, 115), (0, 60, 104, 96)):  # 표 아래의 본문, 표 위의 본문
        assert joined(FIRST, glyphs("사 규정을", x=6, y=85), cells=grid(edge)).count("\n") == 1


def test_가운데_맞춘_칸은_남은_폭으로_본다():
    # 왼쪽에 맞춘 줄이 여백(6)을 알려 준다
    left = glyphs("기준", x=6, y=70)
    centered = glyphs("본부장 승인", x=18)  # 폭 55
    after = glyphs("부장 승인", x=23, y=85)
    assert joined(centered, after, left, cells=grid(CELL)) == "본부장 승인\n부장 승인\n기준"


def test_가운데_맞춘_칸만_있으면_들여쓴_만큼을_여백으로_보지_않는다():
    items = glyphs("본부장 승인", x=24.5), glyphs("부장 승인", x=29.5, y=85)
    assert joined(*items, cells=grid(CELL)) == "본부장 승인\n부장 승인"


@pytest.mark.parametrize("split", [0, 1])
def test_한_칸_안에서_열로_나뉜_글은_잇지_않는다(split):
    # 넓은 칸 하나에 항목을 두 열로 놓았다. 한 줄만 나뉘어도 문장이 아니다
    rows = [glyphs("모든 직원은 실제회", x=6), glyphs("사 규정을", x=6, y=85)]
    y = 100 - 15 * split
    rows[split] = glyphs("소속", x=6, y=y) + glyphs("총무팀", x=66, y=y)
    assert joined(*rows, cells=grid(CELL)).count("\n") == 1


def test_칸의_여백은_가장_바짝_붙은_줄로_잰다():
    left = glyphs("기준", x=2, y=70)  # 여백 2
    items = glyphs("본부장 승인", x=9.5), glyphs("부장 승인", x=14.5, y=85)
    assert joined(*items, left, cells=grid((0, 60, 74, 115))) == "본부장 승인\n부장 승인\n기준"


def test_폭이_없는_글자가_칸의_선_위에_있어도_읽는다():
    drawn = [Glyph(char, 0, 0, 100, 10) for char in "ab"]
    [line] = to_lines(drawn, grid(CELL))
    assert line.text == "ab" and line.last is None


def test_좁은_칸의_줄바꿈은_새_항목일_때가_많아_잇지_않는다():
    items = glyphs("승인부장", x=6), glyphs("부장", x=6, y=85)
    assert joined(*items, cells=grid((0, 60, 52, 115))) == "승인부장\n부장"
    items = glyphs("승인받을부장", x=6), glyphs("부장", x=6, y=85)
    assert joined(*items, cells=grid((0, 60, 72, 115))) == "승인받을부장부장"


def test_한_행의_칸들이_한_줄이_되어도_끝나는_칸에서_이어진다():
    cells = grid((0, 60, 50, 115), (50, 60, 154, 115))
    row = glyphs("구분", x=6) + glyphs("모든 직원은 실제회", x=56)
    after = glyphs("사 규정을", x=56, y=85)
    assert joined(row, after, cells=cells) == "구분 모든 직원은 실제회사 규정을"
    row = glyphs("구분", x=6) + glyphs("모든 직원은 실제", x=56)
    assert joined(row, after, cells=cells) == "구분 모든 직원은 실제\n사 규정을"


def test_바깥_세로선이_없는_칸은_폭을_모른다():
    drawn = Grid(100_000)
    drawn.add(100, 60, 100, 120)
    drawn.add(0, 60, 200, 60)
    drawn.add(0, 120, 200, 120)
    assert drawn.cell(drawn.row(90), 50, 90) is drawn.cell(drawn.row(90), 150, 90) is None


def test_칸의_아랫선에_붙은_글도_그_칸에_있다():
    [line] = to_lines(FIRST, grid((0, 98, 104, 115)))  # 기준선은 100
    assert line.last


def test_쪽의_테두리나_글자_배경은_칸이_아니다():
    [line] = to_lines(FIRST, grid(CELL, area=1000))
    assert line.first is line.last is None
    [line] = to_lines(FIRST, grid((6, 97, 96, 110)))  # 형광펜: 글에 딱 붙었다
    assert line.first is line.last is None
    turned = [replace(g, direction=(0.0, 1.0)) for g in FIRST]
    assert to_lines(turned, grid(CELL))[0].last is None


def test_선이_너무_많은_쪽은_칸을_찾지_않는다(monkeypatch):
    monkeypatch.setattr(pdf, "MAX_RULES", 4)
    assert to_lines(FIRST, grid(CELL))[0].last
    assert to_lines(FIRST, grid(CELL, CELL))[0].last is None


def test_그린_선과_사각형에서_칸을_찾는다():
    device = pdf._GlyphDevice(None, lambda count: None)
    page = type("Page", (), {"mediabox": (0, 0, 300, 400)})
    device.begin_page(page, (1, 0, 0, 1, 0, 0))
    device.set_ctm((2, 0, 0, 2, 10, 0))  # 두 배로 키우고 오른쪽으로 10
    box = [("m", 0, 30), ("l", 40, 30), ("l", 40, 60), ("l", 0, 60), ("h",)]
    beside = [(op, *(n + 60 * (i == 0) for i, n in enumerate(at))) for op, *at in box]
    device.paint_path(None, True, False, False, box + beside)
    # 짧은 선, 비스듬한 선, 곡선, 옆에 있는 선은 칸의 경계가 아니다
    device.paint_path(None, True, False, False, [("m", 19.5, 40), ("l", 20.5, 40)])
    device.paint_path(None, True, False, False, [("m", 15, 40), ("l", 25, 50)])
    device.paint_path(None, True, False, False, [("m", 45, 40), ("l", 55, 40)])
    device.paint_path(None, True, False, False, [("m", 20, 44), ("l", 20, 45)])
    device.paint_path(None, True, False, False, [("m", 15, 30), ("l", 25, 60)])
    device.paint_path(None, True, False, False, [("m", 20, 30), ("c", 0, 0, 9, 9, 20, 60)])
    _, drawn = device.take()
    assert drawn.cell(drawn.row(90), 50, 90) == pdf.Cell(10, 90, 60, 120)
    assert drawn.cell(drawn.row(90), 150, 90) == pdf.Cell(130, 210, 60, 120)
    assert drawn.cell(drawn.row(90), 5, 90) is drawn.cell(drawn.row(90), 220, 90) is None
    assert drawn.row(130) == []
    device.begin_page(page, (1, 0, 0, 1, 0, 0))
    assert device.take()[1].row(90) == []  # 쪽마다 새로


# 한글이 만든 PDF


def write_hancom_pdf(path: Path, content: bytes, unicodes: dict[int, str]) -> Path:
    """한글 2020처럼 글꼴 이름의 공백을 그대로 적고 CID 글꼴의 종류를 Type1로 적은 한 쪽 PDF.
    글자 폭은 모두 글꼴 크기와 같다"""
    pairs = b"".join(b"<%04x> <%s>\n" % (cid, code.encode()) for cid, code in unicodes.items())
    cmap = b"1 begincodespacerange\n<0000> <ffff>\nendcodespacerange\n"
    cmap += b"%d beginbfchar\n%sendbfchar\n" % (len(unicodes), pairs)
    name = "/BaseFont /G마켓 산스 Bold".encode("cp949")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type0 " + name + b"\n/Encoding /Identity-H"
        b" /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>",
        b"<< /Type /Font " + name + b"\n/CIDToGIDMap /Identity /Subtype /Type1 /CIDSystemInfo"
        b" << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >>"
        b" /FontDescriptor << /Type /FontDescriptor /Ascent 800 /Descent -200 >>"
        b" /W [0 [1000 1000 1000 1000 1000 1000]] >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
    ]
    data, starts = b"%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        starts.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (n, body)
    rows = b"".join(b"%010d 00000 n \n" % start for start in starts)
    trailer = b"trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % len(data)
    path.write_bytes(data + b"xref\n0 8\n0000000000 65535 f \n" + rows + trailer)
    return path


HANGUL = {1: "c9c1", 2: "c5c5", 3: "acc4", 4: "ace0", 5: "ffff"}  # 직업계고, 글자가 아닌 것


def test_글꼴_이름에_공백이_있어도_문서를_읽는다(tmp_path):
    path = write_hancom_pdf(tmp_path / "a.pdf", b"BT /F1 10 Tf 20 150 Td <0001> Tj ET", HANGUL)
    assert [page.text for page in read(path)] == ["직"]


def test_사전의_끝에_값_없이_남은_키는_버린다():
    key, value, left = LIT("Type"), LIT("Font"), LIT("Name")
    assert pdf._entries([key, value, KWD(b"Bold"), left]) == [key, value]


def test_종류를_잘못_적은_CID_글꼴도_글자_폭을_안다(tmp_path):
    # 글자마다 조금씩 당겨 적는다. 폭을 0으로 알면 글자가 거꾸로 선다
    content = b"BT /F1 10 Tf 20 150 Td [<0001> 80 <0002> 80 <0003> 80 <0004>] TJ ET"
    path = write_hancom_pdf(tmp_path / "a.pdf", content, HANGUL)
    [[line]] = pdf.Pdf(path, MB).pages(lambda count: None)
    assert (line.text, round(line.right - line.left, 1)) == ("직업계고", 37.6)


def test_글자가_아니라고_적힌_것은_글에_넣지_않는다(tmp_path):
    content = b"BT /F1 10 Tf 20 150 Td <00010002> Tj ET BT /F1 10 Tf 40 150 Td <00050003> Tj ET"
    path = write_hancom_pdf(tmp_path / "a.pdf", content, HANGUL)
    assert "\uffff" not in read(path)[0].text


# 그리기 명령 읽기


def drawn(interpreter: type[PDFPageInterpreter], *contents: bytes) -> list:
    """그리면서 연산자들이 받은 인자들"""
    args = []

    class Recorder(interpreter):
        def pop(self, n):
            args.append(super().pop(n))
            return args[-1]

    streams = [PDFStream({}, content) for content in contents]
    for n, stream in enumerate(streams, 1):
        stream.set_objid(n, 0)
    recorder = Recorder(pdf._Fonts(), PDFDevice(pdf._Fonts()))
    recorder.render_contents({}, streams)
    # 그림 스트림은 같아도 다른 객체라 글로 견준다
    shown = [[str(a) if isinstance(a, PDFStream) else a for a in popped] for popped in args]
    return [popped for popped in shown if popped] + [
        recorder.graphicstate.linewidth,
        recorder.textstate.matrix,
    ]


@pytest.mark.parametrize(
    "contents",
    [
        [b"1 0 0 -1.5 +2 .5 cm\n10 20 m 5. 6 l"],
        [b"BT /F1 12 Tf[(a b) -20 <41>]TJ ET 3 w"],
        [b"BT (1 0 0 rg) Tj%1 w\n2 w (x)' 1 2 (y)\" T* ET W*n f*"],
        [b"BT 14 TL T* 2 w ET"],
        [b"1 m 5 6 7 l 8 XX 9 w"],  # 모자란 인자, 남는 인자, 모르는 연산자
        [b"BI /W 1 /H 1 ID \x00 1 0 m EI 3 w"],
        [b"BI /W 1 /H 1 ID \x00 EI\n3 w 4 w"],
        [b"1 2 3 4 5 6 7 8 9 l true w null 4 w"],
        [b"1-2 m " + b"9" * 5000 + b" w 1 w"],
        [b" " * 65534 + b"12 34 m 5 w"],  # 읽는 단위(64KB)의 경계에 걸린 낱말
        [b" " * 65529 + b"1 2 3 4 re 5 w"],
        [b" " * 65527 + b"1 2 3 4 re 5 w"],
        [b"3 w 4", b"5 l 6 w"],  # 스트림의 경계
        [b"7 w"],
        [b""],
    ],
)
def test_그리기_명령을_한_번에_읽어도_pdfminer와_같은_것을_그린다(contents):
    assert drawn(pdf._Interpreter, *contents) == drawn(PDFPageInterpreter, *contents)


def test_자기를_다시_그리는_양식은_한_번만_그린다(tmp_path):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    font = DictionaryObject({NameObject(k): NameObject(v) for k, v in font.items()})
    form = StreamObject()
    form._data = TEXT + b" /X Do"
    form.update({NameObject("/Type"): NameObject("/XObject")})
    form.update({NameObject("/Subtype"): NameObject("/Form")})
    form[NameObject("/BBox")] = ArrayObject([NumberObject(n) for n in (0, 0, 300, 300)])
    shape = writer._add_object(form)
    resources = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            NameObject("/XObject"): DictionaryObject({NameObject("/X"): shape}),
        }
    )
    form[NameObject("/Resources")] = page[NameObject("/Resources")] = resources
    contents = StreamObject()
    contents._data = b"/X Do"
    page[NameObject("/Contents")] = writer._add_object(contents)
    writer.write(tmp_path / "a.pdf")
    assert read(tmp_path / "a.pdf")[0].text.strip() == "Travel policy"


# 압축 폭탄


def write_stream_pdf(path: Path, data: bytes, *filters: str) -> Path:
    """내용 스트림이 이미 압축된 data인 한 쪽 PDF"""
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    stream = StreamObject()
    stream._data = data
    stream[NameObject("/Filter")] = ArrayObject([NameObject(f"/{name}") for name in filters])
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    font = DictionaryObject({NameObject(k): NameObject(v) for k, v in font.items()})
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    writer.write(path)
    return path


TEXT = b"BT /F1 10 Tf 20 150 Td (Travel policy) Tj ET"
BLANKS = b" " * (20 * MB)


def test_가운데가_깨진_스트림은_빈_글로_본다():
    assert pdf._inflate(b"not zlib", 100) == b""


def test_predictor를_쓴_스트림을_푼다():
    rows = b"\x02" + b"\x01" * 4 + b"\x02" + b"\x01" * 4  # PNG Up: 윗줄에 더한다
    params = {"Predictor": 12, "Columns": 4}
    attrs = {"Filter": next(iter(pdf.LITERALS_FLATE_DECODE)), "DecodeParms": params}
    stream = pdf._Stream(attrs, zlib.compress(rows), None, pdf._Budget(100))
    assert stream.get_data() == b"\x01" * 4 + b"\x02" * 4
    # predictor가 줄인 뒤의 8바이트는 상한 안이지만 푼 것은 10바이트다. 잘린 글을 내지 않는다
    stream = pdf._Stream(attrs, zlib.compress(rows), None, pdf._Budget(9))
    with pytest.raises(pdf.TooLarge):
        stream.get_data()


def run_length(data: bytes) -> bytes:
    return bytes([len(data) - 1]) + data + b"\x80"


@pytest.mark.parametrize(
    ("data", "filters"),
    [
        (zlib.compress(TEXT), ["FlateDecode"]),
        (zlib.compress(zlib.compress(TEXT)), ["FlateDecode", "FlateDecode"]),
        (zlib.compress(TEXT).hex().encode() + b">", ["ASCIIHexDecode", "FlateDecode"]),
        (run_length(TEXT), ["RunLengthDecode"]),
        (zlib.compress(TEXT)[:-4] + b"abcd", ["FlateDecode"]),  # 검사합만 깨졌다
        (zlib.compress(TEXT)[:-4], ["FlateDecode"]),  # 끝이 잘렸다
    ],
)
def test_필터를_씌운_스트림을_푼다(tmp_path, data, filters):
    path = write_stream_pdf(tmp_path / "a.pdf", data, *filters)
    assert read(path)[0].text == "Travel policy"


@pytest.mark.parametrize(
    ("data", "filters"),
    [
        (zlib.compress(BLANKS), ["FlateDecode"]),
        (zlib.compress(zlib.compress(BLANKS)), ["FlateDecode", "FlateDecode"]),
        (zlib.compress(BLANKS)[:-4] + b"abcd", ["FlateDecode"]),
        (b"\0\0" + zlib.compress(BLANKS)[2:], ["FlateDecode"]),  # 머리가 깨졌다
        (b"\x81 " * (MB // 64), ["RunLengthDecode"]),
        (b"z" * (MB // 2) + b"~>", ["ASCII85Decode"]),  # z 하나가 0 네 바이트다
        (BLANKS[: 2 * MB], []),  # 필터가 없어도 읽는 크기다
    ],
)
def test_풀면_상한을_넘는_스트림은_다_풀지_않고_건너뛴다(tmp_path, data, filters):
    path = write_stream_pdf(tmp_path / "bomb.pdf", data, *filters)
    tracemalloc.start()
    try:
        with pytest.raises(Unreadable, match="압축 폭탄.*상한 1.0MB"):
            read(path, Limits(max_unzipped=MB))
        assert tracemalloc.get_traced_memory()[1] < 10 * MB
    finally:
        tracemalloc.stop()


def test_LZW는_풀어_가며_크기를_재고_넘으면_멈춘다():
    # 256(비우기), "a", 그 뒤로 방금 만든 부호를 되풀이: 부호 하나가 점점 긴 글이 된다
    codes = [256, 97, *range(258, 500)]
    bits = "".join(f"{c:09b}" if i <= 253 else f"{c:010b}" for i, c in enumerate(codes))
    data = int(bits.ljust(-(-len(bits) // 8) * 8, "0"), 2).to_bytes(-(-len(bits) // 8))
    name = next(iter(pdf.LITERALS_LZW_DECODE))
    full = pdf._lzw_size(data, MB)
    assert full == len(pdf.PDFStream({"Filter": name}, data).get_data()) > 10_000
    assert 1000 < pdf._lzw_size(data, 1000) < 2000
    with pytest.raises(pdf.TooLarge):
        pdf._Stream({"Filter": name}, data, None, pdf._Budget(full - 1))._checked(name, data)


def test_RunLength는_실제로_푸는_크기로_센다(tmp_path):
    # 그대로 옮기는 구간은 거의 커지지 않는다. 입력 길이의 배수로 어림하면 정상 파일을 막는다
    data = b"\x7f" + b" " * 128 + b"\xff "  # 128바이트 그대로 + 2번 되풀이
    data = data * 100 + run_length(TEXT)
    path = write_stream_pdf(tmp_path / "a.pdf", data, "RunLengthDecode")
    assert read(path, Limits(max_unzipped=20_000))[0].text == "Travel policy"
    size = 130 * 100 + len(TEXT)
    name = next(iter(pdf.LITERALS_RUNLENGTH_DECODE))
    assert pdf._run_length_size(data) == len(pdf.PDFStream({"Filter": name}, data).get_data())
    assert pdf._run_length_size(data) == size


def test_푼_크기는_파일의_모든_스트림을_더한다():
    budget = pdf._Budget(10)
    budget.spend(6)
    with pytest.raises(pdf.TooLarge):
        budget.spend(5)
    budget.spend(4)

    flate = {"Filter": next(iter(pdf.LITERALS_FLATE_DECODE))}
    budget = pdf._Budget(10)
    streams = [pdf._Stream(flate, zlib.compress(b"123456"), None, budget) for _ in range(2)]
    assert streams[0].get_data() == b"123456"
    with pytest.raises(pdf.TooLarge):
        streams[1].get_data()


def test_쪽_하나의_글자_수가_상한을_넘으면_쪽을_다_읽지_않는다(tmp_path):
    counts = []

    def stop_at_five(count: int) -> None:
        counts.append(count)
        if count == 5:
            raise Unreadable("그만")

    path = write_stream_pdf(tmp_path / "a.pdf", zlib.compress(TEXT), "FlateDecode")
    with pytest.raises(Unreadable):
        list(pdf.Pdf(path, MB).pages(stop_at_five))
    assert counts == [1, 2, 3, 4, 5]
