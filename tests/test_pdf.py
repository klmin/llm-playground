"""PDF 글자 자리로 줄·띄어쓰기·줄바꿈 되살리기, 압축 폭탄 (모델·네트워크 없음)."""

import tracemalloc
import zlib
from dataclasses import replace
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    NameObject,
    StreamObject,
)

from playground.rag import pdf
from playground.rag.pdf import Glyph, Line, breaks, marks_spaces, to_lines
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
    return advance, device.take()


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
