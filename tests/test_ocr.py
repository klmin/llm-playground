"""스캔한 쪽 읽기. 모델 없이 그림과 글자 자리로 확인한다. 실제 모델은 OCR_MODEL_TEST=1이면 쓴다"""

import os
import random
import time
from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pdfium = pytest.importorskip("pypdfium2")

from playground.rag import ocr, readers  # noqa: E402
from playground.rag.check import compare  # noqa: E402
from playground.rag.ocr import Box, Char  # noqa: E402
from playground.rag.pdf import Line  # noqa: E402
from playground.rag.readers import Limits, OcrUnavailable, Unreadable  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
HANDBOOK = FIXTURES / "handbook.pdf"
ON = Limits(max_ocr_pages=10)
SIZE = 30  # 그림 속 글자 크기


def paper(width=800, height=400):
    return np.full((height, width), 240, np.uint8)


def write(image, text, left=40, y=100, narrow=0.9):
    """글자를 바둑판무늬로 그리고 (자리, 글자들)을 돌려준다. 공백은 글자 크기의 0.3배"""
    chars, x = [], float(left)
    for char in text:
        if char == " ":
            x += 0.3 * SIZE
            continue
        ink = SIZE * (0.55 if char == "1" else narrow)
        start = round(x + (SIZE - ink) / 2)
        rows, columns = np.ogrid[y - 12 : y + 12, start : round(start + ink)]
        image[y - 12 : y + 12, start : round(start + ink)][(rows // 4 + columns // 4) % 2 == 0] = 20
        chars.append(Char(char, x + SIZE / 2))
        x += SIZE
    return Box((left + x) / 2, y, x - left, 40), chars


def spaced_text(image, box, chars, **tight):
    return "".join(
        glyph.text for glyph in ocr.spaced(ocr.measure(image, box, chars, SIZE), **tight)
    )


def test_글자_사이의_빈_폭으로_띄어쓰기를_살린다():
    image = paper()
    text = "연차는 다음 해 삼월까지 쓴다"
    assert spaced_text(image, *write(image, text)) == text
    assert spaced_text(255 - image, *write(paper(), text)) == text  # 어두운 바탕


def test_자간이_넓은_쪽은_붙은_글자_사이의_폭만큼_기준을_높인다():
    image = paper()
    box, chars = write(image, "가나다라마바사아자차카타파하 가나다라마바사", narrow=0.7)
    text = ocr.measure(image, box, chars, SIZE)
    tight = ocr.tightness([text])
    assert tight == pytest.approx(0.3, abs=0.05)
    assert spaced_text(image, box, chars).count(" ") == 20  # 쪽을 보지 않으면 모두 띄운다
    assert spaced_text(image, box, chars, tight=tight).count(" ") == 1
    assert ocr.tightness([]) == ocr.TIGHT


def test_숫자_뒤의_한글은_벌어져_있어도_붙이고_한글_뒤의_숫자는_띄운다():
    def read(word, width):
        chars = [Char(char, i * 30.0) for i, char in enumerate(word)]
        text = ocr.Text(Box(15, 0, 60, 40), chars, 30.0, [(15.0, width)])
        return "".join(glyph.text for glyph in ocr.spaced(text))

    assert [read("3개", 0.35), read("전3", 0.35), read("5이", 0.5)] == ["3개", "전 3", "5 이"]
    # 낫표 안쪽은 글꼴 때문에 벌어져 있다
    assert [read("「법", 0.6), read("법」", 0.6)] == ["「법", "법」"]
    assert [read("【법", 0.6), read("법】", 0.6)] == ["【법", "법】"]
    assert [read("」제", 0.6), read("은「", 0.6)] == ["」 제", "은 「"]


def test_밑줄이_지나가도_띄어쓰기를_살린다():
    image = paper()
    drawn = write(image, "연차는 다음 해")
    image[113:115, :] = 20
    assert spaced_text(image, *drawn) == "연차는 다음 해"


def test_폭이_좁은_1은_더_비어_보여도_띄우지_않는다():
    image = paper()
    assert spaced_text(image, *write(image, "연차는 1년마다 11일")) == "연차는 1년마다 11일"


def test_넣은_공백_말고는_to_lines가_띄우지_않는다():
    image = paper()
    glyphs = ocr.spaced(ocr.measure(image, *write(image, "가나다 라마바", narrow=0.8), SIZE))
    assert [line.text for line in ocr.to_lines(glyphs)] == ["가나다 라마바"]


def test_CTC는_이어진_같은_글자를_하나로_빈칸으로_나뉜_것은_둘로_읽는다():
    chars = ["", "가", "나", " "]
    steps = np.full((8, 4), 0.01)
    for at, char in enumerate([0, 1, 1, 0, 1, 3, 2, 0]):
        steps[at, char] = 0.9
    # 모델이 낸 공백은 버린다
    assert ocr._decode(steps, chars) == [("가", 2.0, 0.9), ("가", 4.5, 0.9), ("나", 6.5, 0.9)]
    assert ocr._decode(steps * 0.3, chars) == []  # 글이 아닌 얼룩


def painted(monkeypatch, *shapes, size=(320, 640)):
    """모델이 (왼쪽, 위, 오른쪽, 아래)마다 글이라고 칠했을 때 찾는 자리들"""
    likely = np.zeros((1, 1, *size), np.float32)
    for left, top, right, bottom in shapes:
        likely[0, 0, top:bottom, left:right] = 0.9
    monkeypatch.setattr(ocr, "load", lambda: ocr.Models(lambda x: likely, None, []))
    return sorted(ocr.find_boxes(np.full(size, 240, np.uint8)), key=lambda box: box.y)


def test_줄_끝에서_이어진_여러_줄은_줄마다_나눈다(monkeypatch):
    lines = [(40, 20 + 20 * n, 600, 30 + 20 * n) for n in range(4)]
    apart = [(40, 200, 600, 210), (40, 240, 600, 250), (40, 280, 600, 290)]
    expected = painted(monkeypatch, *lines, *apart)
    assert len(expected) == 7
    # 줄 끝의 글자가 위아래로 이어졌다. 양끝이 다 이어지기도 한다
    left, right = (40, 20, 55, 90), (585, 20, 600, 90)
    assert painted(monkeypatch, *lines, right, *apart) == expected
    assert painted(monkeypatch, *lines, left, right, *apart) == expected


@pytest.mark.parametrize("n", [0, 1, 3])
def test_이어진_문단의_짧은_줄도_남긴다(monkeypatch, n):
    lines = [(40, 20 + 25 * i, 60 if i == n else 600, 30 + 25 * i) for i in range(4)]
    apart = [(40, 200, 600, 210), (40, 240, 600, 250), (40, 280, 600, 290)]
    boxes = painted(monkeypatch, *lines, (40, 20, 55, 105), *apart)
    assert boxes == painted(monkeypatch, *lines, *apart)
    assert len(boxes) == 7 and boxes[n].width < 100


def test_끊긴_줄의_끝을_짧은_줄로_보지_않는다(monkeypatch):
    lines = [(40, 20 + 25 * i, 575 if i == 1 else 600, 30 + 25 * i) for i in range(4)]
    apart = [(40, 200, 600, 210), (40, 240, 600, 250), (40, 280, 600, 290)]
    ends = [(40, 20, 55, 105), (585, 20, 600, 105)]
    assert len(painted(monkeypatch, *lines, *ends, *apart)) == 7


@pytest.mark.parametrize(
    "crumbs",
    [
        [(300, 32, 330, 45), (310, 30, 315, 32)],  # 높이 솟은 글자가 윗줄에 살짝 닿았다
        [(300, 105, 310, 109)],  # 마지막 줄 아래로 삐져나왔다
    ],
)
def test_부스러기의_높이를_줄_간격으로_보지_않는다(monkeypatch, crumbs):
    lines = [(40, 20 + 25 * i, 600, 30 + 25 * i) for i in range(4)]
    apart = [(40, 200, 600, 210), (40, 240, 600, 250), (40, 280, 600, 290)]
    assert len(painted(monkeypatch, *lines, (40, 20, 55, 105), *crumbs, *apart)) == 7


def test_첫_줄_위로_삐져나온_부스러기는_줄에_넣지_않는다(monkeypatch):
    lines = [(40, 20 + 25 * i, 600, 30 + 25 * i) for i in range(4)]
    apart = [(40, 200, 600, 210), (40, 240, 600, 250), (40, 280, 600, 290)]
    crumbed = painted(monkeypatch, *lines, (40, 20, 55, 105), (300, 13, 310, 20), *apart)
    assert crumbed == painted(monkeypatch, *lines, *apart)


@pytest.mark.parametrize(
    "title",
    [
        # "工"처럼 가로획이 긴 글자. 굵으면 획이 줄만큼 두껍다
        [(40, 20, 100, 24), (40, 50, 100, 54), (65, 20, 75, 54)],
        [(40, 20, 100, 30), (40, 60, 100, 70), (60, 20, 80, 70)],
        # 옆으로 이어진 큰 글자들
        [(40, 20, 140, 24), (40, 50, 140, 54), *((x, 20, x + 25, 54) for x in (45, 80, 110))],
    ],
)
def test_큰_글자는_줄로_나누지_않는다(monkeypatch, title):
    lines = [(40, 100 + 30 * n, 600, 110 + 30 * n) for n in range(4)]
    assert len(painted(monkeypatch, *title, *lines)) == 5


def stacked(image, text, x=100, y=60, pitch=40):
    """글자를 세로로 쓰고 (모두를 덮은 자리, 글자마다의 자리들)"""
    boxes = [write(image, char, x - SIZE / 2, y + n * pitch)[0] for n, char in enumerate(text)]
    height = (len(text) - 1) * pitch + 24
    return Box(x, y + (len(text) - 1) * pitch / 2, SIZE + 4, height + 8), boxes


@pytest.fixture
def read_height(monkeypatch):
    """자리마다 글자 대신 자리의 높이를 읽는다"""

    def recognize(image, boxes):
        return [[Char(str(round(box.y)), box.x)] for box in boxes]

    monkeypatch.setattr(ocr, "recognize", recognize)


def test_세로로_늘어선_글자는_하나씩_나눠_읽는다(read_height):
    image = paper(400, 400)
    whole, chars = stacked(image, "총민재인")
    line = (Box(300, 60, 90, 40), [Char("옆", 300)])
    found = ocr.unstack(image, [line, (whole, [])])
    assert found[0] == line  # 가로로 쓴 자리는 그대로
    assert [text[0].text for _, text in found[1:]] == ["60", "100", "140", "180"]
    assert [box.x for box, _ in found[1:]] == [box.x for box in chars]


@pytest.mark.parametrize("sure", [0.9, 0.0])
def test_나눠_읽은_글자가_더_확실할_때만_나눈다(monkeypatch, sure):
    image = paper(400, 400)
    image[40:58, 97:103] = image[72:80, 97:103] = 20  # "!"
    whole = (Box(100, 60, 12, 44), [Char("!", 100, sure)] if sure else [])
    monkeypatch.setattr(ocr, "recognize", lambda _, boxes: [[Char("1", 100, 0.8)] for _ in boxes])
    found = ocr.unstack(image, [whole])
    assert found == [whole] if sure else len(found) == 2


def test_가운데가_빈_글자는_둘로_나누지_않는다(read_height):
    image = paper(400, 400)
    for y in (60, 110):  # "으": 동그라미와 가로획 사이가 비어 있다
        image[y - 12 : y, 90:110] = 20
        image[y + 6 : y + 11, 86:114] = 20
    found = ocr.unstack(image, [(Box(100, 85, 34, 90), [])])
    assert len(found) == 2
    # 한 글자뿐이거나 빈 자리면 읽은 대로 둔다
    image = paper(400, 400)
    write(image, "1", left=85, y=60)
    alone = [(Box(100, 60, 20, 34), [Char("1", 100)]), (Box(300, 200, 30, 90), [])]
    assert ocr.unstack(image, alone) == alone


def read_page(monkeypatch, image, found):
    monkeypatch.setattr(ocr, "upright", lambda image: (image, found))
    return [line.text for line in ocr.read(image)]


def framed(*xs, bottom=230, text="세무과"):
    """칸마다 text를 세로로 쓴 쪽"""
    image = paper(600, 400)
    found = []
    for x in xs:
        cv2.rectangle(image, (x - 40, 30), (x + 40, bottom), 60, 2)
        boxes = stacked(image, text, x)[1]
        found += [(box, [Char(char, box.x)]) for box, char in zip(boxes, text, strict=True)]
    return image, found


def test_한_칸에_세로로_쓴_낱말은_한_줄로_읽는다(monkeypatch):
    assert read_page(monkeypatch, *framed(100, 300)) == ["세무과 세무과"]
    # 세로로 긴 낱말도 옆 칸의 글과 섞이지 않는다
    page = framed(100, 200, text="문화위생안전", bottom=300)
    assert read_page(monkeypatch, *page) == ["문화위생안전 문화위생안전"]


def test_칸이_다르거나_칸이_없으면_세로로_잇지_않는다(monkeypatch):
    image, found = framed(100)
    for y in (80, 120):
        cv2.line(image, (60, y), (140, y), 60, 2)
    assert read_page(monkeypatch, image, found) == ["세", "무", "과"]
    image, found = paper(600, 400), framed(100)[1]
    assert read_page(monkeypatch, image, found) == ["세", "무", "과"]
    assert read_page(monkeypatch, *framed(100, text="123")) == ["1", "2", "3"]
    image, found = framed(100)
    found = [(box, [*chars, Char("장", box.x + 20)]) for box, chars in found]  # 두 글자씩
    assert len(read_page(monkeypatch, image, found)) == 3


@pytest.fixture
def directions(monkeypatch):
    """왼쪽 위에 검은 표시가 있어야 바로 선 쪽. 줄마다의 (바로 섰을 때, 돌아갔을 때) 확률을 정하면
    읽은 줄 수가 쌓이는 목록을 준다. 0이면 글로 보이지 않는 줄이다"""

    def set_lines(*sure):
        read = []

        def recognize(image, boxes):
            read.append(len(boxes))
            turned = int(image[0, 0] != 0)
            found = [sure[round(box.y)][turned] for box in boxes]
            return [[Char("가", 0, p), Char("나", 9, p)] if p else [] for p in found]

        boxes = [Box(50, i, 90 - i, 1) for i in range(len(sure))]
        monkeypatch.setattr(ocr, "find_boxes", lambda image: boxes)
        monkeypatch.setattr(ocr, "recognize", recognize)
        return read

    return set_lines


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_옆으로_눕거나_뒤집힌_쪽은_바로_세워_읽는다(directions, turns):
    page = paper(60, 40)
    page[0, 0] = 0
    read = directions(*[(0.95, 0.6)] * 20)
    image, found = ocr.upright(np.rot90(page, turns))
    assert np.array_equal(image, page)
    assert len(found) == 20 and found[0][1][0].sure == 0.95
    # 바로 선 쪽은 한 번만, 돌아간 쪽은 방향마다 몇 줄씩 보고 다시 읽는다
    assert read == ([20] if turns == 0 else [20, *[ocr.SAMPLE] * 4, 20])


def test_글로_보이지_않아_버린_줄이_많은_쪽도_돌려_본다(directions):
    page = paper(60, 40)
    page[0, 0] = 0
    directions(*[(0.9, 0.95)] * 3, *[(0.9, 0)] * 3)  # 돌아간 쪽에서도 몇 줄은 그럴듯하다
    assert np.array_equal(ocr.upright(np.rot90(page, 2))[0], page)


def test_방향은_긴_줄로_가린다(directions):
    page = paper(60, 40)
    page[0, 0] = 0
    directions(*[(0.95, 0.5)] * ocr.SAMPLE, *[(0.3, 0.9)] * 12)
    assert np.array_equal(ocr.upright(np.rot90(page, 2))[0], page)


def test_글자마다_모델이_낸_확률을_남긴다(monkeypatch):
    steps = np.array([[[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]]])
    monkeypatch.setattr(ocr, "load", lambda: ocr.Models(None, lambda x: steps, ["", "가"]))
    [chars] = ocr.recognize(paper(), [Box(100, 100, 90, 40)])
    assert [char.sure for char in chars] == [0.9, 0.7]


def test_바로_섰지만_흐린_쪽은_그대로_둔다(directions):
    page = paper(60, 40)
    page[0, 0] = 0
    read = directions((0.6, 0.4), (0.7, 0.5))
    assert np.array_equal(ocr.upright(page)[0], page) and len(read) == 5
    read = directions()
    assert ocr.upright(page)[1] == [] and len(read) == 1  # 빈 쪽은 돌려 보지 않는다


def rereading(monkeypatch, again):
    """줄마다 (글, 확률)로 읽은 쪽을 다시 읽는다. again: 다시 읽은 (글, 확률). None은 글이 아니다"""
    asked = []

    def recognize(image, boxes):
        asked.append((image, [box.y for box in boxes]))
        return [[Char(*again[box.y])] if again[box.y] else [] for box in boxes]

    def reread(image, *lines, height=40):
        found = [
            (Box(100, y, 160, height), [Char(text, 100, sure)] if text else [])
            for y, text, sure in lines
        ]
        return ["".join(c.text for c in chars) for _, chars in ocr.reread(image, found)]

    again = {y: (text, 100, sure) if text else None for y, (text, sure) in again.items()}
    monkeypatch.setattr(ocr, "recognize", recognize)
    return reread, asked


def test_자신_없게_읽은_줄만_다시_읽고_더_확실한_쪽을_쓴다(monkeypatch):
    again = {80: ("좋", 0.85), 120: ("엉", 0.55), 160: ("새", 0.7), 200: (None, 0)}
    reread, asked = rereading(monkeypatch, again)
    lines = (40, "확", 0.95), (80, "나", 0.6), (120, "낫", 0.7), (160, "", 0), (200, "글", 0.6)
    assert reread(paper(), *lines) == ["확", "좋", "낫", "새", "글"]
    assert [heights for _, heights in asked] == [[80, 120, 160, 200]]


def test_쪽을_읽을_때_자신_없는_줄을_다시_읽는다(monkeypatch):
    rereading(monkeypatch, {100: ("좋", 0.85)})
    assert read_page(monkeypatch, paper(), [(Box(100, 100, 40, 40), [Char("나", 100, 0.6)])]) == [
        "좋"
    ]


def test_모두_확실하면_다시_읽지_않는다(monkeypatch):
    reread, asked = rereading(monkeypatch, {})
    assert reread(paper(), (40, "확", 0.95)) == ["확"]
    assert reread(paper()) == []
    assert not asked


@pytest.mark.parametrize("height", [30, 90])
def test_다시_읽을_때는_글자_크기에_맞춰_흐리게_해_끊긴_획을_잇는다(monkeypatch, height):
    reread, asked = rereading(monkeypatch, {100: ("이", 0.9)})
    image = np.full((400, 400), 255, np.uint8)
    dot = height // 15
    image[:, 200 : 200 + dot] = np.where(np.arange(400) // dot % 2, 255, 0)[:, None]  # 끊긴 세로획
    before = image.copy()
    reread(image, (100, "끊", 0.6), height=height)
    [(soft, _)] = asked
    stroke = soft[100:300, 200 + dot // 2]
    assert np.ptp(stroke) < 130 and stroke.max() < 230 and soft[200, 200 + 5 * dot] == 255
    assert np.array_equal(image, before)


def test_글자_크기는_한글의_간격으로_재고_비슷하면_같은_크기로_묶는다():
    def line(text, pitch, height, shake=0.0):
        """shake: 모델이 알려 준 자리가 번갈아 어긋난 폭"""
        chars, x = [], 0.0
        for i, char in enumerate(text):
            x += pitch * (0.35 if char == " " else 1)
            if char != " ":
                chars.append(Char(char, x + shake * (i % 2)))
        return Box(0, 0, x, height), chars

    lines = [
        line("복리후생 제도 안내", 28.0, 38),
        line("본문은 이보다 작은 글자다", 20.0, 27, shake=1.0),
        line("자간이 조금 다르게 재진 줄", 21.0, 28),
        line("다.", 20.0, 31),  # 짧은 줄은 높이로 어림해 가까운 크기로
        line("표지", 60.0, 90),
    ]
    title, first, second, short, cover = ocr.font_sizes(lines)
    assert title == pytest.approx(28.0)
    assert first == second == short == pytest.approx(20.5, abs=0.5)
    assert cover > 50
    assert ocr.font_sizes([line("다.", 20.0, 40)]) == [40 * ocr.SIZE_SHARE]


def test_옆_칸의_글이_두_줄_가운데에_있어도_두_줄을_섞지_않는다():
    boxes = [Box(100, 100, 100, 40), Box(400, 88, 300, 40), Box(400, 112, 300, 40)]
    rows = ocr.reading_order(boxes, ocr.Grid())
    assert not any({1, 2} <= set(row) for row in rows)
    level = [Box(300, 101, 100, 40), Box(100, 100, 100, 40)]  # 겹치지 않으면 한 줄
    assert [sorted(row) for row in ocr.reading_order(level, ocr.Grid())] == [[0, 1]]


def test_표는_선으로_칸을_찾아_행의_왼쪽_칸부터_읽는다():
    image = paper(900, 500)
    for y in (100, 200, 300):
        cv2.line(image, (50, y), (850, y + 1), 60, 2)  # 조금 기운 선
    for x in (50, 250, 850):
        cv2.line(image, (x, 100), (x, 300), 60, 2)
    boxes = [
        Box(550, 130, 500, 40),  # 0: 첫 행 오른쪽 칸 첫 줄
        Box(150, 150, 150, 40),  # 1: 첫 행 왼쪽 칸 (세로 가운데)
        Box(550, 170, 500, 40),  # 2: 첫 행 오른쪽 칸 둘째 줄
        Box(150, 250, 150, 40),  # 3
        Box(550, 250, 500, 40),  # 4
        Box(300, 400, 400, 40),  # 5: 표 아래
        Box(300, 50, 400, 40),  # 6: 표 위
    ]
    order = [i for row in ocr.reading_order(boxes, ocr.find_grid(image)) for i in row]
    assert order == [6, 1, 0, 2, 3, 4, 5]


PITCH = 50  # 줄 간격. 자리 높이는 40


def prose(left, top, count, width=600, each=4):
    """단 하나: each줄짜리 문단들. 마지막 줄은 짧고, 문단 사이는 조금 벌어진다"""
    lines = []
    for n in range(count):
        long = width if (n + 1) % each else width * 0.4
        y = top + n * PITCH + n // each * 15
        lines.append(Box(left + long / 2, y, long, 40))
    return lines


def order(boxes, image=None):
    grid = ocr.Grid() if image is None else ocr.find_grid(image)
    return [i for row in ocr.reading_order(boxes, grid) for i in row]


def shuffled(boxes):
    """(위에서 아래로 섞인 자리들, 원래 차례)"""
    mixed = sorted(boxes, key=lambda box: (box.y, box.x))
    return mixed, [mixed.index(box) for box in boxes]


def test_두_단은_제목_다음에_왼쪽_단부터_읽는다():
    title = Box(700, 60, 900, 60)
    mixed, expected = shuffled([title, *prose(100, 150, 14), *prose(760, 157, 12, each=3)])
    assert order(mixed) == expected


def test_세_단도_왼쪽_단부터_읽는다():
    columns = [
        line for left in (100, 620, 1140) for line in prose(left, 150, 16, 460, 3 + left // 500)
    ]
    mixed, expected = shuffled(columns)
    assert order(mixed) == expected


def test_다_찬_줄이_드문_세_단은_나눈_쪽을_다시_나눠_찾는다():
    # 이웃한 두 단을 함께 보면 맨 끝까지 찬 줄이 여섯 중 하나뿐이다
    columns = [prose(100 + 520 * n, 150 + 17 * n, 16, 460, 2) for n in range(3)]
    for column, short in zip(columns, (0, 2, 4), strict=True):
        for n in (short, short + 8):
            column[n] = replace(column[n], x=column[n].x - 90, width=280)
    mixed, expected = shuffled([line for column in columns for line in column])
    assert order(mixed) == expected


def test_문단_사이가_벌어지지_않은_두_단도_나눈다():
    mixed, expected = shuffled([*prose(100, 150, 12, each=99), *prose(760, 157, 12, each=99)])
    assert order(mixed) == expected


def test_걸친_줄에서_떨어져_나온_자리는_그_줄에_둔다():
    wide, piece = Box(600, 640, 1000, 40), Box(1230, 635, 200, 40)
    boxes = [*prose(100, 150, 9), *prose(760, 157, 9, each=3), wide, piece]
    boxes += [*prose(100, 700, 9), *prose(760, 707, 9, each=5)]
    assert {18, 19} in [set(row) for row in ocr.reading_order(boxes, ocr.Grid())]


def test_두_단에_걸친_문단은_단을_위아래로_나눈다():
    wide = Box(730, 640, 1260, 40)
    tail = Box(200, 688, 200, 40)
    mixed, expected = shuffled(
        [*prose(100, 150, 9), *prose(760, 157, 9, each=3), wide, tail]
        + [*prose(100, 760, 9), *prose(760, 767, 9, each=5)]
    )
    assert order(mixed) == expected


def test_양쪽_끝에_찍힌_머리글과_바닥글은_단의_글이_아니다():
    head = [Box(200, 50, 200, 40), Box(1260, 50, 200, 40)]
    foot = [Box(200, 1100, 200, 40), Box(1300, 1100, 60, 40)]
    boxes = [*head, *prose(100, 200, 14), *prose(760, 207, 14, each=3), *foot]
    mixed, expected = shuffled(boxes)
    assert order(mixed) == expected


def test_단_안의_표는_그_단에서_읽는다():
    image = paper(1500, 1200)
    for y in (420, 480, 540):
        cv2.line(image, (100, y), (700, y), 60, 2)
    for x in (100, 400, 700):
        cv2.line(image, (x, 420), (x, 540), 60, 2)
    cells = [Box(x, y, 150, 40) for y in (450, 510) for x in (250, 550)]
    left = [*prose(100, 150, 5), *cells, *prose(100, 600, 6)]
    mixed, expected = shuffled([*left, *prose(760, 157, 16, each=3)])
    assert order(mixed, image) == expected


def test_엇갈려_놓인_두_글은_위에서_아래로_읽는다():
    upper, lower = prose(760, 150, 8), prose(100, 650, 8, each=3)
    assert order([*upper, *lower]) == list(range(16))
    # 조금만 나란해도 단이 아니다
    assert order([*upper, *prose(100, 510, 8, each=3)])[:6] == list(range(6))


def test_두_단_사이의_엇갈려_놓인_글도_위에서_아래로_읽는다():
    columns = [*prose(100, 150, 9), *prose(760, 157, 9, each=3)]
    wide = Box(730, 700, 1260, 40)
    apart = [*prose(760, 760, 3), *prose(100, 920, 3)]
    mixed, expected = shuffled([*columns, wide, *apart])
    assert order(mixed) == expected


def ruled(xs, ys, size=(1500, 1200)):
    image = paper(*size)
    for y in ys:
        cv2.line(image, (xs[0], y), (xs[-1], y), 60, 2)
    for x in xs:
        cv2.line(image, (x, ys[0]), (x, ys[-1]), 60, 2)
    return image


def test_표에_이어진_글은_머리글이나_바닥글이_아니다():
    cells = [Box(x, y, 150, 40) for y in (450, 510) for x in (250, 550)]
    image = ruled((100, 400, 700), (420, 480, 540))
    below = [*cells, *(Box(400, y, 600, 40) for y in (590, 740, 790))]
    assert order(below, image) == list(range(7))
    above = [*(Box(400, y, 600, 40) for y in (170, 220, 370)), *cells]
    assert order(above, image) == list(range(7))


def test_빈_칸으로_떨어진_칸들도_한_표로_읽는다():
    image = ruled((100, 400, 700, 1000), (100, 200, 300, 400))
    cells = [Box(250, 150, 150, 40), Box(250, 250, 150, 40)]
    cells += [Box(850, 250, 150, 40), Box(250, 350, 150, 40)]
    assert order(cells, image) == [0, 1, 2, 3]


def test_나란한_두_표는_따로_읽는다():
    image = np.minimum(ruled((100, 700), (100, 200, 300)), ruled((800, 1400), (100, 200, 300)))
    cells = [Box(x, y, 150, 40) for x in (400, 1100) for y in (150, 250)]
    assert order(cells, image) == [0, 1, 2, 3]
    assert order(cells[::-1], image) == [3, 2, 1, 0]
    # 기운 쪽이라 오른쪽 표가 조금 위에 있다
    image = np.minimum(ruled((100, 700), (110, 210, 310)), ruled((800, 1400), (100, 200, 300)))
    assert order(cells, image) == [0, 1, 2, 3]


def test_위아래_두_표_사이의_글은_그_사이에서_읽는다():
    upper, lower = ruled((100, 400, 700), (100, 200)), ruled((100, 400, 700), (400, 500))
    cells = [Box(x, 150, 150, 40) for x in (250, 550)]
    between = Box(400, 300, 600, 40)
    cells += [between, *(Box(x, 450, 150, 40) for x in (250, 550))]
    assert order(cells, np.minimum(upper, lower)) == list(range(5))


def test_선이_서로_닿지_않게_그어진_표도_한_표로_읽는다():
    image = paper(1500, 1200)
    for x in (100, 400, 700):
        cv2.line(image, (x, 100), (x, 300), 60, 2)
    for y in (100, 200, 300):
        for x in (100, 400):
            cv2.line(image, (x + 20, y), (x + 280, y), 60, 2)
    cells = [Box(x, y, 150, 40) for y in (150, 250) for x in (250, 550)]
    assert order(cells, image) == [0, 1, 2, 3]


def test_쪽을_가로지르는_선은_안내와_두_단_본문을_나눈다():
    # 회의록: 선 위에는 왼쪽에 차례, 오른쪽 아래에 사회자가 있고 선 아래가 두 단이다
    notice = [Box(300, 100 + n * PITCH, 400, 40) for n in range(4)] + [Box(1250, 270, 200, 40)]
    boxes = [*notice, *prose(100, 400, 12), *prose(760, 407, 12, each=3)]
    image = paper(1500, 1200)
    cv2.line(image, (100, 340), (1360, 340), 60, 2)
    mixed, expected = shuffled(boxes)
    assert order(mixed, image) == expected


def notebook(columns, count=12, pitch=lambda n: PITCH * n):
    """가로선만 count개 그은 쪽. columns: 선의 (왼쪽, 오른쪽)들"""
    image = paper(1400, 900)
    for n in range(count):
        for left, right in columns:
            cv2.line(image, (left, 125 + pitch(n)), (right, 125 + pitch(n)), 60, 2)
    return image


def items(left, count=12, first=0):
    """짧은 항목들. 줄글과 달리 단을 다 채운 줄이 없고, 표처럼 옆 단과 나란하다"""
    widths = [120 + n * 53 % 340 for n in range(count)]
    return [
        Box(left + width / 2, 100 + PITCH * n, width, 40)
        for n, width in enumerate(widths, start=first)
    ]


NOTE = [(50, 680), (720, 1350)]


def test_줄_친_노트는_항목이_짧아도_단마다_읽는다():
    boxes, expected = shuffled(items(60) + items(730))
    image = notebook(NOTE)
    for n in range(0, 12, 2):  # 글에 가려 줄의 왼쪽이 끊긴 곳
        image[120 + PITCH * n : 130 + PITCH * n, 720 : 800 + 20 * n] = 240
    assert order(boxes, image) == expected
    assert order(boxes) != expected  # 줄이 없으면 표와 가릴 수 없다
    # 첫 줄이 본문에서 떨어져 있어도 머리글로 떼지 않는다
    boxes, expected = shuffled(items(60)[:1] + items(60)[4:] + items(730)[:1] + items(730)[4:])
    assert order(boxes, image) == expected


def test_노트에_붙인_그림의_선이_단_사이를_넘어도_단마다_읽는다():
    boxes, expected = shuffled(items(60) + items(730))
    image = notebook(NOTE)
    cv2.line(image, (400, 740), (740, 740), 60, 2)
    assert order(boxes, image) == expected


@pytest.mark.parametrize(
    "image",
    [
        notebook([(50, 1350)]),  # 양옆이 트인 표
        np.minimum(  # 행의 선은 이어져 있고, 그 사이의 선만 가운데서 끝난다
            notebook([(50, 1350)]), notebook([(50, 680)], pitch=lambda n: PITCH * n + 25)
        ),
        notebook([(50, 450), (480, 880), (910, 1350)]),  # 열마다 끊어 그은 표
        notebook(NOTE, pitch=lambda n: PITCH * n + 12 * (n % 3)),  # 행의 높이가 저마다 다르다
        notebook(NOTE, count=9),
    ],
)
def test_표의_가로선은_노트의_줄로_보지_않는다(image):
    boxes = sorted(items(60) + items(730), key=lambda box: (box.y, box.x))
    assert ocr._ruled_gutter(ocr.find_grid(image)) is None
    assert order(boxes, image) == list(range(len(boxes)))


def test_단_사이에_걸친_짧은_선은_쪽을_나누지_않는다():
    boxes = [*prose(100, 100, 16), *prose(760, 107, 16, each=3)]
    image = paper(1500, 1200)
    cv2.line(image, (660, 520), (790, 520), 60, 2)
    mixed, expected = shuffled(boxes)
    assert order(mixed, image) == expected


def test_단_사이는_이어서_나란한_줄이_많은_곳이다():
    # 차례의 쪽 번호가 단 사이에서 조금 비낀 곳을 더 나란해 보이게 해도, 길게 이어진 두 단을 찾는다
    contents = []
    for n in range(5):
        y = 100 + n * 2 * PITCH
        contents += [Box(400, y, 600, 40), Box(1330, y, 60, 40), Box(730, y + PITCH, 1260, 40)]
    boxes = [*contents, *prose(100, 660, 16, width=500), *prose(800, 667, 16, width=560, each=3)]
    mixed, expected = shuffled(boxes)
    assert order(mixed) == expected


@pytest.mark.parametrize("closed", [False, True])
def test_양옆에_세로선이_없는_표도_행마다_읽는다(closed):
    ys = range(100, 701, 60)
    image = paper(1500, 1200)
    for y in ys:
        cv2.line(image, (100, y), (1400, y), 60, 2)
    for x in (500, 900):
        cv2.line(image, (x, 100), (x, 700), 60, 2)
    if closed:  # 제목 줄만 옆이 막혀 있다
        for x in (100, 1400):
            cv2.line(image, (x, 100), (x, 160), 60, 2)
    cells = [Box(x, y + 30, 340, 40) for y in ys[:-1] for x in (300, 700, 1150)]
    assert order(cells, image) == list(range(30))


def rows_of(cells):
    """표의 행마다 (왼쪽 줄들, 오른쪽 줄들)의 폭 → 자리들. 행마다 위를 맞춘다"""
    boxes, top = [], 150
    for left, right in cells:
        for x, widths in ((100, left), (760, right)):
            boxes += [Box(x + w / 2, top + n * PITCH, w, 40) for n, w in enumerate(widths)]
        top += max(len(left), len(right)) * PITCH + 20
    return boxes


@pytest.mark.parametrize(
    "cells",
    [
        # 항목마다 다른 곳에서 끝난다
        [([w], [v]) for w, v in zip(range(200, 600, 40), range(640, 240, -40), strict=True)],
        # 양쪽 칸이 모두 단처럼 꽉 찬 긴 글이지만 나란히 시작한다
        [([600, 600, 200], [600, 300]), ([600, 250], [600, 600, 600, 90])] * 3,
        # 좁은 열
        [([250, 250], [600, 300]), ([250], [600, 600, 600, 90])] * 4,
        [([250], [300])] * 12,
    ],
)
def test_선_없는_표는_단으로_나누지_않는다(cells):
    boxes = rows_of(cells)
    by_height = sorted(range(len(boxes)), key=lambda i: (boxes[i].y, boxes[i].x))
    assert order(boxes) == by_height


def test_흩어진_글이_아주_많은_쪽도_금방_끝난다():
    spots = np.random.default_rng(0).uniform((100, 100, 20), (1500, 2200, 40), (1500, 3))
    boxes = [Box(x, y, width, 20) for x, y, width in spots.tolist()]
    start = time.monotonic()
    assert sorted(order(boxes)) == list(range(1500))
    assert time.monotonic() - start < 5


def test_글자의_획은_표의_선이_아니다():
    image = paper()
    write(image, "가나다라")
    assert ocr.find_grid(image).row(100) == []


@pytest.mark.parametrize("angle", [-2.0, 1.5])
def test_긴_글줄이_기운_만큼_바로_세운다(angle):
    turn = cv2.getRotationMatrix2D((400, 200), -angle, 1.0)
    short = [Box(x, 200, 60, 40) for x in (120, 300, 480)]
    flat = [Box(400, 100, 600, 40), Box(400, 300, 600, 40), *short]
    tilted = [
        Box(*(turn @ (b.x, b.y, 1.0)), b.width, b.height, angle if b.width > 100 else 30.0)
        for b in flat
    ]
    image, boxes = ocr.straighten(paper(), tilted)
    assert image.shape == (400, 800)
    for box, expected in zip(boxes, flat, strict=True):
        assert (box.x, box.y) == pytest.approx((expected.x, expected.y), abs=0.5)


def dots(image, start, end, long=3, gap=4):
    """start에서 end까지 가로나 세로로 그은 점선"""
    (x0, y0), (x1, y1) = start, end
    for x in range(x0, x1 + 1, long + gap) if x1 > x0 else [x0]:
        for y in range(y0, y1 + 1, long + gap) if y1 > y0 else [y0]:
            image[y : y + (long if y1 > y0 else 3), x : x + (long if x1 > x0 else 3)] = 60


def table(rows, lines=(), size=(900, 500)):
    """바깥 틀과 lines(세로선의 자리)만 이어진 선이고, 행 사이(rows)는 비워 둔 표"""
    image = paper(*size)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    for x in lines:
        cv2.line(image, (x, 100), (x, 400), 60, 2)
    boxes = [Box(x, y, 100, 40) for x in (150, 450, 750) for y in rows]
    return image, boxes


@pytest.mark.parametrize(("long", "gap"), [(3, 4), (12, 8)])
def test_점선으로_나눈_행도_행마다_읽는다(long, gap):
    image, boxes = table((150, 250, 350), lines=(300, 600))
    assert order(boxes, image) == [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 선이 없으면 열이 한 칸이다
    for y in (200, 300):
        dots(image, (54, y), (846, y), long, gap)
    assert order(boxes, image) == [0, 3, 6, 1, 4, 7, 2, 5, 8]


def test_점선으로_나눈_열도_칸이다():
    image, _ = table(())
    dots(image, (450, 104), (450, 396))
    grid = ocr.find_grid(image)
    left, right = (grid.cell(grid.row(250), x, 250) for x in (200, 700))
    assert left and right and left != right


@pytest.mark.parametrize(
    "draw",
    [
        lambda image: dots(image, (320, 250), (580, 250)),  # 칸 안에 떠 있는 점선
        lambda image: dots(image, (306, 250), (440, 250)),  # 한쪽만 닿은 것
        lambda image: dots(image, (54, 250), (846, 250), long=3, gap=30),  # 드문드문한 점
        lambda image: dots(image, (54, 60), (846, 60)),  # 표 밖
        lambda image: [dots(image, (54, y), (846, y), 8) for y in range(240, 260)],  # 글자들
    ],
)
def test_칸을_가로지르지_않는_점선은_표의_선이_아니다(draw):
    image, _ = table((), lines=(300, 600))
    before = ocr.find_grid(image)
    draw(image)
    after = ocr.find_grid(image)
    assert after._across == before._across and after._down == before._down


def budget(*columns, split=None):
    """한 행을 세 칸으로 나눈 표. columns: 칸마다 (폭, 높이들, 금액인지).
    split: 첫 칸만 합친 두 행의 경계"""
    image = paper(900, 500)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    if split:
        cv2.line(image, (350, split), (850, split), 60, 2)
    for x in (350, 600):
        cv2.line(image, (x, 100), (x, 400), 60, 2)
    boxes, amounts = [], set()
    for x, (width, rows, amount) in zip((200, 475, 725), columns, strict=True):
        amounts |= set(range(len(boxes), len(boxes) + len(rows))) if amount else set()
        boxes += [Box(x, y, width, 40) for y in rows]
    return ocr.reading_order(boxes, ocr.find_grid(image), amounts)


ROWS = (150, 200, 250)


def test_나란한_금액은_칸마다_읽지_않고_줄마다_읽는다():
    amounts = (100, ROWS, True)
    assert budget((100, (150,), False), amounts, amounts) == [[0, 1, 4], [2, 5], [3, 6]]
    # 이름 칸의 줄이 금액의 줄 사이에 있어도 된다
    sparse = (100, (150, 250), True)
    assert budget((100, ROWS, False), sparse, sparse) == [[0, 3, 5], [1], [2, 4, 6]]
    # 좁은 칸을 가득 채운 금액, 사이에 있는 빈 칸
    assert budget((100, (150,), False), (240, ROWS, True), amounts) == [[0, 1, 4], [2, 5], [3, 6]]
    assert budget(amounts, (100, (), True), amounts) == [[0, 3], [1, 4], [2, 5]]


@pytest.mark.parametrize(
    ("name", "first"),
    [
        ((280, (150, 200), False), [[0], [1], [2, 5], [3, 6], [4, 7]]),  # 폭을 채워 넘어간 글
        ((40, (150, 200), False), [[0], [1], [2, 5], [3, 6], [4, 7]]),  # 세로로 쓴 "예산"
        ((40, (150,), False), [[0, 1, 4], [2, 5], [3, 6]]),  # 한 글자뿐인 이름
        ((100, (200,), False), [[0], [1, 4], [2, 5], [3, 6]]),  # 세로 가운데에 둔 이름
    ],
)
def test_이름은_금액의_줄과_짝일_때만_함께_읽는다(name, first):
    amounts = (100, ROWS, True)
    assert budget(name, amounts, amounts) == first


def test_금액이_아닌_칸은_칸마다_읽는다():
    words, amounts = (100, ROWS, False), (100, ROWS, True)
    apart = [[n] for n in range(9)]
    assert budget(words, words, words) == apart
    assert budget(words, words, amounts) == apart  # 견줄 금액이 없다
    assert budget((100, (150,), True), (100, (150,), True), words) == [[0], [1], [2], [3], [4]]


@pytest.mark.parametrize("widths", [(40, 100), (100, 280)])
def test_이름의_줄마다_폭이_달라도_금액과_함께_읽는다(widths):
    """한 글자뿐인 줄이 섞였거나 마지막 줄만 폭을 채운 이름"""
    image = paper(900, 500)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    for x in (350, 600):
        cv2.line(image, (x, 100), (x, 400), 60, 2)
    boxes = [Box(200, y, width, 40) for y, width in zip((150, 200), widths, strict=True)]
    boxes += [Box(x, y, 100, 40) for x in (475, 725) for y in (150, 200)]
    grid = ocr.find_grid(image)
    assert ocr.reading_order(boxes, grid, {2, 3, 4, 5}) == [[0, 2, 4], [1, 3, 5]]


def test_예산서의_재원별_금액을_옆_칸과_한_줄로_읽는다(monkeypatch):
    image = paper(900, 500)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    cv2.line(image, (450, 100), (450, 400), 60, 2)
    texts = {(250, 150): "5,187", (250, 200): "1,246", (650, 150): "385", (650, 200): "△400"}
    found = [
        (Box(x, y, 100, 40), [Char(c, x - 40 + 20 * n) for n, c in enumerate(text)])
        for (x, y), text in texts.items()
    ]
    lines = [line.replace(" ", "") for line in read_page(monkeypatch, image, found)]
    assert lines == ["5,187385", "1,246△400"]


def test_금액_옆에_세로로_쓴_이름은_한_낱말로_읽는다(monkeypatch):
    image, found = framed(100, text="예산", bottom=250)
    for x in (250, 400):
        cv2.rectangle(image, (x - 110, 30), (x + 40, 250), 60, 2)
        found += [
            (Box(x - 30, box.y, 80, 30), [Char(c, x - 60 + 25 * n) for n, c in enumerate(text)])
            for (box, _), text in zip(found[:2], ("1,0", "2,0"), strict=True)
        ]
    lines = [line.replace(" ", "") for line in read_page(monkeypatch, image, found)]
    assert lines == ["예산", "1,01,0", "2,02,0"]


def test_일부만_금액인_칸은_칸마다_읽는다():
    image = paper(900, 500)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    cv2.line(image, (450, 100), (450, 400), 60, 2)
    boxes = [Box(x, y, 100, 40) for x in (250, 650) for y in ROWS]
    grid = ocr.find_grid(image)
    apart = [[n] for n in range(6)]
    assert ocr.reading_order(boxes, grid, {0, 1, 3, 4, 5}) == apart  # 2번은 글이다
    assert ocr.reading_order(boxes, grid, set(range(6))) == [[0, 3], [1, 4], [2, 5]]


def test_높이가_다른_칸의_금액도_옆_칸과_줄을_맞춘다():
    """여러 행을 합친 칸이거나, 흑백으로 스캔해 행 사이의 선이 칸마다 다르게 사라졌다"""
    amounts = (100, (150, 200, 330), True)
    assert budget(amounts, amounts, amounts, split=260) == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]


def test_겹치는_높이의_줄만_견준다():
    upper = (100, (130, 180, 230), True)
    found = budget((100, (130, 330), True), upper, upper, split=280)
    assert found == [[0, 2, 5], [3, 6], [4, 7], [1]]
    # 겹치는 높이에 견줄 줄이 없다
    upper = (100, (150, 200), True)
    assert budget((100, (310, 360), True), upper, upper, split=260) == [[0], [1], [2, 4], [3, 5]]


def test_줄이_어긋난_금액은_묶지_않는다():
    amounts, sparse = (100, (150, 200, 330), True), (100, (150, 330), True)
    assert budget(amounts, sparse, sparse) == [[0, 3, 5], [1], [2, 4, 6]]  # 빈 줄은 괜찮다
    middle = (100, (175, 330), True)
    assert budget(amounts, middle, middle) == [[0], [1], [2], [3, 5], [4, 6]]


def test_첫_줄이_금액보다_낮은_이름도_두_줄이_나란하면_함께_읽는다():
    amounts = (100, ROWS, True)
    assert budget((100, (200, 250), False), amounts, amounts) == [[2, 5], [0, 3, 6], [1, 4, 7]]
    assert budget((100, (200,), False), amounts, amounts) == [[0], [1, 4], [2, 5], [3, 6]]


@pytest.mark.parametrize("end", [650, 850])
def test_아래_행의_이름은_그_행의_첫_금액과_견준다(end):
    """end가 650이면 마지막 금액 칸만 두 행을 합쳐, 위아래 행의 금액이 한 묶음이 된다"""
    image = paper(900, 500)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    for x in (250, 450, 650):
        cv2.line(image, (x, 100), (x, 400), 60, 2)
    cv2.line(image, (50, 260), (end, 260), 60, 2)
    rows = (150, 200, 310, 360)
    lines = [(150, (150, 310)), (350, rows), (550, rows), (750, rows)]
    boxes = [Box(x, y, 100, 40) for x, ys in lines for y in ys]
    found = ocr.reading_order(boxes, ocr.find_grid(image), set(range(2, 14)))
    # 한 줄 안은 나중에 왼쪽부터 놓는다
    assert [sorted(row) for row in found] == [[0, 2, 6, 10], [3, 7, 11], [1, 4, 8, 12], [5, 9, 13]]


@pytest.mark.parametrize("first", [None, (100, (150,))])  # 첫 이름은 금액과 나란하다
@pytest.mark.parametrize("name", [(190, (150, 200)), (100, (220,))])  # 줄바꿈, 가운데
def test_따로_읽을_이름_너머의_금액과는_묶지_않는다(name, first):
    """한 행에 `이름 | 금액 | 금액`이 두 번 나란하다"""
    image = paper(1500, 500)
    cv2.rectangle(image, (50, 100), (1250, 300), 60, 2)
    for x in range(250, 1250, 200):
        cv2.line(image, (x, 100), (x, 300), 60, 2)
    figure = (100, (150, 200))
    boxes, cells = [], []
    for x, (width, rows) in zip(
        range(150, 1250, 200), [first or name, figure, figure, name, figure, figure], strict=True
    ):
        cells.append(list(range(len(boxes), len(boxes) + len(rows))))
        boxes += [Box(x, y, width, 40) for y in rows]
    amounts = {i for n in (1, 2, 4, 5) for i in cells[n]}
    found = ocr.reading_order(boxes, ocr.find_grid(image), amounts)
    a, b, c, d, e, f = cells
    left, right = (
        [list(row) for row in zip(b, c, strict=True)],
        [list(row) for row in zip(e, f, strict=True)],
    )
    if first:
        left[0] = [*a, *left[0]]
    expected = [*([[i] for i in a] if not first else []), *left, *([i] for i in d), *right]
    assert found == expected


def test_사이에_있는_칸이_같은_높이의_따로_읽을_이름일_때만_떼어_읽는다():
    amounts = (100, ROWS, True)
    assert budget(amounts, (100, (150,), False), amounts) == [[0, 3, 4], [1, 5], [2, 6]]
    assert budget(amounts, (100, (175,), True), amounts) == [[0, 4], [1, 5], [2, 6], [3]]


def lattice(*columns):
    """행의 높이가 160인 표. columns: 칸들의 줄 높이(위부터), 폭, 금액인지"""
    right = 50 + 200 * len(columns)
    bottom = max(260 + (y - 100) // 160 * 160 for cells, *_ in columns for y in cells[-1])
    image = paper(right + 50, bottom + 50)
    cv2.rectangle(image, (50, 100), (right, bottom), 60, 2)
    boxes, amounts = [], set()
    for x, (cells, width, amount) in zip(range(50, right, 200), columns, strict=True):
        cv2.line(image, (x, 100), (x, bottom), 60, 2)
        for cell in cells[:-1]:
            end = 260 + (cell[-1] - 100) // 160 * 160
            cv2.line(image, (x, end), (x + 200, end), 60, 2)
        rows = [y for cell in cells for y in cell]
        amounts |= set(range(len(boxes), len(boxes) + len(rows))) if amount else set()
        boxes += [Box(x + 100, y, width, 40) for y in rows]
    found = ocr.reading_order(boxes, ocr.find_grid(image), amounts)
    return [sorted(row) for row in found]


SPLIT = ([(150, 200), (310, 360)], 100, True)
MERGED = ([(150, 200, 310, 360)], 100, True)


def test_따로_읽을_이름이_있는_행의_경계를_넘어_묶지_않는다():
    """마지막 금액 칸만 두 행을 합쳤다. 이으면 아래 금액이 제 이름보다 먼저 나온다"""
    names = ([(150,), (310, 360)], 190, False)  # 아래 이름은 줄바꿈됐다
    found = lattice(names, SPLIT, SPLIT, MERGED)
    assert found.index([1]) < found.index([5, 9])
    # 따로 읽을 이름이 두 행에 걸쳐 있으면 행의 경계가 아니다
    found = lattice(([(150, 200)], 190, False), SPLIT, MERGED)
    assert found == [[0], [1], [2, 6], [3, 7], [4, 8], [5, 9]]


def test_이름을_사이에_둔_같은_높이의_칸도_행의_경계를_넘어_묶지_않는다():
    middle = ([(175,), (310,)], 100, False)  # 위 이름은 세로 가운데에 있다
    level = ([(150,), (310,)], 100, False)
    found = lattice(middle, SPLIT, MERGED, level, MERGED, MERGED)
    assert all([i] in found for i in range(6, 10))  # 왼쪽의 합친 칸
    assert [[12, 16], [13, 17], [14, 18], [15, 19]] == [row for row in found if len(row) > 1]


def test_다른_행에_있는_따로_읽을_이름은_막지_않는다():
    names = ([(150, 200), (310, 360), (500,)], 100, False)  # 마지막 이름만 가운데에 있다
    split = ([(150, 200), (310, 360), (470, 520)], 100, True)
    merged = ([(150, 200, 310, 360), (470, 520)], 100, True)
    found = lattice(names, split, merged)
    assert found[:4] == [[0, 5, 11], [1, 6, 12], [2, 7, 13], [3, 8, 14]]


def test_같은_높이의_옆_칸은_행의_경계가_있어도_줄마다_읽는다():
    names = ([(150,), (310, 360)], 190, False)
    assert lattice(names, MERGED, MERGED) == [[0], [3, 7], [4, 8], [5, 9], [6, 10], [1], [2]]


def test_여러_행에_걸친_분류도_첫_행의_줄과_함께_읽는다():
    names = ([(150, 200), (310,)], 100, False)
    found = lattice(([(150, 200)], 100, False), names, SPLIT, SPLIT)
    assert found == [[0, 2, 5, 9], [1, 3, 6, 10], [4, 7, 11], [8, 12]]


def test_무작위_표에서_금액이_같은_행의_제_이름보다_먼저_나오지_않는다():
    """이름은 한 줄, 줄바꿈, 가운데, 금액마다 가운데 하나다. 금액 칸은 두 행을 합치기도 한다"""
    for seed in range(400):
        rng = random.Random(seed)
        kinds, count = (
            rng.choice(["NFF", "NFFF", "NFFNFF", "CNFF", "NNFF", "NFFN"]),
            rng.choice([2, 3]),
        )
        amounts = [rng.choice([1, 2, 3]) for _ in range(count)]
        image = paper(200 * len(kinds) + 100, 160 * count + 100)
        right = 50 + 200 * len(kinds)
        cv2.rectangle(image, (50, 50), (right, 50 + 160 * count), 60, 2)
        boxes, cells = [], []
        for x, kind in enumerate(kinds):
            left, spans = 50 + 200 * x, [(row, row + 1) for row in range(count)]
            cv2.line(image, (left, 50), (left, 50 + 160 * count), 60, 2)
            if kind == "C":
                spans = [(0, count)]
            elif kind == "F" and rng.random() < 0.35:
                at = rng.randrange(count - 1)
                spans[at : at + 2] = [(at, at + 2)]
            for start, end in spans:
                top = 50 + 160 * start
                cv2.line(image, (left, top), (left + 200, top), 60, 2)
                level = [
                    80 + 160 * r + 45 * n for r in range(start, end) for n in range(amounts[r])
                ]
                form = (
                    "금액" if kind == "F" else rng.choice(["한 줄", "줄바꿈", "가운데", "금액마다"])
                )
                lines = {
                    "금액": level,
                    "한 줄": [top + 30],
                    "줄바꿈": [top + 30, top + 75],
                    "가운데": [top + 80 * (end - start)],
                    "금액마다": level[: amounts[start]],
                }[form]
                first = len(boxes)
                boxes += [Box(left + 100, y, 190 if form == "줄바꿈" else 100, 30) for y in lines]
                cells.append((kind, x, (start, end), range(first, len(boxes))))
        figures = {i for kind, *_, own in cells if kind == "F" for i in own}
        found = ocr.reading_order(boxes, ocr.find_grid(image), figures)
        place = {i: n for n, row in enumerate(found) for i in row}
        assert len(place) == len(boxes)
        for kind, x, span, own in cells:
            following = kinds[x + 1 :].split("N")[0].count("F") if kind == "N" else 0
            for other, at, row, values in cells:
                if other == "F" and x < at <= x + following and row == span:
                    assert place[own[0]] <= min(place[i] for i in values), f"seed {seed}"


def test_이름은_다른_이름이_아니라_금액과_견준다():
    image = paper(900, 500)
    cv2.rectangle(image, (50, 100), (850, 400), 60, 2)
    for x in (250, 450, 650):
        cv2.line(image, (x, 100), (x, 400), 60, 2)
    lines = [(150, (150, 200, 300, 360)), (350, (150, 200)), (550, (150, 200)), (750, (300, 360))]
    boxes = [Box(x, y, 100, 40) for x, rows in lines for y in rows]
    found = ocr.reading_order(boxes, ocr.find_grid(image), {4, 5, 6, 7})
    assert found == [[0, 4, 6], [1, 5, 7], [2], [3], [8], [9]]


def test_이름이_여러_행에_걸치면_행들을_함께_읽는다():
    rows = (150, 200, 310, 360)
    found = budget((100, rows, False), (100, rows, True), (100, rows, True), split=260)
    assert found == [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]]


@pytest.mark.parametrize(
    ("text", "amount"),
    [("5,187,590", True), ("△400,352", True), ("국5,187,590", True), ("0", True)]
    + [("국", False), ("2021년도 추경", False), ("제3조", False), ("...", False)],
)
def test_금액은_거의_숫자다(text, amount):
    assert ocr._is_amount([Char(c, 0, 1.0) for c in text]) == amount


def triangle(image, x, y, size=20, solid=False):
    """밑변의 가운데가 (x, y)인 △나 ▲"""
    points = np.array([[x - size // 2, y], [x + size // 2, y], [x, y - size * 5 // 6]])
    if solid:
        cv2.fillPoly(image, [points], 20)
    else:
        cv2.polylines(image, [points], True, 20, 2)


def marked(image, *chars):
    """가운데가 (100, 100)인 자리에서 (글자, 가로 자리)들로 읽은 줄에 삼각형을 넣은 글"""
    line = (Box(100, 100, 160, 40), [Char(text, x) for text, x in chars])
    [(_, found)] = ocr.mark_symbols(image, [line])
    return "".join(char.text for char in found)


FOUR = (("4", 70), ("0", 90), ("0", 110))


@pytest.mark.parametrize("solid", [False, True])
def test_모델이_빠뜨린_삼각형을_그림에서_찾아_넣는다(solid):
    image = paper(200, 200)
    triangle(image, 45, 110, solid=solid)
    mark = "▲" if solid else "△"
    assert marked(image, *FOUR) == f"{mark}400"
    for wrong in "∆ΔA":  # 비슷한 글자로 읽은 것은 바꾼다
        assert marked(image, (wrong, 46), *FOUR) == f"{mark}400"
    assert marked(image, ("산", 46), *FOUR) == "산400"  # 다른 글자로 읽었으면 그대로
    assert marked(image, ("∆", 46), ("n", 70)) == "∆n"  # 그리스 문자
    assert marked(image, ("마", 70), ("을", 90)) == f"{mark}마을"
    assert marked(image, ("N", 25), ("A", 46)) == "NA"
    assert marked(image) == ""  # 글이 아닌 자리


def test_줄_가운데의_삼각형도_제자리에_넣는다():
    image = paper(200, 200)
    triangle(image, 100, 110)
    assert marked(image, ("증", 50), ("(", 80), (")", 120), ("감", 145)) == "증(△)감"


def test_테두리가_끊긴_삼각형도_찾는다():
    image = paper(200, 200)
    triangle(image, 45, 110)
    image[98:103, 47:60] = 240  # 오른쪽 변이 끊겼다
    assert marked(image, *FOUR) == "△400"


def test_밑변이_점점이_끊긴_삼각형도_찾는다():
    image = paper(200, 200)
    triangle(image, 45, 110)
    image[108:112, 38:54:4] = image[108:112, 39:54:4] = 240  # 흑백 두 색으로 스캔했다
    assert marked(image, *FOUR) == "△400"


def test_이으면_옆_글자와_붙는_삼각형도_찾는다():
    image = paper(200, 200)
    triangle(image, 45, 110)
    image[80:112, 58:62] = 20  # 3픽셀 떨어진 획
    assert marked(image, *FOUR) == "△400"


def ring(image, x, y=100, size=24, squeeze=1.0, thick=2):
    cv2.ellipse(image, (x, y), (round(size * squeeze / 2), size // 2), 0, 0, 360, 20, thick)


def corner(image, x, y=100, width=10, height=18, close=False, thick=2):
    """「. close면 ">"처럼 반 바퀴 돌린 」"""
    left, right, top, bottom = x - width // 2, x + width // 2, y - height // 2, y + height // 2
    points = [(right, top), (left, top), (left, bottom)]
    if close:
        points = [(left, bottom), (right, bottom), (right, top)]
    cv2.polylines(image, [np.array(points)], False, 20, thick)


KOREAN = (("가", 75), ("나", 100), ("다", 125))


@pytest.mark.parametrize("wrong", ["", "0", "O", "ㅇ", "©"])
def test_동그라미를_그림에서_찾아_넣는다(wrong):
    image = paper(200, 200)
    ring(image, 45)
    assert marked(image, *([(wrong, 46)] if wrong else []), *KOREAN) == "○가나다"


def test_글자인_동그라미는_그대로_둔다():
    def left(*chars, **drawn):
        image = paper(200, 200)
        ring(image, 45, **drawn)
        return marked(image, *chars)

    assert left(("0", 46), ("0", 70)) == "00"  # 금액
    assert left(("O", 46), ("-", 65), ("H", 80)) == "O-H"
    assert left(("0", 46), *KOREAN, squeeze=0.7) == "0가나다"  # 숫자 0은 홀쭉하다
    assert left(("이", 52), *KOREAN) == "이가나다"  # 옆 글자의 획
    assert left(*KOREAN, size=14) == "가나다"  # 받침 없는 글자의 ㅇ만큼 작다
    assert left(*KOREAN, size=60) == "가나다"  # 줄보다 큰 그림
    assert left(*KOREAN, y=150) == "가나다"  # 다른 줄


def test_겹동그라미는_안쪽_고리가_있다():
    image = paper(200, 200)
    ring(image, 45, size=30)
    ring(image, 45, size=20)
    assert marked(image, ("©", 46), *KOREAN) == "◎가나다"


def test_모델이_아무것도_못_읽은_자리에는_동그라미만_넣는다():
    image = paper(200, 200)
    ring(image, 100)
    assert marked(image) == "○"
    image = paper(200, 200)
    triangle(image, 100, 110)
    assert marked(image) == ""  # 그림의 화살표


def test_흐려서_붙은_두_글자는_한_기호로_바꾸지_않는다():
    image = paper(200, 200)
    corner(image, 52)
    assert marked(image, ("(", 50), ("'", 54), *KOREAN) == "('가나다"


def test_끊긴_획도_이어서_본다():
    image = paper(200, 200)
    corner(image, 52, height=24)
    image[99:101, 40:60] = 240  # 두 조각이 되어 앞 조각만으로는 낫표가 아니다
    image[90:92, 40:60] = 240
    assert marked(image, ("[", 53), *KOREAN) == "「가나다"


def test_속이_비지_않은_동그라미는_넣지_않는다():
    image = paper(200, 200)
    ring(image, 45)
    cv2.line(image, (42, 97), (48, 97), 20, 2)  # ㉠
    assert marked(image, *KOREAN) == "가나다"
    image = paper(200, 200)
    ring(image, 45, thick=-1)
    assert marked(image, *KOREAN) == "가나다"
    image = paper(200, 200)
    cv2.ellipse(image, (45, 100), (12, 12), 0, 30, 330, 20, 2)  # C
    assert marked(image, *KOREAN) == "가나다"


@pytest.mark.parametrize(("start", "end"), [("[", "|"), ("‘", ","), ("(", "ㅣ"), ("", "")])
def test_낫표를_그림에서_찾아_넣는다(start, end):
    image = paper(200, 200)
    corner(image, 52, y=94)
    corner(image, 148, y=106, close=True)
    chars = [(start, 53), *KOREAN, (end, 147)]
    assert marked(image, *[(text, x) for text, x in chars if text]) == "「가나다」"
    # 바로 뒤에 숫자나 로마자가 와도 된다
    assert marked(image, (start or "[", 53), ("2", 70), ("A", 90), (end or "]", 147)) == "「2A」"


def square(image, x, y=100, size=24, thick=2):
    half = size // 2
    cv2.rectangle(image, (x - half, y - half), (x + half, y + half), 20, thick)


def lens(image, x, y=100, width=16, height=36, close=False, waist=0.5):
    """【. 안쪽이 둥글게 파였다"""
    side = -1 if close else 1
    outer, points = x - side * width // 2, []
    for step in range(height + 1):
        deep = 1 - (1 - waist) * (1 - (2 * step / height - 1) ** 2)
        points.append((outer + side * round(width * deep), y - height // 2 + step))
    shape = [(outer, y - height // 2), *points, (outer, y + height // 2)]
    cv2.fillPoly(image, [np.array(shape)], 20)


@pytest.mark.parametrize("wrong", ["", "ㅁ", "口", "0"])
def test_네모를_그림에서_찾아_넣는다(wrong):
    image = paper(200, 200)
    square(image, 45)
    assert marked(image, *([(wrong, 46)] if wrong else []), *KOREAN) == "□가나다"
    assert marked(image) == "□"  # 표의 체크 칸
    image = paper(200, 200)
    square(image, 45, size=12, thick=-1)
    assert marked(image, ("·", 46), *KOREAN) == "■가나다"


def test_네모가_아니거나_글자의_획인_네모():
    def left(*chars, **drawn):
        image = paper(200, 200)
        square(image, 45, **drawn)
        return marked(image, *chars)

    assert left(*KOREAN, size=16) == "가나다"  # ㅁ만큼 작다
    assert left(("마", 52), *KOREAN) == "마가나다"
    image = paper(200, 200)
    cv2.rectangle(image, (34, 88), (65, 112), 20, 2)  # 넓적한 단추
    assert marked(image, ("가", 95), ("나", 120)) == "가나"
    image = paper(200, 200)
    cv2.polylines(image, [np.array([(56, 88), (34, 88), (34, 112), (56, 112)])], False, 20, 2)  # ㄷ
    assert marked(image, *KOREAN) == "가나다"


def box(*strokes, thick=2, size=24):
    """(45, 100)에 둔 칸에 획을 그은 그림"""
    image = paper(200, 200)
    square(image, 45, size=size)
    for stroke in strokes:
        cv2.polylines(image, [np.array([(45 + x, 100 + y) for x, y in stroke])], False, 20, thick)
    return image


TICK = [(-6, 0), (-1, 6), (6, -6)]
CROSS = [(-6, -6), (6, 6)], [(6, -6), (-6, 6)]


@pytest.mark.parametrize(
    "tick",
    [
        TICK,
        [(-6, -6), (0, 6), (6, -6)],  # V
        [(-6, -6), (0, 0), (0, 7), (0, 0), (6, -6)],  # Y
        [(-6, -7), (0, 7), (5, -4)],  # 오른쪽 팔이 짧은 V
        [(-8, 0), (-1, 6), (18, -18)],  # 오른쪽 위로 삐져나왔다
        [(-14, 1), (-6, -1), (-1, 7), (10, -15), (20, -15)],  # √
    ],
)
@pytest.mark.parametrize("wrong", ["", "√", "V"])
def test_고른_칸을_그림에서_찾아_넣는다(tick, wrong):
    chars = [("가", 80), ("나", 105), ("다", 130)]
    read = [(wrong, 45)] if wrong else []
    assert marked(box(tick), *read, *chars) == "☑가나다"


def test_X표는_아니라는_뜻일_수_있으므로_고른_칸과_가른다():
    assert marked(box(*CROSS), *KOREAN) == "☒가나다"
    assert marked(box(*CROSS), ("X", 45), *KOREAN) == "☒가나다"


def test_글자보다_작은_네모_속의_표시는_그림이다():
    small = [(x * 0.6, y * 0.6) for x, y in TICK]
    image = paper(200, 200)
    square(image, 45, size=16)
    cv2.polylines(image, [np.round([(45 + x, 100 + y) for x, y in small]).astype(int)], False, 20)
    assert marked(image, *KOREAN) == "가나다"


def test_줄보다_큰_네모_속의_표시는_그림이다():
    big = [(x * 2, y * 2) for x, y in TICK]
    assert marked(box(big, size=52), ("가", 100), ("나", 125)) == "가나"


def test_표시가_옆_칸까지_이어져도_고른_칸을_찾는다():
    image = box([(-8, 0), (-1, 6), (18, -18)])
    square(image, 73)
    assert marked(image, ("가", 100), ("나", 125)) == "☑가나"


def test_오른쪽_변이_조금_팬_네모는_괄호가_아니다():
    image = paper(200, 200)
    square(image, 45, size=26, thick=-1)
    inked = (image < 128).any(0).nonzero()[0]
    top, *_, bottom = (image < 128).any(1).nonzero()[0]
    image[top + 5 : bottom - 4, inked[-2:]] = 250
    assert marked(image, *KOREAN) == "■가나다"


def test_속이_찬_네모를_품은_네모():
    image = box()
    square(image, 45, size=10, thick=-1)
    assert marked(image, *KOREAN) == "▣가나다"


@pytest.mark.parametrize(
    "strokes",
    [
        [[(-10, 0), (10, 0)]],  # 日
        [[(0, -10), (0, 10)]],  # 중
        [[(-4, -10), (-4, 10)], [(4, -10), (4, 10)], [(-10, 0), (10, 0)]],  # 曲
        [[(-7, -7), (7, -7)], [(-4, -7), (-4, 7)], [(4, -7), (4, 7)], [(-7, 7), (7, 7)]],  # Ⅱ
        [[(-6, 6), (0, -6), (6, 6)]],  # ㅅ
        [[(4, -7), (4, 7)], [(-6, -3), (-5, -3)]],  # 획 옆의 점은 V의 팔이 아니다
        [[(0, -7), (0, 1), (-7, 7)], [(0, 1), (7, 7)]],  # 人
        [[(-6, -6), (-1, 0), (6, 6)]],  # 왼쪽 위로 뻗었다
    ],
)
def test_네모_안의_글자는_표시가_아니다(strokes):
    assert marked(box(*strokes), *KOREAN) == "가나다"


def test_자리_밖에_떨어진_글머리_기호를_줄_앞에_붙인다():
    def lines(*boxes, x=30):
        image = paper(300, 200)
        square(image, x)
        found = [(box, [Char(t, box.x + d) for t, d in (("가", -20), ("나", 20))]) for box in boxes]
        return [(box, "".join(c.text for c in cs)) for box, cs in ocr.mark_symbols(image, found)]

    [(box, text)] = lines(Box(100, 100, 100, 40))
    assert (text, box.x - box.width / 2, box.x + box.width / 2) == ("□가나", 17, 150)
    assert [text for _, text in lines(Box(130, 100, 100, 40), x=30)] == ["가나"]  # 멀다
    assert [text for _, text in lines(Box(100, 100, 100, 40), x=170)] == ["가나"]  # 줄 뒤
    image = paper(300, 200)
    triangle(image, 30, 110)  # 그림의 화살표
    [(_, chars)] = ocr.mark_symbols(image, [(Box(100, 100, 100, 40), [Char("가", 80)])])
    assert [char.text for char in chars] == ["가"]
    # 한 줄이 짧은 자리들로 나뉘어도 가장 가까운 자리에만 붙인다. 자리의 차례와 상관없다
    near, far = Box(80, 100, 60, 40), Box(90, 100, 60, 40)
    assert sorted(text for _, text in lines(near, far)) == ["□가나", "가나"]
    assert [text for _, text in lines(far, near)] == ["가나", "□가나"]
    small = Box(78, 100, 60, 19)  # 기호가 들어갈 크기가 아니면 그다음 자리
    assert [text for _, text in lines(small, far)] == ["가나", "□가나"]
    # 다른 자리에 든 기호는 그 자리의 것이다
    own = Box(30, 100, 60, 40)
    assert [text for _, text in lines(own, Box(112, 100, 100, 40))][1] == "가나"


@pytest.mark.parametrize(("start", "end"), [("[", "]"), ("(", ")"), ("", "")])
def test_굵은_꺾쇠를_그림에서_찾아_넣는다(start, end):
    image = paper(200, 200)
    lens(image, 48)
    lens(image, 152, close=True)
    chars = [(start, 48), *KOREAN, (end, 152)]
    assert marked(image, *[(text, x) for text, x in chars if text]) == "【가나다】"


def test_꺾쇠로_읽은_기호는_글자가_바짝_붙어_있어도_넣는다():
    image = paper(200, 200)
    lens(image, 48)
    assert marked(image, ("[", 48), ("2", 60), ("7", 75)) == "【27"
    assert marked(image, ("(", 48), ("2", 60), ("7", 75)) == "(27"
    assert marked(image, ("2", 60), ("7", 75)) == "27"


def test_가늘거나_바깥쪽이_번진_굵은_꺾쇠():
    image = paper(200, 200)
    lens(image, 48, width=11)
    assert marked(image, ("[", 48), *KOREAN) == "【가나다"
    image = paper(200, 200)
    lens(image, 48)
    image[90:100, 40] = 235
    assert marked(image, ("[", 48), *KOREAN) == "【가나다"


def test_굵은_꺾쇠가_아닌_것():
    image = paper(200, 200)
    points = [(40, 82), (56, 82), (56, 86), (49, 87), (47, 100), (49, 113), (56, 114), (56, 118)]
    cv2.fillPoly(image, [np.array([*points, (40, 118)])], 20)  # 모서리가 번진 굵은 "["
    assert marked(image, ("[", 48), *KOREAN) == "[가나다"
    image = paper(200, 200)
    points = [(40, 82), (56, 82), (56, 87), (48, 87), (48, 113), (56, 113), (56, 118), (40, 118)]
    cv2.fillPoly(image, [np.array(points)], 20)  # 굵은 "["
    assert marked(image, ("[", 48), *KOREAN) == "[가나다"
    image = paper(200, 200)
    lens(image, 48, waist=0.2)  # 휘어진 "("
    assert marked(image, ("(", 48), *KOREAN) == "(가나다"
    image = paper(200, 200)
    lens(image, 48)
    cv2.line(image, (44, 85), (44, 115), 235, 3)  # 속이 빈 〔
    assert marked(image, ("[", 48), *KOREAN) == "[가나다"
    image = paper(200, 200)
    cv2.rectangle(image, (42, 82), (54, 118), 20, -1)  # 막대
    assert marked(image, ("[", 48), *KOREAN) == "[가나다"


def test_기호와_글자_사이의_거리():
    image = paper(200, 200)
    corner(image, 52)
    assert marked(image, ("[", 60), *KOREAN) == "「가나다"  # 모델이 준 자리는 조금 어긋난다
    assert marked(image, ("·", 40), *KOREAN) == "·「가나다"  # 부호는 붙어 있어도 된다
    image = paper(200, 200)
    ring(image, 45, size=44)
    assert marked(image, ("O", 46), ("A", 100), ("안", 125)) == "○A안"  # 띄어 쓴 로마자


@pytest.mark.parametrize(
    "strokes",
    [
        [((47, 90), (47, 110)), ((47, 90), (57, 90)), ((47, 109), (51, 109))],  # 발이 짧은 "["
        [((47, 90), (47, 110)), ((47, 94), (58, 94))],  # "ト"
        [((47, 90), (60, 90)), ((51, 90), (51, 110))],  # 세로획이 안쪽인 "ㅜ"
    ],
)
def test_두_획의_자리가_다르면_낫표가_아니다(strokes):
    image = paper(200, 200)
    for start, end in strokes:
        cv2.line(image, start, end, 20, 2)
    assert marked(image, ("[", 53), *KOREAN) == "[가나다"


def test_획이_조금_기울거나_이지러진_낫표():
    image = paper(200, 200)
    cv2.line(image, (47, 90), (47, 112), 20, 2)
    cv2.line(image, (47, 90), (58, 93), 20, 2)
    assert marked(image, ("[", 53), *KOREAN) == "「가나다"


def test_낫표를_닮은_획은_그대로_둔다():
    image = paper(200, 200)
    corner(image, 52)
    cv2.line(image, (47, 109), (57, 109), 20, 2)  # 진짜 "["
    assert marked(image, ("[", 53), *KOREAN) == "[가나다"
    image = paper(200, 200)
    corner(image, 52)
    cv2.line(image, (47, 100), (57, 100), 20, 2)  # "F"
    assert marked(image, ("(", 53), *KOREAN) == "(가나다"
    image = paper(200, 200)
    corner(image, 52, width=5, height=18)  # 세로획의 삐침
    assert marked(image, ("|", 53), *KOREAN) == "|가나다"
    image = paper(200, 200)
    corner(image, 52)
    assert marked(image, ("r", 53), *KOREAN) == "r가나다"  # 후보가 아닌 글자로 읽었다
    image = paper(200, 200)
    corner(image, 90, close=True)  # 받침이 있는 글꼴의 "1"
    assert marked(image, ("2", 50), ("0", 70), ("1", 91), ("9", 110)) == "2019"


@pytest.mark.parametrize(
    "points",
    [
        [(35, 92), (55, 92), (45, 108)],  # 아래를 보는 것
        [(35, 108), (55, 108), (36, 92)],  # 직각
        [(35, 108), (55, 108), (55, 92), (35, 92)],  # 네모
        [(41, 104), (49, 104), (45, 97)],  # 얼룩만 한 것
        [(35, 148), (55, 148), (45, 132)],  # 줄 밖
        [(170, 108), (190, 108), (180, 92)],
        [(27, 108), (63, 108), (45, 93)],  # 납작한 것
        [(39, 114), (51, 114), (45, 88)],  # 뾰족한 것
        [(20, 118), (62, 118), (41, 73)],  # 줄보다 큰 것
    ],
)
def test_삼각형_표시가_아닌_것은_넣지_않는다(points):
    image = paper(200, 200)
    cv2.polylines(image, [np.array(points)], True, 20, 1)
    assert marked(image, *FOUR) == "400"


def test_획으로만_된_글자는_삼각형이_아니다():
    image = paper(200, 200)
    cv2.line(image, (35, 108), (55, 108), 20, 2)
    cv2.line(image, (45, 108), (45, 92), 20, 2)
    assert marked(image, *FOUR) == "400"  # "ㅗ"
    cv2.line(image, (35, 92), (55, 92), 20, 2)
    assert marked(image, *FOUR) == "400"  # "工"
    cv2.line(image, (35, 100), (55, 100), 20, 2)
    assert marked(image, *FOUR) == "400"  # "王"
    image[94:107, 36:54] = 240
    image[92:109, 35:37] = image[92:109, 54:56] = 20
    assert marked(image, *FOUR) == "400"  # "口"


def test_두_발로_선_A는_삼각형이_아니다():
    image = paper(200, 200)
    for foot in (35, 55):
        cv2.line(image, (foot, 110), (45, 92), 20, 2)
    cv2.line(image, (40, 104), (50, 104), 20, 2)
    assert marked(image, ("A", 45), ("4", 70)) == "A4"
    image = paper(200, 200)
    cv2.putText(image, "A", (32, 112), cv2.FONT_HERSHEY_TRIPLEX, 1, 20, 2)  # 발에 삐침이 있는 글꼴
    assert marked(image, ("A", 44), ("4", 70)) == "A4"


def test_감소한_금액의_부호를_지킨다(monkeypatch):
    image = paper(200, 200)
    triangle(image, 45, 110)
    line = (Box(100, 100, 160, 40), [Char(text, x) for text, x in FOUR])
    [text] = read_page(monkeypatch, image, [line])
    assert text.replace(" ", "") == "△400"


def test_끊겨서_조금_어긋난_선은_한_선이다():
    image = paper(900, 300)
    cv2.line(image, (50, 100), (400, 100), 60, 2)
    cv2.line(image, (420, 103), (850, 103), 60, 2)
    cv2.line(image, (50, 200), (850, 200), 60, 2)
    for x in (50, 850):
        cv2.line(image, (x, 100), (x, 200), 60, 2)
    grid = ocr.find_grid(image)
    left, right = (grid.cell(grid.row(150), x, 150) for x in (200, 700))
    assert left is not None and left == right


@pytest.mark.parametrize("angle", [-3.0, 0.0, 3.0])
def test_찾은_글줄을_위에서_아래로_읽어_PDF의_높이로_둔다(monkeypatch, angle):
    image = paper(800, 600)
    cv2.rectangle(image, (100, 90), (700, 110), 20, -1)  # 긴 글줄
    cv2.rectangle(image, (100, 290), (400, 310), 20, -1)  # 짧은 글줄
    turn = cv2.getRotationMatrix2D((400, 300), angle, 1.0)
    image = cv2.warpAffine(image, turn, (800, 600), borderValue=240)

    def detect(x):
        return (x[:, :1] < 0).astype(np.float32) * 0.9

    def recognize(x):
        steps = np.zeros((1, 11, 3), np.float32)
        steps[0, :, 0] = 1
        steps[0, 5] = (0, 1, 0) if x.shape[3] > 15 * ocr.REC_HEIGHT else (0, 0, 1)
        return steps

    monkeypatch.setattr(ocr, "load", lambda: ocr.Models(detect, recognize, ["", "긴", "짧"]))
    assert all(box.width > box.height and abs(box.angle) < 5 for box in ocr.find_boxes(image))
    lines = ocr.read(image, scale=2.0)
    assert [line.text for line in lines] == ["긴", "짧"]
    assert [line.height for line in lines] == pytest.approx([250, 150], abs=3)  # 아래에서 잰 포인트


def scan(source: Path, path: Path, angle: float = 0.0) -> Path:
    """글자 층이 있는 PDF를 그림만 있는 PDF로 (200dpi, 기울기, 잡음, JPEG)"""
    noise = np.random.default_rng(0)
    out = pdfium.PdfDocument.new()
    with pdfium.PdfDocument(source) as document:
        for number in range(len(document)):
            image, scale = ocr.render(source, number)
            height, width = image.shape
            turn = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
            image = cv2.warpAffine(image, turn, (width, height), borderValue=255)
            image = image * 0.88 + 20 + noise.normal(0, 8, image.shape)
            jpeg = path.with_suffix(f".{number}.jpg")
            cv2.imwrite(str(jpeg), image.clip(0, 255), [cv2.IMWRITE_JPEG_QUALITY, 60])
            picture = pdfium.PdfImage.new(out)
            picture.load_jpeg(jpeg, inline=True)
            size = width / scale, height / scale
            picture.set_matrix(pdfium.PdfMatrix().scale(*size))
            page = out.new_page(*size)
            page.insert_obj(picture)
            page.gen_content()
    out.save(path)
    return path


def fake_pages(monkeypatch, *texts):
    """OCR이 쪽마다 texts를 읽은 것처럼. 부른 쪽 번호들을 돌려준다"""
    asked = []

    def pages(path, numbers):
        asked.extend(numbers)
        for number in numbers:
            yield [Line(texts[number], 10.0, 700.0)] if texts[number] else []

    monkeypatch.setattr(ocr, "pages", pages)
    return asked


def test_글자가_없는_쪽만_OCR로_읽고_꺼져_있으면_읽지_않는다(tmp_path, monkeypatch):
    mixed = tmp_path / "섞임.pdf"
    out = pdfium.PdfDocument.new()
    out.import_pages(pdfium.PdfDocument(HANDBOOK))
    out.new_page(595, 842)
    out.save(mixed)
    last = len(out) - 1
    asked = fake_pages(monkeypatch, *[""] * last, "스캔한 쪽의 글")
    before = readers.read(mixed)
    assert asked == []
    steps = []
    monkeypatch.setattr(readers, "progress", lambda: steps.append(1))
    after = readers.read(mixed, ON)
    assert asked == [last]
    assert after == [*before, readers.Page("스캔한 쪽의 글", last + 1)]
    assert len(steps) == 2  # OCR 앞에서, 그리고 쪽마다 알린다


def test_스캔에_찍힌_짧은_글자는_OCR이_훨씬_많이_읽었을_때만_바꾼다(monkeypatch):
    stamp = [Line("대외비 - 3 -", 10.0, 20.0)]
    read = {"대외비 - 3 - 스캔한 본문이 길게 이어진다": {0}, "대외비 -3-": set()}
    for text, replaced in read.items():
        fake_pages(monkeypatch, text)
        drawn = [stamp]
        assert readers._read_scans(Path("a.pdf"), drawn, ON) == replaced
        assert (drawn[0] is stamp) == (not replaced)


def test_OCR할_쪽이_많으면_글자가_있는_쪽만_읽고_모두_스캔이면_건너뛴다(monkeypatch):
    asked = fake_pages(monkeypatch, *["글"] * 4)
    text = [Line("글자가 있는 쪽은 OCR을 켜기 전처럼 그대로 읽는다", 10.0, 700.0)]
    few = Limits(max_ocr_pages=2)
    assert readers._read_scans(Path("a.pdf"), [text, [], [], []], few) == set()
    with pytest.raises(Unreadable, match="OCR할 쪽이 너무 많습니다"):
        readers._read_scans(Path("a.pdf"), [[], [], []], few)
    assert asked == []


def test_뽑은_글이_상한을_넘으면_남은_쪽은_OCR하지_않는다(monkeypatch):
    read = []

    def pages(path, numbers):
        for number in numbers:
            read.append(number)
            yield [Line("가" * 60, 10.0, 700.0)]

    monkeypatch.setattr(ocr, "pages", pages)
    text = [Line("나" * 30, 10.0, 700.0)]
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        # 글자 층 30자 + 60자 + 60자
        readers._read_scans(Path("a.pdf"), [text, [], [], [], []], replace(ON, max_chars=100))
    assert read == [1, 2]


def test_OCR한_쪽은_낱말_가운데서_바뀐_줄로_보고_잇지_않는다(monkeypatch):
    full = "가" * 30
    lines = [Line(full, 10.0, h, 0.0, 300.0, ends_blank=h == 700.0) for h in (700.0, 685.0, 670.0)]
    monkeypatch.setattr(readers, "_strip_running", lambda pages, *_: pages)
    monkeypatch.setattr("playground.rag.pdf.Pdf.pages", lambda self, count: iter([lines, []]))
    monkeypatch.setattr(ocr, "pages", lambda path, numbers: iter([lines]))
    drawn, scanned = readers.read(FIXTURES / "travel.pdf", ON)
    assert drawn.text == f"{full}\n{full}{full}"
    assert scanned.text == f"{full}\n{full}\n{full}"


def test_일찍_끝난_오른쪽_단의_되풀이되는_본문은_바닥글로_지우지_않는다(monkeypatch):
    left = [Line(f"왼쪽 단의 본문 {chr(0xAC00 + n)}", 10.0, 700.0 - 15 * n) for n in range(14)]
    right = [Line(f"오른쪽 단의 본문 {chr(0xAC00 + n)}", 10.0, 697.0 - 15 * n) for n in range(10)]
    foot = Line("사내 한정", 10.0, 20.0)
    monkeypatch.setattr("playground.rag.pdf.Pdf.pages", lambda self, count: iter([[], []]))
    monkeypatch.setattr(ocr, "pages", lambda path, numbers: iter([[*left, *right, foot]] * 2))
    first, second = readers.read(FIXTURES / "travel.pdf", ON)
    assert second.text.endswith(f"{right[-2].text}\n{right[-1].text}")
    assert first.text.endswith(foot.text)


def test_한_쪽을_못_읽어도_다른_쪽은_읽는다(monkeypatch):
    def render(path, number):
        if number == 0:
            raise ValueError("깨진 그림")
        return paper(), 1.0

    monkeypatch.setattr(ocr, "load", lambda: None)
    monkeypatch.setattr(ocr, "render", render)
    monkeypatch.setattr(ocr, "read", lambda image, scale: ["줄"])
    assert list(ocr.pages(Path("a.pdf"), [0, 1])) == [[], ["줄"]]


def test_너무_큰_그림은_풀지_않는다(tmp_path, monkeypatch):
    path = scan(FIXTURES / "travel.pdf", tmp_path / "scan.pdf")
    image, scale = ocr.render(path, 0)
    assert max(image.shape) == pytest.approx(792 * scale, abs=2)
    monkeypatch.setattr(ocr, "MAX_PIXELS", image.size // 2)
    with pytest.raises(ValueError, match="그림이 너무 큽니다"):
        ocr.render(path, 0)


def test_아주_큰_쪽은_줄여_그린다(tmp_path):
    out = pdfium.PdfDocument.new()
    out.new_page(14_400, 7_200)
    out.save(tmp_path / "도면.pdf")
    image, scale = ocr.render(tmp_path / "도면.pdf", 0)
    assert max(image.shape) == ocr.MAX_SIDE and scale == ocr.MAX_SIDE / 14_400


def test_모델을_못_받으면_파일을_건너뛰지_않고_오류로_멈춘다(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("네트워크 없음")

    ocr.load.cache_clear()
    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    path = scan(FIXTURES / "travel.pdf", tmp_path / "scan.pdf")
    with pytest.raises(OcrUnavailable, match="네트워크 없음"):
        readers.read(path, ON)


@pytest.mark.skipif(not os.getenv("OCR_MODEL_TEST"), reason="실제 모델을 받아 쓴다")
def test_실제_모델로_스캔한_PDF를_글자_층이_있는_것처럼_읽는다(tmp_path):
    ocr.load.cache_clear()
    path = scan(HANDBOOK, tmp_path / "scan.pdf", angle=0.7)
    with pytest.raises(Unreadable, match="INGEST_MAX_OCR_PAGES"):
        readers.read(path)
    expected, found = readers.read(HANDBOOK), readers.read(path, ON)
    assert [page.number for page in found] == [page.number for page in expected]
    truth, text = ("\n".join(page.text for page in pages) for pages in (expected, found))
    assert text.splitlines()[0] == truth.splitlines()[0]  # "# 제목"
    # OCR은 낱말 가운데서 바뀐 줄을 잇지 않으므로 낱말이 아니라 글자와 띄어쓰기를 견준다
    result = compare(path, truth, text)
    assert result.found / result.places > 0.95
    wrong = [spot for spot in result.mistakes if "띄어쓰기" in spot.kind]
    assert result.spaces > 80 and len(wrong) <= 3, wrong


@pytest.mark.skipif(not os.getenv("OCR_MODEL_TEST"), reason="실제 모델을 받아 쓴다")
def test_실제_모델로_돌아간_쪽도_바로_선_쪽과_같게_읽는다():
    ocr.load.cache_clear()
    page, scale = ocr.render(HANDBOOK, 0)
    expected = [line.text for line in ocr.read(page, scale)]
    assert expected
    for turns in (1, 2, 3):
        turned = np.rot90(page, turns).copy()
        assert [line.text for line in ocr.read(turned, scale)] == expected
