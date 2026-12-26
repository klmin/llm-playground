"""PDF 글자 층을 줄로 읽는다 (pdfminer.six). 쪽 번호·머리글·제목은 readers.py가 다룬다.

PDF에는 낱말도 줄도 없고 글자마다 자리만 있다. pdfminer가 셈한 글자 자리로
1. 줄: 이어서 그린 같은 기준선의 글자를 한 줄로 묶고 가로 자리로 정렬한다. 쪽 전체를 기준선으로
   묶지 않으므로, 단마다 이어 그리는 다단 문서의 왼쪽·오른쪽 줄이 섞이지 않는다
2. 띄어쓰기: 두 글자 사이에 공백 글자를 그렸거나, 글자 크기에 견줘 넓게 떨어졌으면 띄운다
3. 낱말 가운데 줄바꿈: 한글은 낱말 가운데서도 줄이 바뀐다("회|사"). 꽉 찬 줄의 끝에 공백 글자가
   없으면 잇는다 (breaks). 표 칸은 쪽보다 좁으므로 표의 선으로 칸을 찾아(Grid) 칸이 꽉 찼는지 본다

pdfminer의 글 상자 묶기(LAParams)는 쓰지 않는다. 글꼴이 바뀔 때마다 줄을 나눠 한글 사이의 숫자가
따로 떨어진다. 글자마다 만드는 LTChar도 무거워 필요한 값만 담는 장치(_GlyphDevice)를 쓴다."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
import zlib
from bisect import bisect
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import pairwise
from pathlib import Path

from pdfminer.lzw import LZWDecoder
from pdfminer.pdfdevice import PDFTextDevice
from pdfminer.pdfdocument import PDFDocument, PDFPasswordIncorrect
from pdfminer.pdffont import PDFUnicodeNotDefined
from pdfminer.pdfinterp import PDFContentParser, PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import (
    LITERALS_ASCII85_DECODE,
    LITERALS_FLATE_DECODE,
    LITERALS_LZW_DECODE,
    LITERALS_RUNLENGTH_DECODE,
    PDFStream,
    stream_value,
)
from pdfminer.psparser import LIT, PSEOF, PSKeyword, PSLiteral
from pdfminer.utils import apply_matrix_pt, apply_matrix_rect

# 깨진 PDF마다 경고를 여러 줄 남긴다. 건너뛴 이유는 Unreadable로 한 번 알리므로 오류만 둔다
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# 길이는 모두 글자 크기의 배수
SAME_LINE = 0.5  # 기준선이 이보다 가까우면 같은 줄 (위·아래 첨자)
LATIN_GAP = 0.15  # 라틴 글자 사이가 이만큼 벌어지면 띄어쓰기 (양쪽 맞춤은 공백 0.25~0.33을 줄인다)
WIDE_GAP = 0.24  # 한글이 낀 자리. 워드프로세서가 한글과 숫자 사이에 두는 0.2는 띄어쓰기가 아니다
COLUMN_GAP = 1.5  # 이보다 벌어진 곳이 있으면 표의 행처럼 칸을 나눈 줄
FULL = 1.5  # 오른쪽 끝에서 이 안쪽까지 온 줄은 꽉 찼다
LINE_PITCH = 2.5  # 이보다 아래에 있는 줄은 이어지는 줄이 아니다
NARROW_CELL = 5.5  # 이보다 좁은 칸은 "대표이사 승인" 하나로도 꽉 차, 줄바꿈이 새 항목일 때가 많다
CELL_SLACK = 0.1  # 칸의 남은 폭을 잴 때 봐주는 오차
BLANK = 0.5  # 공백 글자의 폭 (글꼴에 따라 0.25~0.5)

# 단의 오른쪽 끝을 볼 앞뒤 줄 수. 보통 쪽 전체이고, 줄이 아주 많은 쪽에서 느려지지 않게 한다
NEARBY = 100

# 표의 선 (길이 단위는 포인트)
RULE_MIN = 4  # 이보다 짧은 선은 칸의 경계가 아니다 (글머리표, 그림)
RULE_SLANT = 1  # 이만큼 기운 것까지 가로선·세로선으로, 이만큼 어긋난 것까지 같은 선으로 본다
MAX_RULES = 5000  # 선이 이보다 많은 쪽은 도면이나 그림이다. 칸을 찾지 않는다
MAX_PADDING = 6  # 칸의 선과 글 사이 (기본값이 Word 5.4, 한글 5.1). 이보다 크면 가운데 맞춘 글이다
FRAME = 0.4  # 쪽 넓이의 이 배를 넘으면 칸이 아니라 쪽의 테두리나 배경이다


@dataclass(frozen=True, slots=True)
class Glyph:
    """글자 하나와 그 자리. 자리는 글을 쓰는 방향을 가로축으로 돌린 좌표라, 돌려 쓴 글도
    가로로 쓴 글과 같이 다룬다"""

    text: str
    start: float
    end: float
    baseline: float
    size: float
    direction: tuple[float, float] = (1.0, 0.0)


@dataclass(frozen=True, slots=True)
class Cell:
    """선으로 둘러싸인 표 칸"""

    left: float
    right: float
    bottom: float
    top: float


@dataclass(frozen=True, slots=True)
class Part:
    """줄에서 표 칸 하나에 든 글"""

    cell: Cell
    left: float
    columns: bool  # 칸 안에서 다시 열로 나뉘었다


@dataclass(frozen=True)
class Line:
    text: str
    size: float  # 가장 많은 글자의 크기
    height: float  # 기준선 높이
    left: float = 0.0
    right: float = 0.0
    direction: tuple[float, float] = (1.0, 0.0)
    ends_blank: bool = False  # 줄 끝에 공백 글자를 그렸다: 낱말 사이에서 바뀐 줄
    columns: bool = False  # 칸을 나눈 줄
    # 표의 한 행에서 이웃한 칸의 글은 한 줄이 되기도 해서, 줄이 시작하는 칸과 끝나는 칸을 따로 둔다
    first: Part | None = None
    last: Part | None = None
    padding: float = 0.0  # 그 쪽의 표에서 칸의 선과 글 사이
    head: float = 0.0  # 줄 맨 앞에서 나눌 수 없는 글의 폭: 첫 글자와 뒤에 붙은 문장부호


class Locked(Exception):
    """보기 암호가 걸린 PDF"""


class TooLarge(Exception):
    """스트림을 푼 크기의 합이 상한을 넘었다"""


class Pdf:
    """열린 PDF. pages는 쪽마다 줄들을 차례로 읽어 내므로, 다 읽기 전에 멈출 수 있다"""

    def __init__(self, path: Path, max_unpacked: int) -> None:
        parser = _Parser(BytesIO(path.read_bytes()), _Budget(max_unpacked))
        try:
            document = PDFDocument(parser)  # 보기 암호가 빈 문자열이면 그대로 열린다
        except PDFPasswordIncorrect as e:
            raise Locked from e
        self._pages = list(PDFPage.create_pages(document))

    def __len__(self) -> int:
        return len(self._pages)

    def pages(self, count: Callable[[int], None]) -> Iterator[list[Line]]:
        """count는 글자를 읽을 때마다 지금까지의 글자 수를 받는다. 예외를 내면 읽기를 멈춘다"""
        resources = _Fonts()
        device = _GlyphDevice(resources, count)
        interpreter = _Interpreter(resources, device)
        for page in self._pages:
            interpreter.process_page(page)
            yield to_lines(*device.take())


def breaks(lines: list[Line], wraps_mark_spaces: bool) -> list[str]:
    """줄마다 그 뒤에 올 글: 줄바꿈, 낱말 가운데서 바뀐 줄이면 빈 글. wraps_mark_spaces는
    marks_spaces 참고"""
    return [
        "" if wraps_mark_spaces and not line.ends_blank and _wraps(lines, i) else "\n"
        for i, line in enumerate(lines)
    ]


def marks_spaces(pages: list[list[Line]]) -> bool:
    """낱말 사이에서 줄이 바뀔 때 줄 끝에 공백 글자를 그리는 문서인지. 그리지 않는 프로그램도 있어,
    그런 문서에서는 공백 글자가 없다고 낱말 가운데라고 볼 수 없다"""
    return any(
        line.ends_blank and _wraps(lines, i) for lines in pages for i, line in enumerate(lines)
    )


def _wraps(lines: list[Line], i: int) -> bool:
    """i번째 줄이 한 문단의 한글(이나 숫자, "1|월")과 한글 사이에서 다음 줄로 바뀐 자리인지.
    확실하지 않으면 아니라고 본다: 잘못 이으면 다른 낱말이 붙고("실제회사"), 잇지 않으면
    줄바꿈이 남을 뿐이다"""
    if i + 1 == len(lines):
        return False
    line, after = lines[i], lines[i + 1]
    return (
        (_hangul(line.text[-1]) or line.text[-1].isdigit())
        and _hangul(after.text[0])
        and math.isclose(line.size, after.size, abs_tol=0.2)
        and 0 < line.height - after.height <= LINE_PITCH * line.size
        and (_fills_cell(line, after) if line.last or after.first else _fills_column(lines, i))
    )


def _fills_cell(line: Line, after: Line) -> bool:
    """같은 칸에서 이어지는 줄이고, after의 첫 글자가 line의 남은 폭에 들어가지 않는지. 가운데
    맞춘 칸도 있어 오른쪽 끝이 아니라 폭으로 본다"""
    here, there = line.last, after.first
    if not here or not there or here.cell != there.cell or here.columns or there.columns:
        return False
    cell = here.cell
    width = cell.right - cell.left - 2 * line.padding
    room = width - (line.right - here.left)
    # 공백 뒤에서 바뀐 줄은 공백과 첫 글자가 함께 들어가지 않은 것이다 (marks_spaces)
    slack = CELL_SLACK + (BLANK if line.ends_blank else 0)
    return width >= NARROW_CELL * line.size and room < after.head + slack * line.size


def _fills_column(lines: list[Line], i: int) -> bool:
    line, after = lines[i], lines[i + 1]
    return (
        not (line.columns or after.columns)
        and _overlaps(line, after)
        and line.right >= _right_edge(lines, i) - FULL * line.size
    )


def _right_edge(lines: list[Line], i: int) -> float:
    """i번째 줄이 있는 단의 오른쪽 끝: 가로로 겹치는 가까운 줄 가운데 가장 오른쪽까지 온 자리"""
    near = lines[max(i - NEARBY, 0) : i + NEARBY]
    return max(other.right for other in near if _overlaps(lines[i], other))


def _overlaps(a: Line, b: Line) -> bool:
    return a.direction == b.direction and a.left < b.right and b.left < a.right


class Grid:
    """쪽에 그린 가로선·세로선. 글자가 있는 칸을 찾는다"""

    def __init__(self, area: float = 0.0) -> None:
        self._area = area  # 쪽 넓이
        self._across: list[tuple[float, float, float]] = []  # 가로선: 높이, 왼쪽, 오른쪽
        self._down: list[tuple[float, float, float]] = []  # 세로선: 가로 자리, 아래, 위

    def add(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if len(self._across) + len(self._down) > MAX_RULES:
            return
        if abs(x0 - x1) <= RULE_SLANT and abs(y0 - y1) >= RULE_MIN:
            self._down.append((x0, min(y0, y1), max(y0, y1)))
        elif abs(y0 - y1) <= RULE_SLANT and abs(x0 - x1) >= RULE_MIN:
            self._across.append((y0, min(x0, x1), max(x0, x1)))

    def row(self, y: float) -> list[float]:
        """높이 y를 지나는 세로선들의 가로 자리"""
        if len(self._across) + len(self._down) > MAX_RULES:
            return []
        return sorted({x for x, low, high in self._down if low <= y <= high})

    def cell(self, row: list[float], x: float, y: float) -> Cell | None:
        """row는 row(y)"""
        at = bisect(row, x)
        if not 0 < at < len(row):
            return None
        ys = [height for height, left, right in self._across if left <= x <= right]
        below = max((height for height in ys if height <= y), default=None)
        above = min((height for height in ys if height > y), default=None)
        if below is None or above is None:
            return None
        cell = Cell(row[at - 1], row[at], below, above)
        if (cell.right - cell.left) * (above - below) > FRAME * self._area:
            return None
        return cell

    def close_sides(self, slack: float) -> None:
        """바깥 세로선이 없는 표의 양옆을 막는다: 이어진 두 가로선이 같은 자리에서 시작하거나
        끝나는데 그 사이에 세로선이 없는 곳"""
        for frame in self.frames(slack):
            rows = sorted(
                (y, left, right)
                for y, left, right in self._across
                if any(
                    left - slack <= x <= right + slack and low - slack <= y <= high + slack
                    for x, low, high in frame
                )
            )
            for side in (1, 2):
                for n, row in enumerate(rows):
                    x = row[side]
                    below = next((r[0] for r in rows[n + 1 :] if abs(r[side] - x) <= slack), None)
                    if below is None:
                        continue
                    middle = (row[0] + below) / 2
                    if not any(abs(d - x) <= slack and a <= middle <= b for d, a, b in frame):
                        self.add(x, row[0], x, below)

    def rules(self, width: float) -> list[tuple[float, float, float]]:
        """width보다 긴 가로선들: 높이, 왼쪽, 오른쪽"""
        return [rule for rule in self._across if rule[2] - rule[1] > width]

    def frames(self, slack: float) -> list[list[tuple[float, float, float]]]:
        """서로 닿은 선들의 묶음(표)마다 그 세로선들. slack은 끊겨도 닿은 것으로 볼 틈"""
        found: list[list[tuple[float, float, float]]] = [[down] for down in self._down]
        for y, left, right in self._across:
            met, rest = [], []
            for frame in found:
                touched = any(
                    left - slack <= x <= right + slack and low - slack <= y <= high + slack
                    for x, low, high in frame
                )
                (met if touched else rest).append(frame)
            found = [*rest, [down for frame in met for down in frame]] if met else rest
        return found


def to_lines(glyphs: list[Glyph], grid: Grid | None = None) -> list[Line]:
    """그린 차례의 글자들을 줄로. 공백만 있는 줄은 뺀다"""
    grid = grid or Grid()
    lines: list[Line] = []
    group: list[Glyph] = []
    for glyph in glyphs:
        if group and not _same_line(group[0], glyph):
            lines += _line(group, grid)
            group = []
        group.append(glyph)
    lines += _line(group, grid)
    # 칸마다 글을 왼쪽·가운데에 맞추므로, 가장 바짝 붙은 줄이 칸의 여백을 보인다. 모두 가운데에
    # 맞췄으면 여백을 모른다. 작게 잡으면 칸이 덜 찬 것으로 보여 잇지 않을 뿐이다
    gaps = [line.last.left - line.last.cell.left for line in lines if line.last]
    padding = min(gaps, default=0.0)
    return [replace(line, padding=min(padding, MAX_PADDING)) for line in lines]


def _same_line(a: Glyph, b: Glyph) -> bool:
    near = abs(a.baseline - b.baseline) < SAME_LINE * max(a.size, b.size)
    return near and a.direction == b.direction


def _line(group: list[Glyph], grid: Grid) -> list[Line]:
    """한 줄의 글자들을 가로 자리로 정렬해 잇는다. LibreOffice는 한 줄의 공백 글자를 모아 먼저
    그리고 줄 앞으로 돌아가 글자를 그리므로 그린 차례는 읽는 차례가 아니다"""
    parts: list[str] = []
    solid: list[Glyph] = []
    blank = columns = False  # blank: 앞 글자 뒤에 공백 글자가 있었다
    for glyph in sorted(group, key=lambda g: g.start):
        if not glyph.text.strip():
            blank = True
            continue
        if solid and unicodedata.category(glyph.text[0]) == "Mn":
            parts[-1] += glyph.text  # 앞 글자 위에 겹쳐 그리는 부호
            continue
        if solid:
            before = solid[-1]
            if _redrawn(before, glyph):
                continue
            gap = _gap(before, glyph)
            columns = columns or gap > COLUMN_GAP
            wide = _wide(before.text[-1]) or _wide(glyph.text[0])
            if blank or gap >= (WIDE_GAP if wide else LATIN_GAP):
                parts.append(" ")
        parts.append(glyph.text)
        solid.append(glyph)
        blank = False
    if not solid:
        return []
    chars: dict[float, int] = {}
    for g in solid:
        size = round(g.size, 1)
        chars[size] = chars.get(size, 0) + 1
    size = max(chars, key=lambda s: chars[s])
    base = next(g for g in solid if round(g.size, 1) == size)
    first, last = _parts(solid, base, grid)
    return [
        Line(
            text=" ".join("".join(_logical(parts)).split()),
            size=size,
            height=round(base.baseline, 1),
            left=solid[0].start,
            right=max(g.end for g in solid),
            direction=base.direction,
            ends_blank=blank,
            columns=columns,
            first=first,
            last=last,
            head=_head(solid),
        )
    ]


def _gap(before: Glyph, glyph: Glyph) -> float:
    """두 글자 사이. 글자 크기의 배수"""
    return (glyph.start - before.end) / (max(glyph.size, before.size) or 1)


def _parts(solid: list[Glyph], base: Glyph, grid: Grid) -> tuple[Part | None, Part | None]:
    """줄이 시작하는 칸의 글과 끝나는 칸의 글"""
    if base.direction != (1.0, 0.0):  # 돌려 쓴 글의 자리는 선의 자리와 축이 다르다
        return None, None
    y = base.baseline + base.size / 4  # 글자 가운데쯤. 밑줄이나 칸의 아랫선에 걸리지 않게
    if not (row := grid.row(y)):
        return None, None

    def part(glyph: Glyph) -> Part | None:
        cell = grid.cell(row, _middle(glyph), y)
        if cell is None:
            return None
        inside = [g for g in solid if cell.left <= _middle(g) <= cell.right]
        if inside[0].start - cell.left < RULE_SLANT:
            return None  # 여백 없이 글에 붙은 사각형은 형광펜이나 글자 배경이다
        columns = any(_gap(a, b) > COLUMN_GAP for a, b in pairwise(inside))
        return Part(cell, inside[0].start, columns)

    return part(solid[0]), part(solid[-1])


def _middle(glyph: Glyph) -> float:
    return (glyph.start + glyph.end) / 2


def _head(solid: list[Glyph]) -> float:
    end = solid[0].end
    for glyph in solid[1:]:
        if unicodedata.category(glyph.text[0]) not in ("Po", "Pe", "Pf"):
            break
        end = glyph.end
    return end - solid[0].start


def _logical(parts: list[str]) -> list[str]:
    """왼쪽부터 보이는 차례의 글자들을 읽는 차례로. 히브리어·아랍어는 오른쪽에서 왼쪽으로 쓰되 그
    안의 라틴 글자와 숫자는 왼쪽에서 오른쪽으로 쓴다. 글자가 많은 쪽을 줄의 방향으로 본다"""
    sides = [_side(part) for part in parts]
    if "R" not in sides:
        return parts
    if sides.count("R") >= sides.count("L"):
        return _turn_runs(parts[::-1], sides[::-1], "L1", "R", lambda run: run[::-1])
    return _turn_runs(parts, sides, "R", "L", _logical)


def _turn_runs(
    parts: list[str],
    sides: list[str],
    members: str,
    others: str,
    turn: Callable[[list[str]], list[str]],
) -> list[str]:
    """members로 시작하고 끝나며 사이에 others가 없는 가장 긴 구간마다 turn으로 바꾼다"""
    turned: list[str] = []
    start = 0
    while start < len(parts):
        end = start + 1
        if sides[start] in members:
            for at in range(start + 1, len(parts)):
                if sides[at] in others:
                    break
                if sides[at] in members:
                    end = at + 1
            turned += turn(parts[start:end])
        else:
            turned.append(parts[start])
        start = end
    return turned


def _side(part: str) -> str:
    """글자를 쓰는 방향: R 오른쪽에서 왼쪽, L 왼쪽에서 오른쪽, 1 숫자,
    -는 앞뒤를 따르는 글자(공백·문장부호)"""
    kind = unicodedata.bidirectional(part[0])
    return {"R": "R", "AL": "R", "L": "L", "EN": "1", "AN": "1"}.get(kind, "-")


def _redrawn(before: Glyph, glyph: Glyph) -> bool:
    """굵게 보이려고 같은 글자를 조금 옮겨 겹쳐 그린 것인지"""
    return (
        glyph.text == before.text
        and glyph.start - before.start < 0.3 * (before.end - before.start)
        and abs(glyph.baseline - before.baseline) < 0.1 * glyph.size
    )


def _hangul(char: str) -> bool:
    return "가" <= char <= "힣"


def _wide(char: str) -> bool:
    return unicodedata.east_asian_width(char) in "WF"


class _GlyphDevice(PDFTextDevice):
    """그린 차례대로 글자를 모은다. 그림은 무시하고 곧은 선은 표의 칸을 찾게 남긴다"""

    def __init__(self, resources: PDFResourceManager, count: Callable[[int], None]) -> None:
        super().__init__(resources)
        self._count = count
        self._total = 0
        self._glyphs: list[Glyph] = []
        self._grid = Grid()

    def take(self) -> tuple[list[Glyph], Grid]:
        glyphs, self._glyphs = self._glyphs, []
        return glyphs, self._grid

    def begin_page(self, page, ctm) -> None:
        x0, y0, x1, y1 = apply_matrix_rect(ctm, page.mediabox)
        self._grid = Grid(area=abs((x1 - x0) * (y1 - y0)))

    def paint_path(self, graphicstate, stroke, fill, evenodd, path) -> None:
        """곧은 선분을 모은다. 칸을 선이 아니라 가는 사각형이나 배경색으로 그리기도 하는데, 그 변도
        칸의 경계다"""
        start = at = None
        for op, *numbers in path:
            if op == "h":
                to = start
            else:
                to = apply_matrix_pt(self.ctm, tuple(numbers[-2:]))
            if op in "lh" and at and to:
                self._grid.add(*at, *to)
            if op == "m":
                start = to
            at = to

    def render_char(
        self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate
    ) -> float:
        advance = font.char_width(cid) * fontsize * scaling
        try:
            text = font.to_unichr(cid).replace("\uffff", "")  # 글자가 아니라는 표시
        except PDFUnicodeNotDefined:
            text = ""
        if not text:
            return advance  # 무슨 글자인지 알 수 없다
        self._total += len(text)
        self._count(self._total)
        a, b, c, d, x, y = matrix
        x, y = x + c * rise, y + d * rise  # 위·아래 첨자로 올리고 내린 만큼 (Ts)
        # 글이 나아가는 방향: 가로쓰기는 글자 행렬의 가로축, 세로쓰기는 세로축의 아래쪽. 겹쳐 그리는
        # 부호는 폭이 0일 수 있어 방향을 폭이 아니라 글꼴 크기의 부호로 정한다
        vertical = font.is_vertical()
        forward = -fontsize if vertical else fontsize * scaling
        dx, dy = (c, d) if vertical else (a, b)
        scale = math.copysign(math.hypot(dx, dy), forward)
        length = abs(advance * scale)
        ux, uy = (dx / scale, dy / scale) if scale else (1.0, 0.0)
        start = x * ux + y * uy
        self._glyphs.append(
            Glyph(
                text=text,
                start=start,
                end=start + length,
                baseline=y * ux - x * uy,
                size=abs(fontsize) * math.hypot(c, d),
                direction=(round(ux, 2), round(uy, 2)),
            )
        )
        return advance


# 압축 폭탄: pdfminer는 스트림을 푼 크기에 상한이 없다. 파서가 만든 스트림을 풀기 전에 크기를 재는
# 것으로 바꾼다. 그림은 풀지 않으므로 세지 않는다. 또 pdfminer는 검사합이 깨졌거나 잘린 Flate
# 스트림을 1바이트씩 이어 붙이며 풀어 2MB에 20초가 걸리므로, Flate는 여기서 풀어 넘긴다


class _Budget:
    """파일 하나에서 스트림을 푼 크기의 합"""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def check(self, size: int) -> None:
        if size > self.left:
            raise TooLarge

    def spend(self, size: int) -> None:
        self.check(size)
        self.left -= size


class _Parser(PDFParser):
    def __init__(self, file: BytesIO, budget: _Budget) -> None:
        super().__init__(file)
        self._budget = budget

    def push(self, *objs) -> None:
        super().push(*((pos, self._bounded(obj)) for pos, obj in objs))

    def end_type(self, type_: str) -> tuple[int, list]:
        pos, objs = super().end_type(type_)
        return pos, _entries(objs) if type_ == "d" else objs

    def _bounded(self, obj: object) -> object:
        if type(obj) is not PDFStream:
            return obj
        return _Stream(obj.attrs, obj.rawdata, obj.decipher, self._budget)


def _entries(objs: list) -> list:
    """사전의 키와 값들에서 키 자리에 온 이름 아닌 것을 뺀다. 한글은 글꼴 이름의 공백을 그대로 써서
    (/BaseFont /G마켓 산스 Bold) 뒤 낱말들이 따로 읽히고, pdfminer는 짝이 맞지 않으면 문서를
    통째로 거부한다"""
    found: list = []
    for obj in objs:
        if len(found) % 2 or isinstance(obj, PSLiteral):
            found.append(obj)
    return found[: len(found) // 2 * 2]


# 그리기 명령 대부분은 수 몇 개와 연산자다. 뒤에 구분하는 글자가 보여야 연산자가 끝난 것이다
_OPERATION = re.compile(
    rb"[ \t\r\n\f]*((?:[-+]?(?:\d{1,30}(?:\.\d*)?|\.\d+)[ \t\r\n\f]+){0,6})([A-Za-z]+\*?)"
    rb"(?=[ \t\r\n\f/\[(<])"
)
# 파서의 상태를 바꾸거나 값인 낱말
_NOT_OPERATORS = {b"BI", b"ID", b"EI", b"true", b"false", b"null"}


class _Content(PDFContentParser):
    BUFSIZ = 1 << 16

    def operation(self) -> tuple[list[float], bytes] | None:
        """이어지는 것이 수와 연산자뿐이면 한 번에 읽는다. 아니면 None이고 nextobject로 읽는다.
        pdfminer는 낱말마다 여러 단계를 거쳐, 그림을 선으로 그린 쪽의 시간이 거의 다 여기에 든다"""
        if self.results or self._tokens or self.context or self.curstack:
            return None
        found = _OPERATION.match(self.buf, self.charpos)
        if not found or found[2] in _NOT_OPERATORS:
            return None
        self.charpos = found.end()
        return [float(number) for number in found[1].split()], found[2]


class _Interpreter(PDFPageInterpreter):
    def execute(self, streams) -> None:
        """pdfminer의 execute와 같되 흔한 명령은 _Content.operation으로 읽고, 연산자의 메서드를 한
        번만 찾는다"""
        self.stream_ids.clear()
        contents = []
        for stream in map(stream_value, streams):
            # 자기를 다시 그리는 스트림은 끝나지 않는다
            if stream.objid is not None and stream.objid not in self.parent_stream_ids:
                contents.append(stream)
                self.stream_ids.add(stream.objid)
        operators: dict[bytes, tuple[Callable | None, int]] = {}
        try:
            parser = _Content(contents)
            while True:
                if operation := parser.operation():
                    numbers, name = operation
                    self.argstack.extend(numbers)
                else:
                    _, obj = parser.nextobject()
                    if not isinstance(obj, PSKeyword):
                        self.push(obj)
                        continue
                    name = obj.name
                if name not in operators:
                    operators[name] = self._operator(name)
                draw, count = operators[name]
                if draw is None:
                    continue
                args = self.pop(count)
                if len(args) == count:
                    draw(*args)
        except PSEOF:
            return

    def _operator(self, operator: bytes) -> tuple[Callable | None, int]:
        """연산자를 그리는 메서드와 인자 수"""
        name = operator.decode("latin-1").replace("*", "_a").replace('"', "_w").replace("'", "_q")
        draw = getattr(self, f"do_{name}", None)
        return draw, draw.__code__.co_argcount - 1 if draw else 0


class _Fonts(PDFResourceManager):
    def get_font(self, objid: object, spec):
        # 한글은 이름에 공백이 있는 글꼴의 종류를 Type1로 잘못 적는다. CID 글꼴로 읽어야 폭을 안다
        if "CIDSystemInfo" in spec:
            spec = {**spec, "Subtype": LIT("CIDFontType2")}
        return super().get_font(objid, spec)


class _Stream(PDFStream):
    def __init__(self, attrs, rawdata, decipher, budget: _Budget) -> None:
        super().__init__(attrs, rawdata, decipher)
        self._budget = budget

    def decode(self) -> None:
        """필터를 하나씩, 푼 크기를 재고 나서 푼다 (필터를 여러 겹 씌울 수 있다)"""
        data = self.rawdata
        if self.decipher:
            data = self.decipher(self.objid, self.genno, data, self.attrs)
        filters = self.get_filters()
        for name, params in filters:
            step = PDFStream({"Filter": name, "DecodeParms": params}, self._checked(name, data))
            data = step.get_data()
            self._budget.spend(len(data))
        if not filters:
            self._budget.spend(len(data))
        self.data, self.rawdata = data, None

    def _checked(self, name: object, data: bytes) -> bytes:
        """크게 불어날 수 있는 필터는 풀기 전에 상한을 넘는지 본다. pdfminer가 풀 data를 돌려준다"""
        limit = self._budget.left
        if name in LITERALS_FLATE_DECODE:
            unpacked = _inflate(data, limit + 1)
            self._budget.check(len(unpacked))  # 뒤의 predictor가 길이를 줄이므로 여기서 본다
            return zlib.compress(unpacked, level=0)  # predictor는 pdfminer가 다룬다
        if name in LITERALS_LZW_DECODE:
            self._budget.check(_lzw_size(data, limit))
        elif name in LITERALS_RUNLENGTH_DECODE:
            self._budget.check(_run_length_size(data))
        elif name in LITERALS_ASCII85_DECODE:
            self._budget.check(data.count(b"z") * 4)  # z 하나가 0 네 바이트다
        return data


def _inflate(data: bytes, limit: int) -> bytes:
    """limit바이트까지 푼다. 잘린 스트림은 남은 데까지, 검사합만 깨진 것은 검사하지 않고 푼다"""
    try:
        return zlib.decompressobj().decompress(data, limit)
    except zlib.error:
        pass
    try:
        return zlib.decompressobj(-zlib.MAX_WBITS).decompress(data[2:], limit)  # 머리 2바이트 뒤
    except zlib.error:
        return b""


def _lzw_size(data: bytes, limit: int) -> int:
    """풀었을 때 크기. limit를 넘으면 끝까지 재지 않는다"""
    size = 0
    for chunk in LZWDecoder(BytesIO(data)).run():
        size += len(chunk)
        if size > limit:
            break
    return size


def _run_length_size(data: bytes) -> int:
    size = at = 0
    while at < len(data) and (length := data[at]) != 128:  # 128은 끝
        if length < 128:  # 뒤의 length + 1바이트를 그대로
            size += length + 1
            at += length + 2
        else:  # 뒤의 1바이트를 257 - length번
            size += 257 - length
            at += 2
    return size
