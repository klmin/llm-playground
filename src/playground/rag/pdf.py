"""PDF 글자 층을 줄로 읽는다 (pdfminer.six). 쪽 번호·머리글·제목은 readers.py가 다룬다.

PDF에는 낱말도 줄도 없고 글자마다 자리만 있다. pdfminer가 셈한 글자 자리로
1. 줄: 이어서 그린 같은 기준선의 글자를 한 줄로 묶고 가로 자리로 정렬한다. 쪽 전체를 기준선으로
   묶지 않으므로, 단마다 이어 그리는 다단 문서의 왼쪽·오른쪽 줄이 섞이지 않는다
2. 띄어쓰기: 두 글자 사이에 공백 글자를 그렸거나, 글자 크기에 견줘 넓게 떨어졌으면 띄운다
3. 낱말 가운데 줄바꿈: 한글은 낱말 가운데서도 줄이 바뀐다("회|사"). 꽉 찬 줄의 끝에 공백 글자가
   없으면 잇는다 (breaks)

pdfminer의 글 상자 묶기(LAParams)는 쓰지 않는다. 글꼴이 바뀔 때마다 줄을 나눠 한글 사이의 숫자가
따로 떨어진다. 글자마다 만드는 LTChar도 무거워 필요한 값만 담는 장치(_GlyphDevice)를 쓴다."""

from __future__ import annotations

import logging
import math
import unicodedata
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pdfminer.lzw import LZWDecoder
from pdfminer.pdfdevice import PDFTextDevice
from pdfminer.pdfdocument import PDFDocument, PDFPasswordIncorrect
from pdfminer.pdffont import PDFUnicodeNotDefined
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import (
    LITERALS_ASCII85_DECODE,
    LITERALS_FLATE_DECODE,
    LITERALS_LZW_DECODE,
    LITERALS_RUNLENGTH_DECODE,
    PDFStream,
)

# 깨진 PDF마다 경고를 여러 줄 남긴다. 건너뛴 이유는 Unreadable로 한 번 알리므로 오류만 둔다
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# 길이는 모두 글자 크기의 배수
SAME_LINE = 0.5  # 기준선이 이보다 가까우면 같은 줄 (위·아래 첨자)
LATIN_GAP = 0.15  # 라틴 글자 사이가 이만큼 벌어지면 띄어쓰기 (양쪽 맞춤은 공백 0.25~0.33을 줄인다)
WIDE_GAP = 0.24  # 한글이 낀 자리. 워드프로세서가 한글과 숫자 사이에 두는 0.2는 띄어쓰기가 아니다
COLUMN_GAP = 1.5  # 이보다 벌어진 곳이 있으면 표의 행처럼 칸을 나눈 줄
FULL = 1.5  # 오른쪽 끝에서 이 안쪽까지 온 줄은 꽉 찼다
LINE_PITCH = 2.5  # 이보다 아래에 있는 줄은 이어지는 줄이 아니다

# 단의 오른쪽 끝을 볼 앞뒤 줄 수. 보통 쪽 전체이고, 줄이 아주 많은 쪽에서 느려지지 않게 한다
NEARBY = 100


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
        resources = PDFResourceManager()
        device = _GlyphDevice(resources, count)
        interpreter = PDFPageInterpreter(resources, device)
        for page in self._pages:
            interpreter.process_page(page)
            yield to_lines(device.take())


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
        and not (line.columns or after.columns)
        and math.isclose(line.size, after.size, abs_tol=0.2)
        and 0 < line.height - after.height <= LINE_PITCH * line.size
        and _overlaps(line, after)
        and line.right >= _right_edge(lines, i) - FULL * line.size
    )


def _right_edge(lines: list[Line], i: int) -> float:
    """i번째 줄이 있는 단의 오른쪽 끝: 가로로 겹치는 가까운 줄 가운데 가장 오른쪽까지 온 자리"""
    near = lines[max(i - NEARBY, 0) : i + NEARBY]
    return max(other.right for other in near if _overlaps(lines[i], other))


def _overlaps(a: Line, b: Line) -> bool:
    return a.direction == b.direction and a.left < b.right and b.left < a.right


def to_lines(glyphs: list[Glyph]) -> list[Line]:
    """그린 차례의 글자들을 줄로. 공백만 있는 줄은 뺀다"""
    lines: list[Line] = []
    group: list[Glyph] = []
    for glyph in glyphs:
        if group and not _same_line(group[0], glyph):
            lines += _line(group)
            group = []
        group.append(glyph)
    return lines + _line(group)


def _same_line(a: Glyph, b: Glyph) -> bool:
    near = abs(a.baseline - b.baseline) < SAME_LINE * max(a.size, b.size)
    return near and a.direction == b.direction


def _line(group: list[Glyph]) -> list[Line]:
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
            gap = (glyph.start - before.end) / (max(glyph.size, before.size) or 1)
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
        )
    ]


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
    """그린 차례대로 글자를 모은다. 그림·선은 무시한다"""

    def __init__(self, resources: PDFResourceManager, count: Callable[[int], None]) -> None:
        super().__init__(resources)
        self._count = count
        self._total = 0
        self._glyphs: list[Glyph] = []

    def take(self) -> list[Glyph]:
        glyphs, self._glyphs = self._glyphs, []
        return glyphs

    def render_char(
        self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate
    ) -> float:
        advance = font.char_width(cid) * fontsize * scaling
        try:
            text = font.to_unichr(cid)
        except PDFUnicodeNotDefined:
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

    def _bounded(self, obj: object) -> object:
        if type(obj) is not PDFStream:
            return obj
        return _Stream(obj.attrs, obj.rawdata, obj.decipher, self._budget)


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
