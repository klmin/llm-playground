"""한글 문서(HWP 5.0, HWPX)에서 색인할 글을 뽑는다. readers.READERS가 부른다.

HWP 5.0 (한컴 공개 문서 「한글 문서 파일 형식 5.0」)
    OLE 복합 파일이다. FileHeader 스트림의 속성(압축·암호·배포용)을 보고 BodyText/Section0..N
    스트림을 차례로 읽는다. 스트림은 raw deflate로 압축돼 있고, 풀면 레코드(태그·깊이·크기를 담은
    머리 4바이트 + 데이터)가 이어진다. 글은 문단(PARA_HEADER) 아래 PARA_TEXT(UTF-16LE)에 있다.
    표·글상자·각주는 문단에 딸린 개체(CTRL_HEADER)이고, 그 안의 글은 깊이가 더 깊은 문단이다.
    표는 칸(LIST_HEADER)마다 행 번호가 있어 행 단위로 "칸 | 칸"으로 묶는다. 캡션은 표 앞에 따로 낸다
HWPX (KS X 6101, OWPML)
    zip 안의 Contents/section0.xml..에 문단(p) → 글(run/t), 표(tbl) → 행(tr) → 칸(tc) → subList

- 머리말·꼬리말은 쪽마다 반복되는 글이라 뺀다
- 문단 모양(개요 수준)은 읽지 않는다. 제목을 "# "로 바꾸는 것은 DOCX만 한다
- 배포용 문서(본문을 암호화해 ViewText에 둔 것), 암호 문서, 압축이 중간에 끊긴 본문은 Unreadable
- 레코드를 트리로 모으지 않고 순서대로 한 번 지나며 글을 낸다(_Walker). 빈 레코드 수십만 개짜리
  본문도 메모리에 쌓이지 않는다
- 풀었을 때 크기 상한(max_unzipped)은 HWP는 압축을 풀면서, HWPX는 zip 목록으로 본다
"""

from __future__ import annotations

import re
import struct
import sys
import zipfile
import zlib
from array import array
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from playground.rag.chunking import Page
from playground.rag.readers import Blocks, Limits, Unreadable, check_unzipped

# 레코드 태그 (HWPTAG_BEGIN = 0x10 기준)
PARA_HEADER, PARA_TEXT, CTRL_HEADER, LIST_HEADER, TABLE = 0x42, 0x43, 0x47, 0x48, 0x4D

# FileHeader 속성 비트
COMPRESSED, PASSWORD, DISTRIBUTION = 1, 2, 4

# PARA_TEXT의 제어 문자. 글자 하나 크기(char)가 아니면 제어 코드 + 매개변수로 8칸(16바이트)을 쓴다
_CHAR_CONTROLS = {0, 10, 13, *range(24, 32)}
_SKIPPED_CONTROLS = {b"head", b"foot"}  # 머리말·꼬리말
_BREAKS = {"lineBreak": "\n", "tab": " "}  # HWPX 글 속의 빈 요소

Out = Callable[[str], None]
_TOO_BIG = "풀었을 때 너무 큽니다 (압축 폭탄일 수 있습니다)"


def read_hwp(path: Path, limits: Limits) -> list[Page]:
    import olefile

    if not olefile.isOleFile(str(path)):
        raise Unreadable("HWP 5.0 형식이 아닙니다 (HWP 3.0 같은 옛 형식은 읽지 않습니다)")
    blocks = Blocks(limits)
    with olefile.OleFileIO(str(path)) as ole:
        header = ole.openstream("FileHeader").read(256)
        if not header.startswith(b"HWP Document File"):
            raise Unreadable("HWP 문서가 아닙니다")
        (flags,) = struct.unpack_from("<I", header, 36)
        if flags & PASSWORD:
            raise Unreadable("암호가 걸린 HWP입니다")
        if flags & DISTRIBUTION:
            raise Unreadable("배포용 문서입니다 (본문이 암호화돼 있습니다)")
        sections = _sections(ole.listdir(streams=True, storages=False))
        if not sections:
            raise Unreadable("본문(BodyText)이 없습니다")
        unzipped = 0
        for name in sections:
            budget = limits.max_unzipped - unzipped
            if flags & COMPRESSED:
                data = _inflate(ole.openstream(name).read(), budget)
            else:  # 압축하지 않은 본문은 읽기 전에 스트림 크기로 본다
                if ole.get_size(name) > budget:
                    raise Unreadable(_TOO_BIG)
                data = ole.openstream(name).read()
            unzipped += len(data)
            walker = _Walker(blocks)
            for record in _records(data):
                walker.feed(*record)
            walker.finish()
    return [blocks.page()]


def _sections(streams: list[list[str]]) -> list[str]:
    numbered = (
        (int(m.group(1)), "/".join(s))
        for s in streams
        if len(s) == 2 and s[0] == "BodyText" and (m := re.fullmatch(r"Section(\d+)", s[1]))
    )
    return [name for _, name in sorted(numbered)]


def _inflate(data: bytes, budget: int) -> bytes:
    """raw deflate를 풀되 budget을 넘으면 거기서 멈춘다 (압축 폭탄). 끝 표시 없이 끊긴
    스트림은 앞부분만으로 색인하지 않게(옛 청크를 일부 내용으로 바꾸지 않게) 읽지 못함으로"""
    inflater = zlib.decompressobj(-15)
    out = inflater.decompress(data, max(budget, 0) + 1)
    if len(out) > budget:
        raise Unreadable(_TOO_BIG)
    if not inflater.eof:
        raise Unreadable("본문 압축이 중간에 끊겼습니다")
    return out


def _records(data: bytes) -> Iterator[tuple[int, int, bytes]]:
    """(태그, 깊이, 데이터)를 하나씩 낸다. 레코드를 모아 두지 않는다"""
    pos = 0
    while pos + 4 <= len(data):
        (head,) = struct.unpack_from("<I", data, pos)
        tag, level, size = head & 0x3FF, (head >> 10) & 0x3FF, head >> 20
        pos += 4
        if size == 0xFFF:  # 4095바이트 이상이면 크기가 뒤따르는 4바이트에 있다
            (size,) = struct.unpack_from("<I", data, pos)
            pos += 4
        if pos + size > len(data):
            raise ValueError("레코드가 잘렸습니다")
        yield tag, level, data[pos : pos + size]
        pos += size
    if pos != len(data):  # 다음 레코드의 머리(4바이트)가 다 오지 않았다
        raise ValueError("레코드가 잘렸습니다")


@dataclass
class _Control:
    """지금 안에 있는 개체. 깊이가 이 개체 이하인 레코드가 오면 끝난다"""

    level: int
    skip: bool = False  # 머리말·꼬리말: 안의 글을 버린다
    table: bool = False
    cells: bool = False  # 표: TABLE 레코드 앞은 캡션, 뒤는 칸
    rows: dict[int, list[str]] = field(default_factory=dict)  # 다 읽은 칸은 글 하나로
    row: int = 0
    parts: list[str] | None = None  # 읽는 중인 칸의 문단들
    mark: int = 0  # 이 표를 열 때의 Blocks.held. 닫을 때 여기까지 푼다


class _Walker:
    """레코드를 순서대로 한 번 지나며 글을 낸다. 트리를 만들지 않아 메모리는 개체 깊이와
    표 하나의 칸 글만큼만 쓴다 (빈 레코드 수십만 개짜리 본문도 쌓이지 않는다).

    레코드는 부모 바로 뒤에 깊이 + 1로 온다. 표의 칸(LIST_HEADER)과 그 칸의 문단은 표 개체보다
    한 단계 깊은 같은 깊이로 이어지고, 칸 머리에 행 번호가 있다"""

    def __init__(self, blocks: Blocks) -> None:
        # 표 칸의 글은 행을 다 모은 뒤에 블록이 되므로 모으는 동안 blocks.hold로 센다.
        # 칸마다 구분자(" | ") 3자를 세어 빈 칸만 아주 많은 표도 상한에 걸린다
        self.blocks = blocks
        self.stack: list[_Control] = []

    def feed(self, tag: int, level: int, data: bytes) -> None:
        while self.stack and self.stack[-1].level >= level:
            self._close(self.stack.pop())
        if any(c.skip for c in self.stack):
            return
        inner = self.stack[-1] if self.stack else None
        if tag == PARA_TEXT:
            room = self.blocks.room()
            text, whole = _para_text(data, room)
            if not whole:  # 문단 하나가 남은 글자 수보다 길다 → 상한 초과로 거절
                self.blocks.check(room + 1)
            if text := _clean(text):
                self._emit(text)
        elif tag == CTRL_HEADER:
            name = data[:4][::-1]  # 개체 이름은 거꾸로 저장된다 (b" lbt" → b"tbl ")
            if name == b"tbl ":
                self.stack.append(_Control(level, table=True, mark=self.blocks.held))
            elif name in _SKIPPED_CONTROLS:
                self.stack.append(_Control(level, skip=True))
        elif inner and inner.table and level == inner.level + 1:
            if tag == TABLE:
                inner.cells = True
            elif tag == LIST_HEADER and inner.cells:
                # 문단 수(2) + 예약(2) + 속성(4) 뒤에 열 주소(2), 행 주소(2)
                (row,) = struct.unpack_from("<H", data, 10)
                _end_cell(inner)
                self.blocks.hold(3)
                inner.row, inner.parts = row, []

    def finish(self) -> None:
        while self.stack:
            self._close(self.stack.pop())

    def _emit(self, text: str) -> None:
        """가장 안쪽 표의 칸에 넣는다. 표 밖이거나 캡션이면 바깥으로 (캡션은 표 앞의 글)"""
        for control in reversed(self.stack):
            if control.table and control.parts is not None:
                self.blocks.hold(len(text) + 1)
                control.parts.append(text)
                return
        self.blocks.add(text)

    def _close(self, control: _Control) -> None:
        if control.table:
            _end_cell(control)
            self.blocks.release_to(control.mark)
            for row in sorted(control.rows):
                _row(control.rows[row], self._emit)


def _end_cell(table: _Control) -> None:
    if table.parts is not None:
        table.rows.setdefault(table.row, []).append(" ".join(table.parts))
        table.parts = None


def _para_text(data: bytes, limit: int) -> tuple[str, bool]:
    """UTF-16LE 문단 글에서 제어 문자를 뺀다. 남길 글이 limit칸을 넘으면 거기서 멈추고
    (글, False)를 돌려준다. 2바이트 배열로 다뤄 큰 문단도 크기의 몇 배만 쓴다"""
    units = array("H")
    units.frombytes(data[: len(data) // 2 * 2])
    if sys.byteorder == "big":
        units.byteswap()
    kept = array("H")
    i = 0
    while i < len(units) and len(kept) <= max(limit, 0):
        unit = units[i]
        if unit >= 32:
            kept.append(unit)
        elif unit == 9:  # 탭은 8칸짜리 제어지만 글로는 공백이다
            kept.append(0x20)
        elif unit in (10, 30, 31):  # 줄 바꿈, 묶음 빈칸, 고정폭 빈칸
            kept.append(0x0A if unit == 10 else 0x20)
        i += 1 if unit >= 32 or unit in _CHAR_CONTROLS else 8
    whole = i >= len(units)
    if sys.byteorder == "big":
        kept.byteswap()
    return kept.tobytes().decode("utf-16-le", errors="replace"), whole


def read_hwpx(path: Path, limits: Limits) -> list[Page]:
    from lxml import etree

    blocks = Blocks(limits)
    with zipfile.ZipFile(path) as archive:
        check_unzipped(archive, limits)
        numbered = (
            (int(m.group(1)), name)
            for name in archive.namelist()
            if (m := re.fullmatch(r"Contents/section(\d+)\.xml", name))
        )
        sections = [name for _, name in sorted(numbered)]
        if not sections:
            raise Unreadable("본문(section)이 없습니다")
        # 엔티티를 펼치지 않고(billion laughs) 외부 문서를 가져오지 않는다
        parser = etree.XMLParser(resolve_entities=False, no_network=True)
        reader = _Hwpx(blocks)
        for name in sections:
            reader.paragraphs(etree.fromstring(archive.read(name), parser), blocks.add)
    return [blocks.page()]


def _local(element) -> str:
    tag = element.tag
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""  # 주석·처리 지시는 ""


class _Hwpx:
    """구역 XML의 문단을 본문 순서대로 낸다. 칸·문단의 글은 다 모은 뒤에 블록이 되므로
    모으는 동안 blocks.hold로 세어 큰 칸·문단 하나도 상한에서 멈춘다 (HWP의 _Walker와 같다)"""

    def __init__(self, blocks: Blocks) -> None:
        self.blocks = blocks

    def paragraphs(self, parent, out: Out) -> None:
        """parent 바로 아래 문단들. 문단의 글을 먼저 내고 그 안의 표·개체를 뒤에 낸다"""
        for p in parent:
            if _local(p) != "p":
                continue
            text: list[str] = []
            objects = []
            with self.blocks.holding():
                for run in p:
                    if _local(run) != "run":
                        continue
                    for item in run:
                        if _local(item) == "t":
                            text.append(piece := _hwpx_text(item))
                            self.blocks.hold(len(piece))
                        else:  # 표·글상자·각주·머리말 등. 글이 없는 설정(secPr 등)은 지나간다
                            objects.append(item)
            if joined := _clean("".join(text)):
                out(joined)
            for item in objects:
                self.object(item, out)

    def object(self, element, out: Out) -> None:
        name = _local(element)
        if name in ("header", "footer"):
            return
        if name == "tbl":
            # 캡션(caption/subList)을 표 앞에 따로 내고 행을 낸다
            for child in element:
                if _local(child) != "tr":
                    self.object(child, out)
            for tr in element:
                if _local(tr) == "tr":
                    with self.blocks.holding():
                        cells = [self.cell(tc) for tc in tr if _local(tc) == "tc"]
                    _row(cells, out)
        elif name == "subList":
            self.paragraphs(element, out)
        else:  # 글상자(drawText)·각주(footNote)처럼 안쪽에 subList가 있는 개체
            for child in element:
                self.object(child, out)

    def cell(self, tc) -> str:
        self.blocks.hold(3)  # 칸 구분자 " | ". 빈 칸만 아주 많은 행도 상한에 걸린다
        parts: list[str] = []

        def put(text: str) -> None:
            self.blocks.hold(len(text) + 1)
            parts.append(text)

        for child in tc:
            if _local(child) == "subList":
                self.paragraphs(child, put)
        return " ".join(parts)


def _hwpx_text(t) -> str:
    """글(t) 안의 줄 바꿈(lineBreak)·탭(tab)은 빈 요소라 itertext로는 앞뒤 낱말이 붙는다"""
    parts = [t.text or ""]
    for child in t:
        name = _local(child)  # 주석이면 "" (주석의 글은 버린다)
        parts.append(_BREAKS.get(name) or (_hwpx_text(child) if name else ""))
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(text: str) -> str:
    """번호·필드 같은 제어를 빼면 그 자리에 공백이 겹친다"""
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def _row(cells: list[str], out: Out) -> None:
    if any(cells):  # 빈 칸은 열 위치를 지키려고 남기고, 다 빈 행은 뺀다
        out(" | ".join(cells))
