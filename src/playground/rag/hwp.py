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
- 배포용 문서(본문을 암호화해 ViewText에 둔 것)와 암호 문서는 Unreadable
- 풀었을 때 크기 상한(max_unzipped)은 HWP는 압축을 풀면서, HWPX는 zip 목록으로 본다
"""

from __future__ import annotations

import re
import struct
import zipfile
import zlib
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

Out = Callable[[str], None]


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
            data = ole.openstream(name).read()
            if flags & COMPRESSED:
                data = _inflate(data, limits.max_unzipped - unzipped)
            unzipped += len(data)
            _hwp_blocks(_tree(_records(data)), blocks.add)
    return [blocks.page()]


def _sections(streams: list[list[str]]) -> list[str]:
    numbered = (
        (int(m.group(1)), "/".join(s))
        for s in streams
        if len(s) == 2 and s[0] == "BodyText" and (m := re.fullmatch(r"Section(\d+)", s[1]))
    )
    return [name for _, name in sorted(numbered)]


def _inflate(data: bytes, budget: int) -> bytes:
    """raw deflate를 풀되 budget을 넘으면 거기서 멈춘다 (압축 폭탄)"""
    out = zlib.decompressobj(-15).decompress(data, max(budget, 0) + 1)
    if len(out) > budget:
        raise Unreadable("풀었을 때 너무 큽니다 (압축 폭탄일 수 있습니다)")
    return out


@dataclass
class _Record:
    tag: int
    level: int
    data: bytes
    children: list[_Record] = field(default_factory=list)


def _records(data: bytes) -> Iterator[_Record]:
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
        yield _Record(tag, level, data[pos : pos + size])
        pos += size


def _tree(records: Iterator[_Record]) -> list[_Record]:
    """깊이(level)로 부모·자식을 잇는다. 레코드는 부모 바로 뒤에 깊이 + 1로 온다"""
    roots: list[_Record] = []
    stack: list[_Record] = []
    for record in records:
        while stack and stack[-1].level >= record.level:
            stack.pop()
        (stack[-1].children if stack else roots).append(record)
        stack.append(record)
    return roots


def _hwp_blocks(records: list[_Record], out: Out) -> None:
    for record in records:
        if record.tag == PARA_HEADER:
            texts = (_para_text(c.data) for c in record.children if c.tag == PARA_TEXT)
            if text := _clean("".join(texts)):
                out(text)
            _hwp_blocks([c for c in record.children if c.tag != PARA_TEXT], out)
        elif record.tag == CTRL_HEADER:
            control = record.data[:4][::-1]  # 개체 이름은 거꾸로 저장된다 (b" lbt" → b"tbl ")
            if control == b"tbl ":
                _hwp_table(record, out)
            elif control not in _SKIPPED_CONTROLS:
                _hwp_blocks(record.children, out)
        else:  # 글상자처럼 개체 안에 다시 문단 목록이 있는 것
            _hwp_blocks(record.children, out)


def _hwp_table(table: _Record, out: Out) -> None:
    """TABLE 레코드 앞은 캡션, 뒤는 칸이다. 칸(LIST_HEADER)과 그 칸의 문단은 같은 깊이로
    이어지고, 칸 머리에 행 번호가 있다"""
    at = next((i for i, r in enumerate(table.children) if r.tag == TABLE), len(table.children))
    _hwp_blocks(table.children[:at], out)
    rows: dict[int, list[list[str]]] = {}
    cell: list[str] | None = None
    for record in table.children[at + 1 :]:
        if record.tag == LIST_HEADER:
            # 문단 수(2) + 예약(2) + 속성(4) 뒤에 열 주소(2), 행 주소(2)
            (row,) = struct.unpack_from("<H", record.data, 10)
            cell = []
            rows.setdefault(row, []).append(cell)
            _hwp_blocks(record.children, cell.append)
        elif cell is not None:
            _hwp_blocks([record], cell.append)
    for row in sorted(rows):
        _row([" ".join(c) for c in rows[row]], out)


def _para_text(data: bytes) -> str:
    units = struct.unpack(f"<{len(data) // 2}H", data[: len(data) // 2 * 2])
    kept: list[int] = []
    i = 0
    while i < len(units):
        unit = units[i]
        if unit >= 32:
            kept.append(unit)
        elif unit == 9:  # 탭은 8칸짜리 제어지만 글로는 공백이다
            kept.append(0x20)
        elif unit in (10, 30, 31):  # 줄 바꿈, 묶음 빈칸, 고정폭 빈칸
            kept.append(0x0A if unit == 10 else 0x20)
        i += 1 if unit >= 32 or unit in _CHAR_CONTROLS else 8
    return struct.pack(f"<{len(kept)}H", *kept).decode("utf-16-le", errors="replace")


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
        for name in sections:
            _hwpx_blocks(etree.fromstring(archive.read(name), parser), blocks.add)
    return [blocks.page()]


def _local(element) -> str:
    tag = element.tag
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""  # 주석·처리 지시는 ""


def _hwpx_blocks(parent, out: Out) -> None:
    """parent 바로 아래 문단들. 문단의 글을 먼저 내고 그 안의 표·개체를 뒤에 낸다"""
    for p in parent:
        if _local(p) != "p":
            continue
        text: list[str] = []
        objects = []
        for run in p:
            if _local(run) != "run":
                continue
            for item in run:
                if _local(item) == "t":
                    text.append("".join(item.itertext()))
                else:  # 표·글상자·각주·머리말 등. 글이 없는 설정(secPr 등)은 그냥 지나간다
                    objects.append(item)
        if joined := _clean("".join(text)):
            out(joined)
        for item in objects:
            _hwpx_object(item, out)


def _hwpx_object(element, out: Out) -> None:
    name = _local(element)
    if name in ("header", "footer"):
        return
    if name == "tbl":
        for tr in element:
            if _local(tr) == "tr":
                _row([_hwpx_cell(tc) for tc in tr if _local(tc) == "tc"], out)
    elif name == "subList":
        _hwpx_blocks(element, out)
    else:  # 글상자(drawText)·각주(footNote)처럼 안쪽에 subList가 있는 개체
        for child in element:
            _hwpx_object(child, out)


def _hwpx_cell(tc) -> str:
    parts: list[str] = []
    for child in tc:
        if _local(child) == "subList":
            _hwpx_blocks(child, parts.append)
    return " ".join(parts)


def _clean(text: str) -> str:
    """번호·필드 같은 제어를 빼면 그 자리에 공백이 겹친다"""
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def _row(cells: list[str], out: Out) -> None:
    if any(cells):  # 빈 칸은 열 위치를 지키려고 남기고, 다 빈 행은 뺀다
        out(" | ".join(cells))
