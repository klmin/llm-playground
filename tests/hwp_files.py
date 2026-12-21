"""테스트용 한글 문서(HWP 5.0, HWPX)를 만든다. 한글 프로그램 없이 형식 문서대로 짠다.

HWP 5.0은 OLE 복합 파일이다. 여기서는 섹터 512바이트, FAT 섹터 하나(최대 64KB)로 된 작은 파일만
쓴다. 4096바이트보다 작은 스트림은 mini stream에 넣어야 하므로 스트림을 4096바이트까지 0으로
채운다(본문은 레코드 크기로, FileHeader는 앞 256바이트만 읽으므로 뒤의 0은 읽지 않는다).
4096바이트 이상인 스트림은 실제 크기 그대로 둔다.
"""

from __future__ import annotations

import struct
import zipfile
import zlib
from pathlib import Path

from playground.rag.hwp import (
    CHAR_SHAPE,
    CTRL_HEADER,
    LIST_HEADER,
    PARA_CHAR_SHAPE,
    PARA_HEADER,
    PARA_TEXT,
    TABLE,
)

SECTOR = 512
FREE, END, FAT, NONE = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD, 0xFFFFFFFF


# HWP 레코드


def record(tag: int, level: int, data: bytes = b"") -> bytes:
    if len(data) >= 0xFFF:
        return struct.pack("<II", tag | level << 10 | 0xFFF << 20, len(data)) + data
    return struct.pack("<I", tag | level << 10 | len(data) << 20) + data


def control_char(code: int) -> str:
    """글 속의 개체 자리 8칸: 제어 코드, 매개변수(개체 이름 등 글자처럼 보이는 값), 제어 코드"""
    return chr(code) + "dlbt\x00\x00" + chr(code)


def para(level: int, text: str, *children: bytes, shapes: list[tuple[int, int]] = ()) -> bytes:
    """문단 하나. children은 이 문단에 딸린 개체(깊이 level + 1).
    shapes는 글자 모양 (시작 위치, 글자 모양 번호) 목록 (PARA_CHAR_SHAPE)"""
    body = record(PARA_TEXT, level + 1, (text + "\r").encode("utf-16-le"))
    if shapes:
        pairs = b"".join(struct.pack("<II", pos, shape) for pos, shape in shapes)
        body += record(PARA_CHAR_SHAPE, level + 1, pairs)
    return record(PARA_HEADER, level, b"\x00" * 22) + body + b"".join(children)


def doc_info(*sizes: int) -> bytes:
    """글자 모양(CHAR_SHAPE) 목록. 번호는 순서대로 0, 1, ...이고 기준 크기는 1/100pt"""
    return b"".join(
        record(CHAR_SHAPE, 1, b"\x00" * 42 + struct.pack("<i", size) + b"\x00" * 26)
        for size in sizes
    )


def control(level: int, name: bytes, *children: bytes) -> bytes:
    return record(CTRL_HEADER, level, name[::-1] + b"\x00" * 40) + b"".join(children)


def table(level: int, rows: list[list[str]], caption: str | None = None) -> bytes:
    """표 개체 (깊이 level). 캡션은 TABLE 앞, 칸은 TABLE 뒤에 칸 머리 + 같은 깊이의 문단"""
    inner = level + 1
    parts = []
    if caption is not None:
        parts.append(record(LIST_HEADER, inner, b"\x00" * 16) + para(inner + 1, caption))
    parts.append(record(TABLE, inner, b"\x00" * 20))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            head = struct.pack("<HHIHHHH", 1, 0, 0, c, r, 1, 1) + b"\x00" * 20
            parts.append(record(LIST_HEADER, inner, head) + para(inner, text))
    return control(level, b"tbl ", *parts)


def write_hwp(
    path: Path,
    sections: list[bytes],
    *,
    compressed: bool = True,
    flags: int = 0,
    finish: int = zlib.Z_FINISH,
    info: bytes | None = None,
) -> Path:
    """finish=zlib.Z_SYNC_FLUSH면 끝 표시 없이 끊긴 압축 스트림을 만든다.
    info는 DocInfo 스트림의 레코드 (doc_info). 없으면 DocInfo를 넣지 않는다"""
    header = b"HWP Document File".ljust(32, b"\x00")
    header += struct.pack("<II", 0x05000300, flags | (1 if compressed else 0))

    def deflate(data: bytes) -> bytes:
        packer = zlib.compressobj(wbits=-15)
        return packer.compress(data) + packer.flush(finish)

    def pad(data: bytes) -> bytes:
        # 압축하지 않은 본문은 4096바이트까지 빈 레코드(머리 4바이트, 크기 0)로 채운다
        return data + b"\x00" * (-(-max(4096 - len(data), 0) // 4) * 4)

    def pack(data: bytes) -> bytes:
        return deflate(data) if compressed else pad(data)

    top = [("FileHeader", header)] + ([("DocInfo", pack(info))] if info is not None else [])
    bodies = [(f"Section{i}", pack(s)) for i, s in enumerate(sections)]
    path.write_bytes(_compound_file(top, bodies))
    return path


def _compound_file(top: list[tuple[str, bytes]], sections: list[tuple[str, bytes]]) -> bytes:
    """Root ─ top 스트림들, BodyText ─ Section0, Section1, ...
    디렉터리: 0 Root, 1.. top, 그 뒤 BodyText, 그 뒤 Section들 (형제는 right로 잇는다)"""
    streams = top + sections
    body_text = 1 + len(top)
    count = body_text + 1 + len(sections)
    dir_sectors = -(-count // 4)
    next_sector = 1 + dir_sectors
    fat = [FAT] + [i + 2 for i in range(dir_sectors - 1)] + [END]
    data = b""
    starts: list[tuple[int, int]] = []
    for _, body in streams:
        size = max(len(body), 4096)  # 4096바이트 이상이면 실제 크기 그대로 (뒤에 0이 없다)
        body = body.ljust(-(-size // SECTOR) * SECTOR, b"\x00")
        n = len(body) // SECTOR
        starts.append((next_sector, size))
        fat += [next_sector + i + 1 for i in range(n - 1)] + [END]
        next_sector += n
        data += body
    assert len(fat) <= SECTOR // 4, "테스트 파일은 64KB까지만 만든다"

    def entry(name: str, kind: int, left=NONE, right=NONE, child=NONE, start=END, size=0):
        encoded = (name + "\x00").encode("utf-16-le")
        return struct.pack(
            "<64sHBBIII16sIQQIII",
            encoded, len(encoded), kind, 1, left, right, child, b"", 0, 0, 0, start, size, 0,
        )  # fmt: skip

    entries = [entry("Root Entry", 5, child=1)]
    for i, (name, _) in enumerate(top):
        start, size = starts[i]
        entries.append(entry(name, 2, right=2 + i, start=start, size=size))
    entries.append(entry("BodyText", 1, child=body_text + 1 if sections else NONE, start=0))
    for i, (name, _) in enumerate(sections):
        start, size = starts[len(top) + i]
        right = body_text + 2 + i if i + 1 < len(sections) else NONE
        entries.append(entry(name, 2, right=right, start=start, size=size))
    directory = b"".join(entries).ljust(dir_sectors * SECTOR, b"\x00")

    head = struct.pack(
        "<8s16sHHHHH6sIIIIIIIII",
        bytes.fromhex("D0CF11E0A1B11AE1"), b"", 0x3E, 3, 0xFFFE, 9, 6, b"",
        0, 1, 1, 0, 4096, END, 0, END, 0,
    )  # fmt: skip
    head += struct.pack("<109I", 0, *[FREE] * 108)
    fat_sector = struct.pack(f"<{SECTOR // 4}I", *fat, *[FREE] * (SECTOR // 4 - len(fat)))
    return head + fat_sector + directory + data


# HWPX

HP = "http://www.hancom.co.kr/hwpml/2011/paragraph"
HS = "http://www.hancom.co.kr/hwpml/2011/section"
HH = "http://www.hancom.co.kr/hwpml/2011/head"


def hp(text: str, *objects: str, shape: int | None = None) -> str:
    """문단 하나. objects는 같은 run에 들어가는 개체 XML (표, 머리말 등).
    shape는 run의 글자 모양 번호 (charPrIDRef)"""
    ref = f' charPrIDRef="{shape}"' if shape is not None else ""
    return f'<hp:p><hp:run{ref}><hp:t>{text}</hp:t>{"".join(objects)}</hp:run></hp:p>'


def hp_runs(*runs: tuple[int, str]) -> str:
    """글자 모양이 다른 run 여러 개로 된 문단"""
    inner = "".join(f'<hp:run charPrIDRef="{s}"><hp:t>{t}</hp:t></hp:run>' for s, t in runs)
    return f"<hp:p>{inner}</hp:p>"


def header(*sizes: int) -> str:
    """글자 모양 목록 (header.xml). 번호는 순서대로 0, 1, ...이고 height는 1/100pt"""
    shapes = "".join(f'<hh:charPr id="{i}" height="{h}"/>' for i, h in enumerate(sizes))
    return (
        f'<hh:head xmlns:hh="{HH}"><hh:refList>'
        f"<hh:charProperties>{shapes}</hh:charProperties></hh:refList></hh:head>"
    )


def sub_list(*paragraphs: str) -> str:
    return f"<hp:subList>{''.join(paragraphs)}</hp:subList>"


def hp_table(rows: list[list[str]], caption: str | None = None) -> str:
    """캡션은 한컴이 쓰는 것처럼 행보다 앞에 둔다"""
    head = f"<hp:sz/><hp:caption>{sub_list(hp(caption))}</hp:caption>" if caption else ""
    trs = head + "".join(
        "<hp:tr>"
        + "".join(f"<hp:tc><hp:cellAddr/>{sub_list(hp(c))}</hp:tc>" for c in row)
        + "</hp:tr>"
        for row in rows
    )
    return f"<hp:tbl>{trs}</hp:tbl>"


def section(*paragraphs: str, doctype: str = "") -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>{doctype}'
        f'<hs:sec xmlns:hs="{HS}" xmlns:hp="{HP}">{"".join(paragraphs)}</hs:sec>'
    )


def write_hwpx(
    path: Path,
    sections: list[str],
    extra: dict[str, bytes] | None = None,
    head: str = f'<hh:head xmlns:hh="{HH}"/>',
) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/hwp+zip", zipfile.ZIP_STORED)
        archive.writestr("Contents/header.xml", head)
        for i, xml in enumerate(sections):
            archive.writestr(f"Contents/section{i}.xml", xml)
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return path
