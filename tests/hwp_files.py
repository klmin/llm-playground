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

from playground.rag.hwp import CTRL_HEADER, LIST_HEADER, PARA_HEADER, PARA_TEXT, TABLE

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


def para(level: int, text: str, *children: bytes) -> bytes:
    """문단 하나. children은 이 문단에 딸린 개체(깊이 level + 1)"""
    body = record(PARA_TEXT, level + 1, (text + "\r").encode("utf-16-le"))
    return record(PARA_HEADER, level, b"\x00" * 22) + body + b"".join(children)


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
) -> Path:
    """finish=zlib.Z_SYNC_FLUSH면 끝 표시 없이 끊긴 압축 스트림을 만든다"""
    header = b"HWP Document File".ljust(32, b"\x00")
    header += struct.pack("<II", 0x05000300, flags | (1 if compressed else 0))

    def deflate(data: bytes) -> bytes:
        packer = zlib.compressobj(wbits=-15)
        return packer.compress(data) + packer.flush(finish)

    def pad(data: bytes) -> bytes:
        # 압축하지 않은 본문은 4096바이트까지 빈 레코드(머리 4바이트, 크기 0)로 채운다
        return data + b"\x00" * (-(-max(4096 - len(data), 0) // 4) * 4)

    bodies = [deflate(s) if compressed else pad(s) for s in sections]
    streams = [("FileHeader", header)] + [(f"Section{i}", b) for i, b in enumerate(bodies)]
    path.write_bytes(_compound_file(streams))
    return path


def _compound_file(streams: list[tuple[str, bytes]]) -> bytes:
    """Root ─ FileHeader, BodyText ─ Section0, Section1, ... (첫 스트림만 Root 바로 아래)"""
    # 디렉터리: 0 Root, 1 FileHeader, 2 BodyText, 3.. Section
    count = 3 + len(streams) - 1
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

    sections = streams[1:]
    entries = [
        entry("Root Entry", 5, child=1),
        entry("FileHeader", 2, right=2, start=starts[0][0], size=starts[0][1]),
        entry("BodyText", 1, child=3 if sections else NONE, start=0),
    ]
    for i, (name, _) in enumerate(sections):
        start, size = starts[i + 1]
        right = 4 + i if i + 1 < len(sections) else NONE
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


def hp(text: str, *objects: str) -> str:
    """문단 하나. objects는 같은 run에 들어가는 개체 XML (표, 머리말 등)"""
    return f'<hp:p><hp:run><hp:t>{text}</hp:t>{"".join(objects)}</hp:run></hp:p>'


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


def write_hwpx(path: Path, sections: list[str], extra: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/hwp+zip", zipfile.ZIP_STORED)
        archive.writestr("Contents/header.xml", "<hh:head/>")
        for i, xml in enumerate(sections):
            archive.writestr(f"Contents/section{i}.xml", xml)
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return path
