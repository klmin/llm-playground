"""파일을 색인할 글로 읽는다. 형식마다 읽는 함수 하나를 READERS에 둔다.

    .md .txt   그대로 (UTF-8)
    .pdf       쪽마다 글자 층을 뽑는다 (pypdf). 쪽 번호를 청크에 남겨 "문서 p.3"으로 인용한다
    .docx      본문 순서대로 문단과 표를 읽는다 (python-docx). 제목 스타일은 "# 제목"으로 바꿔
               참조 따라가기(references.doc_title)가 문서 이름을 알아보게 한다

읽을 수 없는 파일(깨짐, 암호, 글자 층이 없는 스캔 PDF)은 Unreadable을 낸다. 색인은 그 파일만
건너뛰고 이유를 남긴다. 파일은 사용자가 올린 것이라 어떤 모양이든 올 수 있으므로, 파서가 내는
예외는 형식을 가리지 않고 Unreadable로 바꾼다.

새 형식은 Path → list[Page] 함수를 만들어 READERS에 넣으면 ingest와 증분 색인이 함께 읽는다.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

from playground.rag.chunking import Page

Reader = Callable[[Path], list[Page]]

# 깨진 PDF마다 경고를 여러 줄 남긴다. 건너뛴 이유는 Unreadable로 한 번 알리므로 오류만 둔다
logging.getLogger("pypdf").setLevel(logging.ERROR)


class Unreadable(Exception):
    """색인할 글을 뽑을 수 없는 파일. 메시지는 사람이 읽을 이유"""


def read(path: Path) -> list[Page]:
    """path를 형식에 맞게 읽는다. 모르는 형식이면 ValueError, 읽을 수 없으면 Unreadable"""
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"색인하지 않는 형식입니다: {path.name}")
    try:
        return reader(path)
    except (Unreadable, FileNotFoundError, IsADirectoryError):
        raise  # 파일이 없을 때는 부르는 쪽이 지운 파일로 다룬다
    except Exception as e:  # 깨진 파일은 파서마다 다른 예외를 낸다
        raise Unreadable(f"{type(e).__name__}: {e}") from e


def supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in READERS


def _text(path: Path) -> list[Page]:
    return [Page(path.read_text(encoding="utf-8"))]


def _pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader

    pdf = PdfReader(path)
    # 보기 암호가 빈 문자열인 PDF(인쇄·복사만 막은 것)는 그대로 읽을 수 있다
    if pdf.is_encrypted and not pdf.decrypt(""):
        raise Unreadable("암호가 걸린 PDF입니다")
    pages = [Page(_tidy(p.extract_text() or ""), n) for n, p in enumerate(pdf.pages, start=1)]
    pages = [p for p in pages if p.text]
    if not pages:
        raise Unreadable("글자 층이 없습니다 (스캔한 PDF면 OCR이 필요합니다)")
    return pages


def _docx(path: Path) -> list[Page]:
    from docx import Document
    from docx.table import Table

    blocks: list[str] = []
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                blocks.append(" | ".join(_row_cells(row.cells)))
        elif text := block.text.strip():
            blocks.append(f"{_heading_mark(block.style.name if block.style else '')}{text}")
    return [Page("\n\n".join(blocks))]


def _row_cells(cells: list) -> list[str]:
    """한 행의 칸 글. 가로로 병합한 셀은 칸마다 같은 셀(XML 요소 하나)로 나오므로 한 번만 쓴다.
    글이 같아도 다른 셀이면(국내·해외 한도가 같은 값) 남기고, 빈 칸도 열 위치를 지키려고 남긴다"""
    return [c.text.strip() for i, c in enumerate(cells) if i == 0 or c._tc is not cells[i - 1]._tc]


def _heading_mark(style: str) -> str:
    """Word 제목 스타일("Title", "Heading 2")을 마크다운 제목 표시로"""
    if style == "Title":
        return "# "
    level = re.fullmatch(r"Heading (\d)", style)
    return "#" * int(level.group(1)) + " " if level else ""


def _tidy(text: str) -> str:
    """PDF 글자 층의 흔한 잡음 정리: 글꼴이 바뀌는 자리에 생기는 겹친 공백, 줄 끝 공백"""
    lines = (re.sub(r"[ \t ]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(lines).strip()


READERS: dict[str, Reader] = {".md": _text, ".txt": _text, ".pdf": _pdf, ".docx": _docx}
