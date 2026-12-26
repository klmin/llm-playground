"""파일을 색인할 글로 읽는다. 형식마다 읽는 함수 하나를 READERS에 둔다.

    .md .txt   그대로 (UTF-8)
    .pdf       쪽마다 글자 자리로 줄과 띄어쓰기를 살린다 (rag/pdf.py, pdfminer.six). 쪽 번호를
               청크에 남겨 "문서 p.3"으로 인용한다. 쪽마다 되풀이되는 머리글·바닥글은 처음
               한 번만 남긴다 (_strip_running). 스캔해서 글자가 없는 쪽은 OCR을 켰을 때 그림에서
               읽는다 (rag/ocr.py)
    .docx      본문 순서대로 문단과 표를 읽는다 (python-docx). 제목 스타일은 "# 제목"으로 바꿔
               참조 따라가기(references.doc_title)가 문서 이름을 알아보게 한다
    .hwp .hwpx 한글 문서. 본문 순서대로 문단과 표를 읽는다 (rag/hwp.py, olefile·lxml)

읽을 수 없는 파일(깨짐, 암호, 글자 층이 없는 스캔 PDF)은 Unreadable을 낸다. 색인은 그 파일만
건너뛰고 이유를 남긴다. 파일은 사용자가 올린 것이라 어떤 모양이든 올 수 있으므로, 파서가 내는
예외는 형식을 가리지 않고 Unreadable로 바꾼다.

올린 파일 하나가 작업자의 메모리·시간·임베딩 비용을 다 쓰지 못하게 상한(Limits)을 둔다.
넘으면 Unreadable로 그 파일만 건너뛴다. 환경 변수로 바꾼다
    INGEST_MAX_MB=50  INGEST_MAX_PAGES=1000  INGEST_MAX_UNZIPPED_MB=200  INGEST_MAX_CHARS=2000000
    INGEST_MAX_SECONDS=60  INGEST_MAX_OCR_PAGES=0
- 파일 크기: 읽기 전에 본다 (모든 형식)
- 쪽 수: PDF를 열고 글을 뽑기 전에 본다. 수천 쪽 PDF는 쪽마다 파싱하느라 오래 걸린다
- 풀었을 때 크기: DOCX·HWPX는 zip이라 작은 파일이 풀면 수 GB가 될 수 있다(압축 폭탄). 열기 전에
  zip 목록의 크기 합을 본다. zipfile은 목록에 적힌 크기보다 많이 풀지 않으므로 목록을 믿어도 된다.
  HWP는 본문 스트림을 풀면서 세다가 넘으면 멈추고, PDF는 스트림을 풀기 전에 재서 더한다
- 뽑은 글자 수: 쪽 수가 적어도 글이 아주 많으면 청크·임베딩 비용이 커진다. 다 읽은 뒤에
  세면 메모리는 이미 쓴 뒤라, 읽으면서 센다: 텍스트는 상한 + 1자까지만 읽고, PDF는 글자마다,
  DOCX·HWP는 문단·표 행마다 세다가 넘으면 멈춘다
- OCR할 쪽 수: 쪽마다 1초쯤 걸린다. 0이면 OCR을 하지 않는다
- 이미 파서가 막는 것: python-docx는 XML 엔티티를 펼치지 않는다(billion laughs).
- 걸리는 시간: 여기서는 보지 않는다. 색인은 rag/isolated.py로 읽어 다른 프로세스에서 파싱하고,
  상한을 넘으면 그 프로세스를 끝낸다. OCR은 쪽마다 시간을 다시 잰다 (progress)

새 형식은 (Path, Limits) → list[Page] 함수를 만들어 READERS에 넣으면 ingest와 증분 색인이
함께 읽는다.
"""

from __future__ import annotations

import logging
import os
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING

from playground.rag.chunking import Page

if TYPE_CHECKING:
    from playground.rag.pdf import Line

log = logging.getLogger(__name__)

MB = 1024 * 1024


@dataclass(frozen=True)
class Limits:
    """파일 하나에 허락하는 크기. 넘으면 Unreadable"""

    max_bytes: int = 50 * MB
    max_pages: int = 1_000  # PDF
    max_unzipped: int = 200 * MB  # DOCX·HWPX(zip), HWP 본문, PDF 스트림을 풀었을 때
    max_chars: int = 2_000_000  # 뽑은 글 (청크 400자로 약 5천 개)
    max_ocr_pages: int = 0  # 그림에서 글자를 읽을 쪽. 0이면 OCR을 하지 않는다
    max_seconds: float = 60  # 파싱 (rag/isolated.py). 1000쪽이나 200만 자 PDF가 20초 안쪽이다

    @classmethod
    def from_env(cls) -> Limits:
        def number(name: str, default: float, unit: int = 1) -> float:
            raw = os.getenv(name)
            return float(raw) * unit if raw else default

        return cls(
            max_bytes=int(number("INGEST_MAX_MB", cls.max_bytes, MB)),
            max_pages=int(number("INGEST_MAX_PAGES", cls.max_pages)),
            max_unzipped=int(number("INGEST_MAX_UNZIPPED_MB", cls.max_unzipped, MB)),
            max_chars=int(number("INGEST_MAX_CHARS", cls.max_chars)),
            max_ocr_pages=int(number("INGEST_MAX_OCR_PAGES", cls.max_ocr_pages)),
            max_seconds=number("INGEST_MAX_SECONDS", cls.max_seconds),
        )


Reader = Callable[[Path, Limits], list[Page]]


class Unreadable(Exception):
    """색인할 글을 뽑을 수 없는 파일. 메시지는 사람이 읽을 이유"""


class OcrUnavailable(RuntimeError):
    """OCR 패키지나 모델이 없다. 파일 탓이 아니므로 Unreadable이 아니다: Unreadable이면 켠 설정이
    잘못됐을 때 스캔한 문서가 모두 색인에서 빠진다"""


def progress() -> None:
    """오래 걸리는 일(OCR)이 한 단계 나아갈 때마다 부른다. isolated의 자식이 바꿔 끼워 시간을 다시
    잰다"""


def read(path: Path, limits: Limits | None = None) -> list[Page]:
    """path를 형식에 맞게 읽는다. 모르는 형식이면 ValueError, 읽을 수 없거나 상한을 넘으면
    Unreadable. limits를 주지 않으면 환경 변수(Limits.from_env)"""
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"색인하지 않는 형식입니다: {path.name}")
    limits = limits or Limits.from_env()
    try:
        _check("파일이 너무 큽니다", path.stat().st_size, limits.max_bytes, _mb)
        pages = reader(path, limits)
        _check_chars(sum(len(p.text) for p in pages), limits)
        return pages
    except (Unreadable, OcrUnavailable, FileNotFoundError, IsADirectoryError):
        raise  # 파일이 없을 때는 부르는 쪽이 지운 파일로 다룬다
    except Exception as e:  # 깨진 파일은 파서마다 다른 예외를 낸다
        raise Unreadable(f"{type(e).__name__}: {e}") from e


def supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in READERS


def needs_parser(path: Path) -> bool:
    """파서로 푸는 형식인지. 그대로 읽는 형식은 오래 걸리거나 죽을 일이 없다"""
    return READERS.get(path.suffix.lower(), _text) is not _text


def _check(reason: str, value: int, limit: int, show: Callable[[int], str] = str) -> None:
    if value > limit:
        raise Unreadable(f"{reason} ({show(value)}, 상한 {show(limit)})")


def _check_chars(count: int, limits: Limits) -> None:
    # 넘는 순간 멈추므로 count는 전체 길이가 아니다. 상한만 알린다
    if count > limits.max_chars:
        raise Unreadable(f"뽑은 글이 너무 깁니다 (상한 {limits.max_chars:,}자)")


def _mb(size: int) -> str:
    return f"{size / MB:.1f}MB"


def _text(path: Path, limits: Limits) -> list[Page]:
    with path.open(encoding="utf-8") as f:
        text = f.read(limits.max_chars + 1)  # 넘는지만 알면 되므로 그 이상은 읽지 않는다
    _check_chars(len(text), limits)
    return [Page(text)]


def _pdf(path: Path, limits: Limits) -> list[Page]:
    from playground.rag import pdf

    try:
        document = pdf.Pdf(path, limits.max_unzipped)
        _check("쪽이 너무 많습니다", len(document), limits.max_pages, lambda n: f"{n:,}쪽")
        # 글자마다 세므로 넘으면 남은 글자·쪽은 읽지 않는다
        drawn = list(document.pages(lambda count: _check_chars(count, limits)))
    except pdf.Locked as e:
        raise Unreadable("암호가 걸린 PDF입니다") from e
    except pdf.TooLarge as e:
        limit = _mb(limits.max_unzipped)
        reason = f"풀었을 때 너무 큽니다 (압축 폭탄일 수 있습니다, 상한 {limit})"
        raise Unreadable(reason) from e
    joins = pdf.marks_spaces(drawn)
    scanned = _read_scans(path, drawn, limits)
    # 쪽마다 (줄, 줄 뒤에 올 글)
    # OCR은 줄 끝에 공백이 있었는지 모르므로 낱말 가운데서 바뀐 줄을 잇지 않는다
    drawn = [
        list(zip(lines, pdf.breaks(lines, joins and i not in scanned), strict=True))
        for i, lines in enumerate(drawn)
    ]
    pages = [
        Page("".join(line.text + end for line, end in lines).strip(), n)
        for n, lines in enumerate(drawn, start=1)
        if lines
    ]
    if not pages:
        if limits.max_ocr_pages:
            raise Unreadable("글자 층이 없고 OCR로도 글자를 찾지 못했습니다")
        raise Unreadable("글자 층이 없습니다 (스캔한 PDF면 OCR을 켭니다: INGEST_MAX_OCR_PAGES)")
    edges = {n: _edges(lines) for n, lines in enumerate(drawn, start=1)}
    running = _running(pages, edges)
    pages = _strip_running(pages, running, edges)
    # 머리글은 첫 쪽에 한 번 남지만 제목은 아니다 (머리글이 제목보다 크게 찍힌 문서도 있다)
    runs = _hide_running(drawn[0], running)
    if pages and pages[0].number == 1 and (title := find_title(runs)):
        pages[0] = Page(mark_title(pages[0].text, title), 1)
    return pages


FEW_CHARS = 20  # 쪽의 글자가 이보다 적으면 그림이나 스캔한 쪽일 수 있다


def _read_scans(path: Path, drawn: list[list[Line]], limits: Limits) -> set[int]:
    """글자가 거의 없는 쪽을 그림에서 읽어 바꾸고, 바꾼 쪽들을 돌려준다. 스캔한 쪽에도 문서
    시스템이 찍은 쪽 번호나 "대외비"가 글자로 있을 수 있다. 원래 글자가 정확하므로 OCR이 훨씬 많이
    읽었을 때만 바꾼다 (글이 정말 적은 표지는 그대로 둔다)"""

    def chars(lines: list[Line]) -> int:
        return sum(len(_squash(line.text)) for line in lines)

    scans = [i for i, lines in enumerate(drawn) if chars(lines) < FEW_CHARS]
    if not scans or not limits.max_ocr_pages:
        return set()
    if len(scans) < len(drawn) and len(scans) > limits.max_ocr_pages:
        # 글자가 있는 쪽은 OCR을 켜지 않았을 때처럼 읽는다
        log.warning("%s: OCR할 쪽이 많아(%d쪽) 글자가 있는 쪽만 읽습니다", path.name, len(scans))
        return set()
    _check("OCR할 쪽이 너무 많습니다", len(scans), limits.max_ocr_pages, lambda n: f"{n:,}쪽")
    from playground.rag import ocr

    replaced = set()
    total = sum(len(line.text) for lines in drawn for line in lines)
    progress()
    for i, lines in zip(scans, ocr.pages(path, scans), strict=True):
        if chars(lines) > 2 * chars(drawn[i]):
            total += sum(len(line.text) for line in lines) - sum(len(ln.text) for ln in drawn[i])
            _check_chars(total, limits)  # 넘으면 남은 쪽은 읽지 않는다
            drawn[i] = lines
            replaced.add(i)
        progress()
    return replaced


def _hide_running(lines: list[tuple[Line, str]], running: set[str]) -> list[Run]:
    """첫 쪽의 (줄, 줄 뒤에 올 글)에서 위·아래 가장자리 줄(EDGE_LINES줄씩) 중 머리글·바닥글 줄과
    같은 것을 크기 0으로 바꿔 제목·본문 크기 후보에서 뺀다(글로는 남아 제목 자리를 셀 때
    들어간다). 머리글로 시작하는 제목("회사" / "회사 규정"), 머리글과 같은 글이라도 가장자리가
    아닌 자리의 제목은 남는다"""
    edge = _edge_heights(lines)

    def hidden(line: Line) -> bool:
        return line.height in edge and line_key(line.text) in running

    return [Run(line.text + end, 0 if hidden(line) else line.size) for line, end in lines]


# 제목 알아보기: 글자 크기가 본문보다 확실히 큰 앞쪽 글을 제목으로 보고 첫 줄을 "# 제목"으로
# 바꾼다. 참조 따라가기(references.doc_title)가 문서 이름을 알아보는 방법이 이것뿐이라,
# 제목 스타일이 있는 DOCX·md와 달리 PDF·한글 문서는 글자 크기로 찾는다

TITLE_SCALE = 1.2  # 본문 크기의 이 배 이상이어야 제목
TITLE_MAX_CHARS = 100  # 이보다 길면 제목이 아니라 큰 글씨 본문
TITLE_SEARCH_LINES = 8  # 제목을 찾을 앞쪽 줄 수 (머리글 아래에 있을 수 있다)


@dataclass(frozen=True)
class Title:
    """알아본 제목. offset은 제목 앞 글의 글자 수(공백 제외)로, 글에서 제목 줄을 이 자리에서만
    찾는다 (앞쪽 본문·글상자에 같은 글이 있어도 그 줄을 제목으로 바꾸지 않게)"""

    text: str
    offset: int = 0


@dataclass(frozen=True)
class Run:
    """글자 크기가 같은 글 조각 (PDF는 줄, 한글 문서는 문단)"""

    text: str
    size: float


def find_title(runs: list[Run], sep: str = "") -> Title | None:
    """가장 큰 글자가 본문(글자 수가 가장 많은 크기)의 TITLE_SCALE배 이상이면, 그 크기로 처음
    이어진 조각들. 아니면 None. 크기가 0인 조각(크기를 모름, 머리글)은 크기 후보에서 빼지만
    글에는 있으므로 제목 앞의 같은 글로는 센다"""
    shown = [r for r in runs if r.text.strip()]
    sized = [r for r in shown if r.size > 0]
    if not sized:
        return None
    weight: Counter[float] = Counter()
    for r in sized:
        weight[r.size] += len(r.text)
    body = max(weight, key=lambda size: (weight[size], -size))
    top = max(weight)
    if top < body * TITLE_SCALE:
        return None
    start = next(i for i, r in enumerate(shown) if r.size == top)
    parts = takewhile(lambda r: r.size == top, shown[start:])
    title = " ".join(sep.join(r.text for r in parts).split())
    if len(title) > TITLE_MAX_CHARS:
        return None
    return Title(title, sum(len(_squash(r.text)) for r in shown[:start]))


def mark_title(text: str, title: Title) -> str:
    """앞쪽 줄에서 제목을 이루는 줄들(공백을 빼고 비교)을 찾아 빼고 맨 앞에 "# 제목"을 둔다.
    제목 조각은 글을 낸 순서대로 모은 것이라, 앞 글의 글자 수(title.offset)가 같은 자리에서
    시작하는 줄들만 제목 줄이다. 못 찾으면 그대로 (엉뚱한 글에 제목을 붙이지 않는다)"""
    target = _squash(title.text)
    lines = text.splitlines()
    filled = [i for i, line in enumerate(lines) if line.strip()][:TITLE_SEARCH_LINES]
    seen = 0  # filled[n] 앞 글의 글자 수 (공백 제외)
    for n, start in enumerate(filled):
        if seen == title.offset:
            joined = ""
            for end in filled[n:]:
                joined += _squash(lines[end])
                if joined == target:
                    after = end + 1
                    # 가운데 줄을 빼면 앞뒤 빈 줄이 겹친다
                    if 0 < start and after < len(lines) and not lines[start - 1].strip():
                        after += not lines[after].strip()
                    rest = lines[:start] + lines[after:]
                    return f"# {title.text}\n" + "\n".join(rest).strip()
                if not target.startswith(joined):
                    break
        seen += len(_squash(lines[start]))
        if seen > title.offset:
            break
    return text


def _squash(text: str) -> str:
    return "".join(text.split())


EDGE_LINES = 2  # 쪽 위·아래에서 머리글·바닥글로 볼 줄 수
RUNNING_SHARE = 0.6  # 이만큼의 쪽 가장자리에 같은 줄이 나오면 머리글·바닥글


def _strip_running(pages: list[Page], running: set[str], edges: dict[int, set[int]]) -> list[Page]:
    """쪽마다 위·아래 가장자리에 되풀이되는 줄(머리글·바닥글·쪽 번호)을 처음 한 번만 남기고 뺀다.

    숫자를 #로 바꾸고 공백을 빼서 줄을 묶되, 숫자는 쪽마다 같거나 쪽 번호와 같은 간격으로
    늘어나야(쪽 번호) 되풀이로 본다. "대외비 - 3 -"는 머리글이고, 쪽마다 둘째 줄에 있는
    "기본급: 3000000원"·"기본급: 4000000원"은 서로 다른 본문이라 남는다.
    가장자리에서만 빼고 본문 가운데의 같은 줄은 남긴다. 처음 나온 것을 남기는 것은 쪽마다
    되풀이되는 표 머리 행(구분 | 금액)이라도 열 이름은 한 번 남게 하려는 것이다.
    running은 _running이 찾은 되풀이 줄, edges는 쪽 번호마다 가장자리 줄(_edges)"""
    if not running:
        return pages
    seen: set[str] = set()
    stripped = (
        Page(_strip_edges(p.text, edges[p.number or 0], running, seen), p.number) for p in pages
    )
    return [p for p in stripped if p.text]


def _running(pages: list[Page], edges: dict[int, set[int]]) -> set[str]:
    """쪽 가장자리에 RUNNING_SHARE 이상의 쪽에서 되풀이되는 줄들(line_key 꼴)"""
    found: dict[str, dict[int, tuple[int, ...]]] = defaultdict(dict)  # 줄 → 쪽 → 그 줄의 숫자
    for page in pages:
        lines = page.text.splitlines()
        for i in edges[page.number or 0]:
            found[line_key(lines[i])].setdefault(page.number or 0, _numbers(lines[i]))
    least = max(2, len(pages) * RUNNING_SHARE)
    return {key for key, at in found.items() if len(at) >= least and _paged(at)}


def _numbers(line: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", line))


def _paged(at: dict[int, tuple[int, ...]]) -> bool:
    """자리마다 숫자가 모든 쪽에서 같거나(전체 쪽 수, 연도), 쪽 번호와 차이가 같다(쪽 번호.
    표지가 있으면 1만큼 어긋날 수 있다)"""
    rows = list(at.items())
    return all(
        len({numbers[j] for _, numbers in rows}) == 1
        or len({numbers[j] - page for page, numbers in rows}) == 1
        for j in range(len(rows[0][1]))
    )


def line_key(line: str) -> str:
    """쪽마다 되풀이되는 줄인지 볼 때 쓰는 꼴: 공백을 빼고 숫자를 #으로"""
    return re.sub(r"\d+", "#", "".join(line.split()))


def _edges(lines: list[tuple[Line, str]]) -> set[int]:
    """(줄, 줄 뒤에 올 글)들을 이은 글에서 가장자리 줄의 번호: 글의 처음이나 끝이면서 쪽의 위나
    아래에 놓인 줄. 글의 끝만 보면 왼쪽 단보다 일찍 끝난 오른쪽 단의 본문이, 높이만 보면 첫 줄·끝
    줄에 나란한 표 칸이 모두 가장자리가 된다"""
    heights = _edge_heights(lines)
    rows: list[bool] = []  # 줄마다 쪽의 위나 아래에 놓였는지
    joined = False
    for line, end in lines:
        at_edge = line.height in heights
        if joined:
            rows[-1] = rows[-1] or at_edge
        else:
            rows.append(at_edge)
        joined = not end
    return {i for i in _ends(list(range(len(rows)))) if rows[i]}


def _edge_heights(lines: list[tuple[Line, str]]) -> set[float]:
    return set(_ends(sorted({line.height for line, _ in lines})))


def _ends[T](items: list[T]) -> list[T]:
    """위·아래 EDGE_LINES개 (짧은 쪽에서도 겹치지 않게)"""
    return items[:EDGE_LINES] + items[EDGE_LINES:][-EDGE_LINES:]


def _strip_edges(text: str, edges: set[int], running: set[str], seen: set[str]) -> str:
    lines = text.splitlines()
    drop = set()
    for i in sorted(edges):
        key = line_key(lines[i])
        if key in running:
            if key in seen:
                drop.add(i)
            seen.add(key)
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).strip()


class Blocks:
    """문단·표 행을 빈 줄로 이어 쪽 하나로 만든다. 글자 수 상한을 더할 때마다 본다
    (넘으면 남은 문단·표는 읽지 않는다).

    표 칸처럼 행을 다 모아야 블록이 되는 글은 hold로 미리 세어(held) 모으는 중에도 상한을 본다.
    다 모으면 release_to(모으기 전의 held)로 풀고 add한다"""

    def __init__(self, limits: Limits) -> None:
        self._limits = limits
        self._blocks: list[str] = []
        self._total = -2  # 첫 블록 앞에는 빈 줄이 없다
        self.held = 0

    def add(self, text: str) -> None:
        self._total += len(text) + 2  # 블록 사이의 빈 줄까지
        self.check()
        self._blocks.append(text)

    def hold(self, chars: int) -> None:
        self.held += chars
        self.check()

    def release_to(self, mark: int) -> None:
        self.held = mark

    @contextmanager
    def holding(self) -> Iterator[None]:
        """안에서 hold한 글을 나갈 때 푼다"""
        mark = self.held
        try:
            yield
        finally:
            self.release_to(mark)

    def check(self, extra: int = 0) -> None:
        _check_chars(max(self._total, 0) + self.held + extra, self._limits)

    def room(self) -> int:
        """상한까지 남은 글자 수. 블록 하나를 만들면서 이보다 길어지면 더 볼 필요가 없다"""
        return self._limits.max_chars - max(self._total, 0) - self.held

    def page(self) -> Page:
        return Page("\n\n".join(self._blocks))


def check_unzipped(archive: zipfile.ZipFile, limits: Limits) -> None:
    """zip을 열기 전에 목록의 크기 합을 본다. zipfile은 목록의 크기보다 많이 풀지 않는다"""
    unzipped = sum(info.file_size for info in archive.infolist())
    _check("풀었을 때 너무 큽니다 (압축 폭탄일 수 있습니다)", unzipped, limits.max_unzipped, _mb)


def _docx(path: Path, limits: Limits) -> list[Page]:
    from docx import Document
    from docx.table import Table

    with zipfile.ZipFile(path) as archive:
        check_unzipped(archive, limits)
    blocks = Blocks(limits)
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                blocks.add(" | ".join(_row_cells(row.cells)))
        elif text := block.text.strip():
            blocks.add(f"{_heading_mark(block.style.name if block.style else '')}{text}")
    return [blocks.page()]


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


def _hwp(path: Path, limits: Limits) -> list[Page]:
    from playground.rag.hwp import read_hwp

    return read_hwp(path, limits)


def _hwpx(path: Path, limits: Limits) -> list[Page]:
    from playground.rag.hwp import read_hwpx

    return read_hwpx(path, limits)


READERS: dict[str, Reader] = {
    ".md": _text,
    ".txt": _text,
    ".pdf": _pdf,
    ".docx": _docx,
    ".hwp": _hwp,
    ".hwpx": _hwpx,
}
