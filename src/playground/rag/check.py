"""문서를 색인하기 전에 글이 제대로 뽑히는지 점검한다. 색인·모델·네트워크를 쓰지 않는다
(--ocr를 줄 때만 OCR 모델을 쓴다).

    uv run rag-check ~/규정                  # 폴더나 파일. 의심스러운 곳의 수와 쪽
    uv run rag-check ~/규정 --show           # 의심스러운 곳의 글도 보기
    uv run rag-check ~/규정 --text 뽑은글    # 색인할 글을 파일로 저장해 눈으로 보기
    uv run rag-check ~/규정 --ocr 100        # 스캔한 PDF도 읽어 보기 (모델이 없으면 내려받는다)

1. 신호: 정답 없이 글만 보고 의심스러운 곳을 찾는다 (find_spots). 짐작이라 맞는 글도 걸릴 수 있고
   걸리지 않았다고 다 맞는 것도 아니다
2. 원본 대조: 같은 폴더에 이름이 같은 원본(보고서.docx)과 PDF(보고서.pdf)가 있으면 원본의 띄어쓰기를
   정답으로 PDF에서 틀린 곳을 센다 (compare). Word·한글에서 PDF로 저장해 짝을 만들면 된다

업무 문서를 점검하므로 --show 없이는 문서의 글을 출력하지 않는다. 마지막 요약에는 파일 이름도 없어
다른 사람에게 그대로 보낼 수 있다.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from playground.rag.chunking import Page
from playground.rag.isolated import read
from playground.rag.readers import FEW_CHARS, Limits, Unreadable, line_key, supported

ORIGINALS = (".docx", ".hwpx", ".hwp", ".md", ".txt")  # PDF의 짝으로 볼 형식, 앞의 것 먼저
# 요약에 그대로 적을 다른 형식. "2024.인사평가"처럼 확장자가 이름의 일부일 수 있어 아는 것만 적는다
OTHERS = frozenset(
    ".doc .rtf .odt .ppt .pptx .xls .xlsx .csv .show .cell .html .xml .json .zip .png .jpg .jpeg"
    " .gif .tif .tiff".split()
)
SAMPLES = 5  # --show에서 종류마다 보일 곳
AROUND = 12  # 의심스러운 곳 앞뒤로 보일 글자 수


@dataclass(frozen=True)
class Spot:
    kind: str
    page: int | None = None
    excerpt: str = ""


@dataclass
class Report:
    path: Path
    seconds: float = 0
    pages: list[Page] = field(default_factory=list)
    spots: list[Spot] = field(default_factory=list)
    unreadable: str = ""
    comparison: Comparison | None = None


# 신호: 쪽 글에서 찾는 정규식. 문턱은 연습용 문서(가장 긴 한글 덩어리가 8자)와 업무 문서의 긴
# 합성어("개인정보보호책임자지정")가 걸리지 않게 정했다

PATTERNS = {
    "띄어쓰기가 빠진 듯": re.compile(r"[가-힣]{15,}"),
    "글자마다 띄어진 듯": re.compile(r"(?<!\S)[가-힣](?: [가-힣]){4,}(?!\S)"),  # "이 중 한 번"은 넷
    # 홀로 줄을 시작할 수 없는 조사·어미가 한글 뒤의 줄 앞에 있다
    "낱말 가운데서 끊긴 줄": re.compile(
        r"(?<=[가-힣])\n(?:을|를|은|는|의|에|와|과|로|으로|에서|에게|다|니다|습니다)(?=[\s.,)]|$)"
    ),
    # 글꼴에 글자 정보가 없다: 대체 문자, 글꼴이 멋대로 쓰는 영역(글머리표일 때도 있다), 제어 문자
    "알 수 없는 글자": re.compile(r"[\ufffd\ue000-\uf8ff\x00-\x08\x0e-\x1f]+"),
    # 눈에는 같지만 "가"와 다른 글자라 검색에 걸리지 않는다
    "자모로 풀린 한글": re.compile(r"[\u1100-\u11ff]+"),
}
# "다."로 시작하는 줄은 끊긴 낱말일 수도, "가. 나. 다." 목록일 수도 있다. "나." 줄이 있으면 목록이다
LISTED = re.compile(r"^\s*나\.", re.MULTILINE)
REPEATED = 0.5  # 이만큼의 쪽에 같은 줄이 있으면 머리글·바닥글이 남은 듯


def find_spots(pages: list[Page], suffix: str) -> list[Spot]:
    """뽑은 글에서 의심스러운 곳"""
    listed = any(LISTED.search(page.text) for page in pages)
    spots = [
        Spot(kind, page.number, _excerpt(page.text, found.start(), found.end()))
        for kind, pattern in PATTERNS.items()
        for page in pages
        for found in pattern.finditer(page.text)
        if not (listed and page.text.startswith("\n다.", found.start()))
    ]
    if not any(page.text.strip() for page in pages):
        return [*spots, Spot("글이 없음")]
    if suffix != ".txt" and not pages[0].text.startswith("# "):
        start = _excerpt(pages[0].text.lstrip(), 0, AROUND)
        spots.append(Spot("제목을 알아보지 못함", excerpt=start))
    return spots + _sparse(pages) + _repeated(pages)


def _sparse(pages: list[Page]) -> list[Spot]:
    """글이 거의 없는 쪽. 글이 하나도 없는 쪽은 pages에 없어 번호가 빈다. 마지막 글 뒤의 빈 쪽은
    알 수 없다"""
    chars = {page.number: len("".join(page.text.split())) for page in pages if page.number}
    return [
        Spot("글이 거의 없는 쪽", number)
        for number in range(1, max(chars, default=0) + 1)
        if chars.get(number, 0) < FEW_CHARS
    ]


def _repeated(pages: list[Page]) -> list[Spot]:
    if len(pages) < 3:
        return []
    first: dict[str, tuple[int | None, str]] = {}
    count: Counter[str] = Counter()
    for page in pages:
        lines = {line_key(line): line for line in page.text.splitlines() if line.strip()}
        count.update(lines.keys())
        for key, line in lines.items():
            first.setdefault(key, (page.number, line))
    return [
        Spot("되풀이되는 줄이 남은 듯", first[key][0], _printable(first[key][1]))
        for key, n in count.items()
        if n >= len(pages) * REPEATED
    ]


def _excerpt(text: str, start: int, end: int) -> str:
    return _printable(text[max(start - AROUND, 0) : end + AROUND])


def _printable(text: str) -> str:
    """한 줄로 보이게. 문서에 든 제어 문자가 터미널을 바꾸지 못하게 한다"""
    return "".join(c if c.isprintable() else "\ufffd" for c in text.replace("\n", "⏎"))


# 원본 대조

WINDOW = 4  # 띄어쓰기 자리의 앞뒤로 이만큼의 글자가 같으면 원본과 PDF의 같은 자리로 본다
FOUND_ENOUGH = 0.8  # 원본의 자리를 이보다 못 찾으면 글이 빠졌거나 짝이 아닌 문서다

# (원본의 사이, PDF의 사이) → 틀린 종류. 낱말 사이에서 줄이 바뀌는 것(" " → "\n")은 정상이다
MISTAKES = {
    (" ", ""): "빠진 띄어쓰기",
    ("", " "): "없던 띄어쓰기",
    ("", "\n"): "낱말 가운데 줄바꿈",
    ("\n", ""): "붙은 문단",
}


@dataclass(frozen=True)
class Comparison:
    original: Path
    places: int  # 원본에서 맞춰 볼 자리
    found: int  # 그중 PDF에서 찾은 자리
    spaces: int  # 찾은 자리 중 원본에서 띄운 곳
    mistakes: list[Spot]


def compare(original: Path, truth: str, extracted: str) -> Comparison:
    """원본의 글자 사이마다 앞뒤 글자가 같은 자리를 PDF의 글에서 찾아 사이(붙음·공백·줄바꿈)를
    견준다. 앞뒤 글자가 여러 번 나오는 자리는 어느 것인지 몰라 뺀다. 글 전체를 맞추지 않으므로
    표나 글상자의 차례가 달라도 되고, 긴 문서도 느려지지 않는다"""
    ours, theirs = _gaps(truth), _gaps(extracted)
    pairs = [(place, ours[place], theirs[place]) for place in ours.keys() & theirs.keys()]
    mistakes = [
        Spot(MISTAKES[a, b], excerpt=_printable(f"{place[:WINDOW]}[{b}]{place[WINDOW:]}"))
        for place, a, b in sorted(pairs)
        if (a, b) in MISTAKES
    ]
    return Comparison(original, len(ours), len(pairs), sum(a == " " for _, a, _ in pairs), mistakes)


def _gaps(text: str) -> dict[str, str]:
    """앞뒤 WINDOW글자(공백 제외) → 그 사이: 붙음 "", 공백 " ", 줄바꿈 "\\n". 한 번만 나온 것만"""
    chars: list[str] = []
    before: list[str] = []  # 글자마다 그 앞의 사이
    gap = ""
    for part in re.findall(r"\s+|\S", text):
        if part.isspace():
            gap = "\n" if "\n" in part else " "
        else:
            chars.append(part)
            before.append(gap)
            gap = ""
    squashed = "".join(chars)
    places = [squashed[i - WINDOW : i + WINDOW] for i in range(WINDOW, len(chars) - WINDOW + 1)]
    count = Counter(places)
    return {p: before[i] for i, p in enumerate(places, start=WINDOW) if count[p] == 1}


def check(path: Path, ocr: int = 0) -> Report:
    """ocr: OCR할 쪽의 상한. 색인할 때 쓰는 INGEST_MAX_OCR_PAGES는 따르지 않는다: 점검은 켜 달라고
    할 때만 모델을 읽거나 내려받는다"""
    start = time.monotonic()
    report = Report(path)
    try:
        report.pages = read(path, replace(Limits.from_env(), max_ocr_pages=ocr))
        report.spots = find_spots(report.pages, path.suffix.lower())
    except (Unreadable, OSError) as e:
        report.unreadable = str(e) or type(e).__name__
    report.seconds = time.monotonic() - start
    return report


def check_all(paths: list[Path], ocr: int = 0) -> Iterator[Report]:
    """파일마다 점검하고, 짝이 있는 PDF는 원본과 대조한다. 폴더가 커도 바로 보이고 글을 다 들고 있지
    않게 하나씩 낸다 (짝의 원본은 다시 읽는다)"""
    twins: dict[Path, list[Path]] = defaultdict(list)
    for path in paths:
        twins[path.with_suffix("")].append(path)
    for path in paths:
        report = check(path, ocr)
        original = find_original(path, twins[path.with_suffix("")])
        if original and report.pages and (truth := check(original).pages):
            report.comparison = compare(original, _joined(truth), _joined(report.pages))
        yield report


def find_original(path: Path, paths: Iterable[Path]) -> Path | None:
    """PDF와 같은 폴더에 있는 이름이 같은 원본"""
    if path.suffix.lower() != ".pdf":
        return None
    twins = {p.suffix.lower(): p for p in paths if p.with_suffix("") == path.with_suffix("")}
    return next((twins[suffix] for suffix in ORIGINALS if suffix in twins), None)


def _joined(pages: list[Page]) -> str:
    return "\n".join(page.text for page in pages)


# 출력


def describe(report: Report, show: bool) -> str:
    """파일 하나의 결과. show가 아니면 문서의 글은 넣지 않는다"""
    if report.unreadable:
        return f"{report.path}\n  ✗ 읽지 못함: {report.unreadable}"
    paged = f"{len(report.pages)}쪽 " if report.pages and report.pages[0].number else ""
    chars = sum(len(page.text) for page in report.pages)
    lines = [f"{report.path}  {paged}{chars:,}자 {report.seconds:.1f}초"]
    for kind, spots in _by_kind(report.spots).items():
        numbers = sorted({spot.page for spot in spots if spot.page})
        where = f" (p.{_ranges(numbers)})" if numbers else ""
        lines.append(f"  ! {kind}: {len(spots)}곳{where}")
        lines += _samples(spots) if show else []
    if comparison := report.comparison:
        lines.append(f"  = {comparison.original.name}과 대조: {_score([comparison])}")
        for kind, spots in _by_kind(comparison.mistakes).items():
            lines.append(f"    {kind}: {len(spots)}곳")
            lines += _samples(spots) if show else []
    return "\n".join(lines)


def summarize(reports: list[Report], skipped: Counter[str]) -> str:
    """파일 이름과 문서의 글이 없는 요약"""
    lines = ["요약 (파일 이름과 문서의 글은 들어 있지 않다)"]
    by_suffix: dict[str, list[Report]] = defaultdict(list)
    for report in reports:
        by_suffix[report.path.suffix.lower()].append(report)
    for suffix, group in sorted(by_suffix.items()):
        failed = sum(bool(r.unreadable) for r in group)
        lines.append(f"  {suffix}: {len(group)}개" + (f", 읽지 못함 {failed}개" if failed else ""))
        files: Counter[str] = Counter()
        for report in group:
            files.update({spot.kind for spot in report.spots})
        spots = Counter(spot.kind for report in group for spot in report.spots)
        lines += [f"    {kind}: {files[kind]}개 파일, {n}곳" for kind, n in spots.most_common()]
    if comparisons := [r.comparison for r in reports if r.comparison]:
        lines.append(f"  원본 대조: {len(comparisons)}쌍, {_score(comparisons)}")
        mistakes = Counter(spot.kind for c in comparisons for spot in c.mistakes)
        lines += [f"    {kind}: {mistakes[kind]}곳" for kind in MISTAKES.values()]
    if skipped:
        kinds = ", ".join(f"{suffix} {n}개" for suffix, n in skipped.most_common())
        lines.append(f"  색인하지 않는 형식: {kinds}")
    return "\n".join(lines)


def _score(comparisons: list[Comparison]) -> str:
    places, found = sum(c.places for c in comparisons), sum(c.found for c in comparisons)
    ratio = found / places if places else 0
    doubt = " (글이 빠졌거나 서로 다른 문서)" if ratio < FOUND_ENOUGH else ""
    spaces = sum(c.spaces for c in comparisons)
    return f"글자 사이 {places:,}곳 중 {ratio:.0%}를 찾음{doubt}, 그중 띄어쓰기 {spaces:,}곳"


def _by_kind(spots: list[Spot]) -> dict[str, list[Spot]]:
    groups: dict[str, list[Spot]] = defaultdict(list)
    for spot in spots:
        groups[spot.kind].append(spot)
    return groups


def _samples(spots: list[Spot]) -> list[str]:
    shown = [spot for spot in spots if spot.excerpt][:SAMPLES]
    return [f"      {f'p.{s.page} ' if s.page else ''}{s.excerpt}" for s in shown]


def _ranges(numbers: list[int]) -> str:
    """[1, 2, 3, 7] → "1-3, 7" """
    parts: list[list[int]] = []
    for n in numbers:
        if parts and n == parts[-1][-1] + 1:
            parts[-1].append(n)
        else:
            parts.append([n])
    return ", ".join(f"{p[0]}-{p[-1]}" if len(p) > 1 else str(p[0]) for p in parts)


def save_text(report: Report, path: Path) -> None:
    """색인할 글을 쪽마다 나눠 저장한다"""
    parts = [f"--- p.{p.number} ---\n{p.text}" if p.number else p.text for p in report.pages]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("\n\n".join(parts).encode("utf-8", "replace"))


def collect(paths: Iterable[Path]) -> tuple[list[Path], Counter[str]]:
    """점검할 파일과, 색인하지 않는 형식(OTHERS, "그 밖")의 수. 숨은 파일은 세지 않는다"""
    found = dict.fromkeys(  # 차례를 지키며 겹친 것을 뺀다
        file
        for path in paths
        for file in (sorted(path.rglob("*")) if path.is_dir() else [path])
        if file.is_file()
    )
    suffixes = (f.suffix.lower() for f in found if not supported(f) and not f.name.startswith("."))
    skipped = Counter(suffix if suffix in OTHERS else "그 밖" for suffix in suffixes)
    return [file for file in found if supported(file)], skipped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="폴더나 파일")
    parser.add_argument("--show", action="store_true", help="의심스러운 곳의 글도 보인다")
    parser.add_argument("--text", type=Path, metavar="폴더", help="색인할 글을 이 폴더에 저장한다")
    parser.add_argument("--ocr", type=int, default=0, metavar="쪽수", help="스캔한 쪽도 읽는다")
    args = parser.parse_args(argv)
    for path in args.paths:
        if not path.exists():
            parser.error(f"없는 경로입니다: {path}")
        if args.text and args.text.resolve().is_relative_to(path.resolve()):
            parser.error("--text는 점검할 폴더 밖이어야 합니다 (저장한 글이 문서로 색인된다)")
    files, skipped = collect(args.paths)
    reports = []
    for n, report in enumerate(check_all(files, args.ocr), start=1):
        print(describe(report, args.show), flush=True)
        if args.text and report.pages:  # 폴더가 달라 이름이 같은 파일도 있어 번호를 붙인다
            save_text(report, args.text / f"{n:03}-{report.path.name}.txt")
        report.pages = []  # 요약에는 필요 없다
        reports.append(report)
    print(f"\n{summarize(reports, skipped)}")


if __name__ == "__main__":
    main()
