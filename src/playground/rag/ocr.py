"""스캔한 PDF의 쪽을 그림으로 그려 글자로 읽는다 (PP-OCR ONNX 모델, onnxruntime).

켜기: INGEST_MAX_OCR_PAGES=100 (기본 0은 끔). uv sync --extra ocr가 필요하다. 모델은 처음 쓸 때
내려받아(약 15MB) 이 컴퓨터에서 돌린다. 문서는 밖으로 나가지 않는다.

1. 쪽을 그린다 (render)
2. 글이 있는 자리를 찾고, 글줄이 기운 만큼 쪽을 돌려 바로 세운다 (find_boxes, straighten)
3. 자리마다 글자와 그 가로 자리를 읽는다 (recognize). 옆으로 누웠거나 뒤집힌 쪽은 돌려 다시 읽는다
   (upright)
4. 단으로 나뉜 쪽은 단마다, 표는 선을 찾아 칸마다 모아 읽는다 (find_grid, reading_order)
5. 띄어쓰기는 그림에서 글자 사이의 빈 폭을 재서 정한다 (spaced). 모델은 글자는 잘 읽지만 한글
   띄어쓰기는 셋 중 하나밖에 내지 않는다

결과는 글자마다 자리가 있는 pdf.Glyph라, 줄·제목·머리글을 찾는 일은 글자 층이 있는 PDF와 같은
코드(pdf.to_lines, readers._pdf)가 한다.

못 하는 것: 단마다 서너 줄만 남은 쪽의 단 나누기, 손글씨
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations, groupby, pairwise
from pathlib import Path
from statistics import fmean, median
from typing import TYPE_CHECKING

from playground.rag.pdf import Cell, Glyph, Grid, Line, to_lines
from playground.rag.readers import OcrUnavailable

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)

DET_MODEL = "PaddlePaddle/PP-OCRv6_tiny_det_onnx"
REC_MODEL = "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx"

DPI = 200
MAX_SIDE = 4000  # 그린 쪽의 긴 변 (픽셀). A3를 200dpi로 그리면 3300이다
MAX_PIXELS = 100_000_000  # 쪽에 든 그림의 픽셀. A3를 600dpi로 스캔하면 7천만이다

# 자리 찾기. 앞의 넷은 모델의 inference.yml에 적힌 값
DET_MEAN, DET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DET_PIXEL = 0.2  # 글이라고 볼 픽셀의 확률
DET_SCORE = 0.4  # 자리 안의 평균 확률
DET_GROW = 1.4  # 모델은 글보다 작게 칠하도록 배웠으므로 넓이/둘레의 이 배만큼 넓힌다
DET_SIDE = 1600  # 쪽의 긴 변을 이만큼 줄여 넣는다
DET_MERGED = 1.6  # 보통 자리보다 이 배 넘게 두꺼우면 여러 줄이 이어진 것일 수 있다
DET_WIDE = 1.5  # 폭이 높이의 이 배를 넘어야 줄이 이어진 것이다. 큰 글자 하나는 네모나다
DET_BRIDGE = 3  # 줄 사이를 잇는 다리는 가로로 이보다 짧다 (줄 두께의 배수)
DET_MIN = 3  # 이보다 가는 자리는 선이나 얼룩이다

# 글자 읽기
STACKED = 1.5  # 자리의 높이가 폭의 이 배를 넘으면 글자가 세로로 늘어선 것이다
STACKED_MIN = 0.6  # 글자 하나의 높이는 자리 폭의 이 배를 넘는다. "으"는 가운데가 비어 있다
REC_HEIGHT = 48
REC_SCORE = 0.5  # 글자 확률의 평균이 이보다 낮은 자리는 글이 아니라 그림이나 얼룩이다
SURE = 0.8  # 글자 확률이 이보다 낮은 쪽은 돌아갔을 수 있다. 바로 선 쪽은 0.95, 돌아간 쪽은 0.5쯤
UNSURE = 0.9  # 글자 확률이 이보다 낮은 줄은 흐리게 해서 다시 읽는다
SOFT = 0.045  # 흐리게 하는 정도(표준편차). 줄 높이의 배수
SAMPLE = 8  # 어느 쪽이 위인지 볼 때 읽는 줄. 긴 것부터
# 모델이 모르는 기호와 그 대신 내는 글자
LOOKALIKES = {
    "△": "∆ΔA",
    "▲": "∆ΔA",
    "○": "0OoCcQ©ㅇ°•9",
    "◎": "0OoCcQ©ㅇ°•9",
    "「": "[|('‘`{1ㄷ",
    "」": "]|)'’`}ㅣlI,.",
    "□": "ㅁ口0OD",
    "■": ".,·•!|",
    "☑": "☑√✓✔Vv□ㅁ口©",
    "☒": "☒XxⅩ×□ㅁ口©",
    "▣": "□ㅁ口",
    "【": "[({",
    "】": "])}",
}
# 옆에 붙어 있으면 기호가 아니라 글자다. "RNA", "Δn", "100", "O-H"
BESIDE = {"△": "[A-Za-z]", "▲": "[A-Za-z]", "○": "[A-Za-z0-9-]", "◎": "[A-Za-z0-9-]"}
# 기호와 글자 사이. 가운데에서 가운데까지, 자리 높이의 배수
SYMBOL_HERE = 0.22  # 이보다 가까운 글자는 기호를 읽은 것이다
SYMBOL_ALONE = 0.35  # 이보다 가까운 다른 글자가 있으면 기호가 아니라 그 글자의 획이다. "이"의 ㅇ
SYMBOL_BESIDE = 0.8  # 이보다 가까우면 붙어 있다
SYMBOL_SMALL = 10  # 이보다 낮으면 얼룩이다 (픽셀)
SYMBOL_LARGE = 200  # 이보다 높으면 표나 그림이다. 큰 조각은 보는 데 오래 걸린다
TRIANGLE_BASE = 0.9  # 밑변은 폭의 이 몫보다 길다. "A"는 두 발뿐이다
TRIANGLE_SIDES = 0.4  # 가운데 높이에서 두 변은 폭의 이 몫보다 벌어져 있다. "ㅗ"는 한 줄기다
TRIANGLE_AREA = 0.7  # 둘러싼 네모에서 삼각형의 몫. 흐린 스캔은 꼭대기가 뭉툭해 절반보다 크다
TURNS = 16  # 동그라미는 가운데에서 이만큼으로 나눈 모든 방향에 획이 있다
BULLETS = "○◎□■☑☒▣"
# 기호의 높이. 자리 높이의 배수. "아"의 ㅇ, "마"의 ㅁ은 이보다 작다. ■는 작아도 글자가 아니다
SYMBOL_TALL = dict.fromkeys("○◎□☑☒▣", (0.5, 1.2)) | {"■": (0.2, 1.2)}
FRAME_SIDE = 0.6  # 네모의 변은 이어진 잉크 폭의 이 몫보다 길다
CORNER_BAR = 0.8  # 「의 두 획은 폭과 높이의 이 몫보다 길게 이어진다
TRIM = 0.8  # 찾은 자리는 위아래가 헐렁하다. 줄이지 않으면 작은 마침표를 놓친다
MARGIN = 0.15  # 줄 끝의 마침표가 잘리지 않게 양옆으로 넓힌다 (자리 높이의 배수)

# 띄어쓰기. 길이는 글자 크기의 배수
# 넓으면 띄운다. 붙은 글자 사이도 글꼴과 자간에 따라 0.05~0.2쯤 비므로 그 쪽의 기본 간격에 맞춘다.
# 글꼴·자간·만든 프로그램이 다른 스캔의 글자 사이 1만 8천 곳을 원문과 맞춰 보고 정했다
SPACE_GAP, TIGHT_SHARE = 0.19, 0.5  # 기준 = SPACE_GAP + TIGHT_SHARE * 쪽의 기본 간격
TIGHT = 0.12  # 한글이 적어 기본 간격을 잴 수 없는 쪽
ONE_GAP = 0.06  # "1"은 폭이 좁아 양옆이 이만큼 더 비어 보인다
UNIT_GAP = 0.2  # 워드프로세서는 숫자와 한글 사이를 벌린다. "3개월"처럼 숫자 뒤의 한글은 대개 붙는다
SAME_ROW = 0.5  # 가운데 높이가 이보다 가까운 자리들은 한 줄이다 (자리 높이의 배수)

# 단 나누기. 길이는 자리 높이의 배수
COLUMN_LINES = 4  # 단마다 줄이 이만큼은 있어야 한다
COLUMN_MAX_LINES = 300  # 자리가 이보다 많은 쪽은 글이 아니라 도면이다. 단을 찾는 데 오래 걸린다
COLUMN_WIDTH = 10  # 이보다 좁으면 표의 열이다
COLUMN_END = 1.5  # 단의 끝에서 이 안쪽까지 온 줄은 다 찬 줄이다
COLUMN_BESIDE = 0.9  # 단 사이는 나란한 자리가 가장 많은 곳에 가깝다
COLUMN_BOTH = 0.5  # 짧은 단의 높이에서 옆 단과 나란한 몫이 이보다 커야 한다
COLUMN_FULL = 0.25  # 다 찬 줄이 이만큼은 있어야 줄글이다
MARGIN_GAP = 1.5  # 본문에서 이보다 떨어진 맨 위·아래 줄은 머리글·바닥글이다
PARAGRAPH_GAP = 1.1  # 줄 사이가 보통의 이 배보다 넓으면 문단이 바뀐 곳이다
TABLE_ROWS, TABLE_SHARE = 3, 0.6  # 왼쪽 문단 시작이 이만큼 있고 이 비율로 오른쪽과 나란하면 표다
TABLE_LEVEL = 0.2  # 시작하는 높이가 이 안쪽이면 나란하다

# 표의 선 (픽셀)
RULE_LENGTH = 60  # 이보다 짧은 선은 글자의 획일 수 있다. 200dpi에서 20포인트 글자의 "ㅡ"쯤
INK_AROUND, INK_DARK = 31, 15  # 둘레 이만큼의 평균보다 이만큼 어두우면 잉크다
DOT_LONG = 30  # 점선의 점이나 짧은 줄
DOT_THIN = 6
DOT_GAP = 15  # 점 사이. 표의 세로선이 지나는 곳에서는 점이 하나 빠져 더 벌어진다
RULE_SNAP = 5  # 이만큼 어긋난 것까지 같은 선이다
RULED_LINES = 10  # 줄 친 노트로 보려면 단마다 줄이 이만큼은 있어야 한다
RULED_EVEN = 0.8  # 그 줄 사이의 이 몫은 간격이 같아야 한다. 표의 행은 높이가 저마다 다르다
RULE_ACROSS = 0.6  # 글이 있는 폭에서 이 몫보다 긴 선은 단을 넘는다
ONE_CHAR = 1.3  # 자리의 폭이 높이의 이 배보다 좁으면 한 글자다
CELL_FULL = 0.85  # 칸의 폭에서 이 몫을 채운 줄은 다음 줄로 이어질 수 있다
TABLE_SNAP = 15  # 위쪽 선이 이만큼 어긋난 것까지 나란한 표다. 기운 쪽에서는 높이가 조금 다르다

# 글자 크기
SAME_SIZE = 1.12  # 이 배 안쪽이면 같은 크기로 본다. 그림에서 잰 크기는 조금씩 다르다
SIZE_SHARE = 0.75  # 자리 높이에서 글자 크기의 몫. 쪽에 긴 줄이 있으면 거기서 잰다
SHORT_SIZE = 1.3  # 짧은 줄은 이 배 안쪽이면 그 쪽의 다른 줄과 같은 크기로 본다


@dataclass(frozen=True)
class Box:
    """글이 있는 자리 (픽셀). angle은 글줄이 기운 각도"""

    x: float  # 가운데
    y: float
    width: float
    height: float
    angle: float = 0.0


@dataclass(frozen=True)
class Char:
    text: str
    x: float  # 글자 가운데의 가로 자리
    sure: float = 1.0  # 모델이 낸 확률


@dataclass(frozen=True)
class Models:
    detect: Callable[[np.ndarray], np.ndarray]  # 쪽 그림 → 픽셀마다 글일 확률
    recognize: Callable[[np.ndarray], np.ndarray]  # 줄 그림 → 세로로 자른 칸마다 글자의 확률
    chars: Sequence[str]  # 0번은 "글자 없음"


def pages(path: Path, numbers: Sequence[int]) -> Iterator[list[Line]]:
    """path에서 numbers(0부터)번째 쪽들의 줄. 읽지 못한 쪽은 빈 목록이다: 그림 하나가 깨졌다고
    글자가 있는 다른 쪽까지 못 읽은 것이 되지 않게 한다"""
    load()  # 쓸 수 없으면 쪽을 그리기 전에 알린다
    for number in numbers:
        try:
            lines = read(*render(path, number))
        except Exception as e:  # 그리는 라이브러리마다 다른 예외를 낸다
            log.warning("%d쪽을 OCR하지 못했습니다: %s: %s", number + 1, type(e).__name__, e)
            lines = []
        yield lines


def read(image: np.ndarray, scale: float = 1.0) -> list[Line]:
    """흑백 쪽 그림의 줄들. scale: 1포인트의 픽셀 수"""
    image, found = upright(image)
    found = mark_symbols(image, reread(image, unstack(image, found)))
    lines = [(box, chars) for box, chars in found if chars]
    texts = [
        measure(image, box, chars, size)
        for (box, chars), size in zip(lines, font_sizes(lines), strict=True)
    ]
    tight = tightness(texts)
    glyphs = [spaced(text, tight) for text in texts]
    height = image.shape[0]
    placed = []
    grid = find_grid(image)
    amounts = {i for i, (_, chars) in enumerate(lines) if _is_amount(chars)}
    rows = reading_order([text.box for text in texts], grid, amounts)
    for row in _vertical_words(rows, texts, glyphs, grid):
        # 한 줄의 자리들은 높이가 조금씩 달라도 같은 기준선에 둔다. PDF의 높이는 아래에서 잰다
        baseline = height - fmean(texts[i].box.y for i in row)
        for i in row:
            placed += [
                Glyph(g.text, g.start / scale, g.end / scale, baseline / scale, g.size / scale)
                for g in glyphs[i]
            ]
    return to_lines(placed)


def upright(image: np.ndarray) -> tuple[np.ndarray, list[tuple[Box, list[Char]]]]:
    """바로 세운 쪽과 자리마다의 글자. 모델은 돌아간 쪽에서도 글자를 내지만 확률이 낮다. 그런 쪽만
    네 방향으로 몇 줄씩 읽어 보고, 가장 잘 읽히는 방향으로 돌린다"""
    import numpy as np

    def attempt(turns: int, most: int | None = None):
        turned = np.rot90(image, turns).copy()
        turned, boxes = straighten(turned, find_boxes(turned))
        if most:
            boxes = sorted(boxes, key=lambda box: -box.width)[:most]
        return turned, list(zip(boxes, recognize(turned, boxes), strict=True))

    first = attempt(0)
    if not first[1] or _sureness(first[1]) >= SURE:
        return first
    best = max(range(4), key=lambda turns: _sureness(attempt(turns, SAMPLE)[1]))
    return attempt(best) if best else first


def _sureness(lines: Sequence[tuple[Box, list[Char]]]) -> float:
    """줄마다 글자 확률의 평균. 글로 보이지 않아 버린 줄은 0이다"""
    return fmean([fmean(c.sure for c in chars) if chars else 0.0 for _, chars in lines] or [0.0])


def _vertical_words(
    rows: list[list[int]], texts: list[Text], glyphs: list[list[Glyph]], grid: Grid
) -> Iterator[list[int]]:
    """한 칸에 세로로 쓴 낱말을 한 줄로 잇는다. 옆 칸의 글과 겹치지 않게 글자들을 칸의 폭 안에
    나란히 놓는다 (glyphs를 바꾼다). 칸이 다르면 표의 열이고, 칸을 모르면 그대로 둔다"""

    def cell(row: list[int]) -> Cell | None:
        """한글 한 글자뿐인 줄의 칸"""
        box, chars = texts[row[0]].box, texts[row[0]].chars
        if len(row) > 1 or len(chars) > 1 or not _hangul(chars[0].text):
            return None
        return grid.cell(grid.row(box.y), box.x, box.y)

    for at, group in groupby(rows, cell):
        stacked = list(group)
        if at is None or len(stacked) == 1:
            yield from stacked
            continue
        word = [i for row in stacked for i in row]
        left = min(_left(texts[i].box) for i in word)
        width = (max(_right(texts[i].box) for i in word) - left) / len(word)
        for n, i in enumerate(word):
            glyphs[i] = [
                replace(glyph, start=left + n * width, end=left + (n + 1) * width)
                for glyph in glyphs[i]
            ]
        yield word


def render(path: Path, number: int) -> tuple[np.ndarray, float]:
    """쪽의 흑백 그림과 1포인트의 픽셀 수"""
    import pypdfium2
    from pypdfium2.raw import FPDF_PAGEOBJ_IMAGE

    with pypdfium2.PdfDocument(path) as document:
        page = document[number]
        # 작은 파일이 풀면 수 GB인 그림을 담을 수 있다. 크기는 그림을 풀지 않고도 적혀 있다
        images = page.get_objects(filter=[FPDF_PAGEOBJ_IMAGE])
        pixels = sum(math.prod(image.get_px_size()) for image in images)
        if pixels > MAX_PIXELS:
            raise ValueError(f"그림이 너무 큽니다 ({pixels:,}픽셀, 상한 {MAX_PIXELS:,})")
        scale = min(DPI / 72, MAX_SIDE / max(page.get_size()))
        bitmap = page.render(scale=scale, grayscale=True)
        # 문서를 닫으면 그림의 메모리도 사라지므로 베낀다
        image = bitmap.to_numpy().reshape(bitmap.height, -1)[:, : bitmap.width].copy()
        return image, scale


@cache
def load() -> Models:
    """모델을 (처음이면 내려받아) 읽는다. 못 읽는 것은 파일 탓이 아니므로 OcrUnavailable"""
    try:
        import cv2  # noqa: F401
        import onnxruntime
        import pypdfium2  # noqa: F401
        import yaml
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise OcrUnavailable(
            f"OCR에 필요한 패키지가 없습니다 ({e.name}): uv sync --extra ocr"
        ) from e

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3  # 쓰지 않는 상수가 있다는 경고를 수십 줄 낸다

    def model(repo: str) -> Callable[[np.ndarray], np.ndarray]:
        file = hf_hub_download(repo, "inference.onnx")
        session = onnxruntime.InferenceSession(file, options, providers=["CPUExecutionProvider"])
        [taken] = session.get_inputs()
        return lambda x: session.run(None, {taken.name: x})[0]

    try:
        config = Path(hf_hub_download(REC_MODEL, "inference.yml")).read_text(encoding="utf-8")
        chars = yaml.safe_load(config)["PostProcess"]["character_dict"]
        return Models(model(DET_MODEL), model(REC_MODEL), ["", *chars, " "])
    except Exception as e:  # 네트워크, 디스크, 깨진 모델
        raise OcrUnavailable(f"OCR 모델을 읽지 못했습니다: {type(e).__name__}: {e}") from e


def find_boxes(image: np.ndarray) -> list[Box]:
    import cv2
    import numpy as np

    height, width = image.shape
    ratio = min(1.0, DET_SIDE / max(height, width))
    # 모델은 32의 배수만 받는다
    size = [max(32, round(side * ratio / 32) * 32) for side in (width, height)]
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    x = (small[..., None] / 255.0 - DET_MEAN) / DET_STD
    likely = load().detect(x.transpose(2, 0, 1)[None].astype(np.float32))[0, 0]
    mask = (likely > DET_PIXEL).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    across, down = width / size[0], height / size[1]
    boxes = []
    for contour in _separate(mask, contours):
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < DET_MIN or _likelihood(likely, contour) < DET_SCORE:
            continue
        # 같은 사각형을 (w, h, 80도)로도 (h, w, -10도)로도 적는다. 덜 기운 쪽으로 맞춘다
        # (각도의 범위는 OpenCV 판마다 다르다)
        while angle > 45:
            w, h, angle = h, w, angle - 90
        while angle <= -45:
            w, h, angle = h, w, angle + 90
        grow = DET_GROW * w * h / (w + h)
        boxes.append(Box(cx * across, cy * down, (w + grow) * across, (h + grow) * down, angle))
    return boxes


def _separate(mask: np.ndarray, contours: Sequence[np.ndarray]) -> list[np.ndarray]:
    """여러 줄이 이어진 자리를 줄마다 나눈다. 줄 간격이 좁으면 모델이 줄 끝의 글자를 위아래로도 이어
    칠해, 문단이 통째로 한 자리가 되고 글로 읽히지 않아 버려진다"""
    import cv2
    import numpy as np

    thick = [min(cv2.minAreaRect(contour)[1]) for contour in contours]
    usual = median([t for t in thick if t >= DET_MIN] or [DET_MIN])
    bridge = np.ones((1, round(DET_BRIDGE * usual)), np.uint8)
    found = []
    for contour, t in zip(contours, thick, strict=True):
        lines: list[np.ndarray] = []
        x, y, w, h = cv2.boundingRect(contour)
        if t > DET_MERGED * usual and w > DET_WIDE * h:
            shape = np.zeros((h, w), np.uint8)
            cv2.fillPoly(shape, [contour - (x, y)], 1)
            shape &= mask[y : y + h, x : x + w]  # 양끝이 다 이어졌으면 줄 사이가 빈 구멍이다
            # 가장자리 밖은 칠해진 것으로 치므로 둘레를 비워 둔다
            shape = cv2.copyMakeBorder(shape, 1, 1, w, w, cv2.BORDER_CONSTANT, value=0)
            long = cv2.morphologyEx(shape, cv2.MORPH_OPEN, bridge)
            parts, _ = cv2.findContours(
                long | _short_lines(shape, long, usual),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
                offset=(x - w, y - 1),
            )
            # 큰 글자들은 줄보다 가는 획으로 나뉜다
            lines = [part for part in parts if min(cv2.minAreaRect(part)[1]) > usual / 2]
        found += lines if len(lines) > 1 else [contour]
    return found


def _short_lines(shape: np.ndarray, long: np.ndarray, usual: float) -> np.ndarray:
    """다리와 함께 걷힌 짧은 줄. 다리는 높이가 줄 간격뿐이고, 짧은 줄이 든 조각은 그보다 높다.
    long: 다리를 걷어 낸 줄들"""
    import cv2
    import numpy as np

    # 긴 줄의 바로 옆은 짧은 줄이 아니라 그 줄의 끝이다
    taken = cv2.dilate(long, np.ones((1, 2 * round(DET_BRIDGE * usual) + 1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(shape & (1 - taken))
    pieces = []
    for n, (x, y, w, h) in enumerate(stats[1:, :4].tolist(), start=1):
        above, below = (bool(taken[at, x : x + w].any()) for at in (y - 1, y + h))
        if h > usual / 4:  # 줄 가장자리의 부스러기가 아니다
            pieces.append((n, y, h, above, below))
    gap = min((h for _, _, h, above, below in pieces if above and below), default=round(2 * usual))
    short = np.zeros_like(shape)
    for n, y, h, above, below in pieces:
        top, bottom = y + gap * above, y + h - gap * below
        if bottom > top:
            short[top:bottom] |= (labels[top:bottom] == n).astype(np.uint8)
    return short


def _likelihood(likely: np.ndarray, contour: np.ndarray) -> float:
    """contour 안의 평균 확률"""
    import cv2
    import numpy as np

    x, y, w, h = cv2.boundingRect(contour)
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [contour - (x, y)], 1)
    return float(likely[y : y + h, x : x + w][inside > 0].mean())


def straighten(image: np.ndarray, boxes: list[Box]) -> tuple[np.ndarray, list[Box]]:
    """긴 글줄들이 기운 만큼 쪽을 돌린다. 짧은 자리의 각도는 믿을 수 없어 보지 않는다"""
    import cv2

    angles = [box.angle for box in boxes if box.width > 5 * box.height]
    angle = median(angles) if angles else 0.0
    if abs(angle) < 0.05:
        return image, boxes
    height, width = image.shape
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    turned = cv2.warpAffine(
        image, turn, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    centers = (turn @ (box.x, box.y, 1.0) for box in boxes)
    return turned, [
        replace(box, x=float(x), y=float(y), angle=box.angle - angle)
        for box, (x, y) in zip(boxes, centers, strict=True)
    ]


def _cut(image: np.ndarray, box: Box) -> tuple[np.ndarray, int]:
    """자리의 그림과 그 왼쪽 끝"""
    half, tall = box.width / 2 + MARGIN * box.height, TRIM * box.height / 2
    left, top = max(0, round(box.x - half)), max(0, round(box.y - tall))
    cut = image[top : max(top, round(box.y + tall)), left : max(left, round(box.x + half))]
    return cut, left


def recognize(image: np.ndarray, boxes: list[Box]) -> list[list[Char]]:
    """자리마다 글자들. 글로 보이지 않으면 빈 목록. 하나씩 읽는다: 여럿을 가장 긴 것에 맞춰 묶으면
    CPU에서는 오히려 느리고 메모리를 더 쓴다"""
    import cv2
    import numpy as np

    models = load()
    texts = []
    for box in boxes:
        cut, left = _cut(image, box)
        if not cut.size:  # 쪽 밖으로 나간 자리
            texts.append([])
            continue
        width = max(REC_HEIGHT, round(cut.shape[1] * REC_HEIGHT / cut.shape[0]))
        small = cv2.resize(cut, (width, REC_HEIGHT), interpolation=cv2.INTER_LINEAR)
        x = np.broadcast_to(small / np.float32(127.5) - 1, (1, 3, REC_HEIGHT, width))
        steps = models.recognize(x)[0]
        step = cut.shape[1] / len(steps)  # 칸 하나의 폭
        found = _decode(steps, models.chars)
        texts.append([Char(text, left + center * step, sure) for text, center, sure in found])
    return texts


def reread(image: np.ndarray, found: list[tuple[Box, list[Char]]]) -> list[tuple[Box, list[Char]]]:
    """자신 없게 읽은 줄은 흐리게 해서 다시 읽고 더 확실한 쪽을 쓴다. 여러 번 복사한 문서의 끊긴
    획은 이어지고 번진 획의 거친 가장자리와 티끌은 옅어진다"""
    import cv2

    unsure = [n for n, line in enumerate(found) if _sureness([line]) < UNSURE]
    if not unsure:
        return found
    soft = cv2.GaussianBlur(image, (0, 0), SOFT * median(box.height for box, _ in found))
    boxes = [found[n][0] for n in unsure]
    again = dict(zip(unsure, zip(boxes, recognize(soft, boxes), strict=True), strict=True))
    return [
        max(line, again.get(n, line), key=lambda line: _sureness([line]))
        for n, line in enumerate(found)
    ]


def unstack(image: np.ndarray, found: list[tuple[Box, list[Char]]]) -> list[tuple[Box, list[Char]]]:
    """세로로 늘어선 글자들을 하나씩 나눠 읽는다. 세로로 쓴 칸이나, 폭을 맞추려 벌려 쓴 이름("총 무
    과")이 줄마다 있는 목차에서는 모델이 위아래 글자를 한 자리로 찾는다"""
    result = []
    for whole in found:
        parts = _stacked(image, whole[0]) if whole[0].height > STACKED * whole[0].width else []
        apart = list(zip(parts, recognize(image, parts), strict=True))
        # "!"나 "i"는 한 글자인데도 가운데가 비어 있다
        result += apart if _sureness(apart) > _sureness([whole]) else [whole]
    return result


def _stacked(image: np.ndarray, box: Box) -> list[Box]:
    """글자 사이의 빈 곳에서 자른 자리들"""
    top, left = max(0, round(_top(box))), max(0, round(_left(box)))
    cut = image[top : round(box.y + box.height / 2), left : round(_right(box))]
    if not cut.size:
        return []
    ends: list[list[int]] = []  # 글자마다의 처음 줄과 끝 줄(뺌)
    for blank, rows in groupby(enumerate(_blank_columns(cut.T)), lambda item: item[1]):
        if blank:
            continue
        ys = [y for y, _ in rows]
        if (
            ends
            and ys[-1] + 1 - ends[-1][0] <= box.width
            and (
                ys[-1] + 1 - ys[0] < STACKED_MIN * box.width
                or ends[-1][1] - ends[-1][0] < STACKED_MIN * box.width
            )
        ):
            ends[-1][1] = ys[-1] + 1
        else:
            ends.append([ys[0], ys[-1] + 1])
    pad = 0.15 * box.width
    return (
        [
            Box(box.x, top + (start + end) / 2, box.width, end - start + 2 * pad)
            for start, end in ends
        ]
        if len(ends) > 1
        else []
    )


@dataclass(frozen=True)
class Symbol:
    """그림에서 찾은 기호 (x, y는 가운데)"""

    text: str
    x: float
    y: float
    width: int
    height: int


def mark_symbols(
    image: np.ndarray, found: list[tuple[Box, list[Char]]]
) -> list[tuple[Box, list[Char]]]:
    """모델이 모르는 기호를 그림에서 찾아 넣는다. 예산서의 △는 감소를 뜻하므로 "△400"이 "400"이
    되면 뜻이 뒤집히고, 법 이름을 묶는 「」는 "[건축법|"이 되며, 글머리의 ○는 옆 글에 "0"으로
    붙는다. 모델이 비워 두었거나 비슷한 글자로 읽은 자리만 바꾼다"""
    marked = list(found)
    for symbol in _symbols(_ink(image)):
        for n in _places([box for box, _ in found], symbol):
            box, chars = marked[n]
            # 모델이 아무것도 못 읽은 자리의 삼각형은 장식이나 화살표다
            if chars or symbol.text in BULLETS:
                marked[n] = (_reaching(box, symbol), _put(chars, symbol, box.height))
    return marked


def _places(boxes: list[Box], symbol: Symbol) -> list[int]:
    """기호가 든 자리들. 자리 찾기가 글머리 기호를 떼어 놓았으면 바로 오른쪽의 가장 가까운 자리"""
    level = [n for n, box in enumerate(boxes) if abs(symbol.y - box.y) < box.height / 2]
    held = [n for n in level if _left(boxes[n]) <= symbol.x <= _right(boxes[n])]
    if held or symbol.text not in BULLETS:
        return [n for n in held if _fits(boxes[n], symbol)]
    gaps = [(_left(boxes[n]) - symbol.x, n) for n in level if _fits(boxes[n], symbol)]
    return [n for gap, n in sorted(gaps) if 0 < gap < boxes[n].height][:1]


def _fits(box: Box, symbol: Symbol) -> bool:
    """줄의 글자만 한 기호인지"""
    least, most = SYMBOL_TALL.get(symbol.text, (0, 1))
    return least * box.height <= symbol.height <= most * box.height


def _reaching(box: Box, symbol: Symbol) -> Box:
    """왼쪽 밖의 기호까지 넓힌 자리"""
    if symbol.x >= _left(box):
        return box
    left, right = symbol.x - symbol.width / 2, _right(box)
    return replace(box, x=(left + right) / 2, width=right - left)


def _put(chars: list[Char], symbol: Symbol, size: float) -> list[Char]:
    """글자들 사이에 넣은 기호. 다른 글자로 읽은 자리면 그대로"""
    alike = LOOKALIKES[symbol.text]
    here = max(symbol.width / 2, SYMBOL_HERE * size)
    rest = [c for c in chars if c.text not in alike or abs(c.x - symbol.x) >= here]
    read = [c.text for c in chars if c not in rest]  # 모델이 기호 대신 읽은 글자
    if len(read) > 1:  # 흐려서 붙은 "('"
        return chars
    before = [c for c in rest if c.x < symbol.x]
    after = [c for c in rest if c.x >= symbol.x]
    for char in (*before[-1:], *after[:1]):
        gap = abs(char.x - symbol.x)
        # 모델도 꺾쇠로 읽었으면 바짝 붙은 옆 글자의 획이 아니다
        near = gap < SYMBOL_ALONE * size and char.text.isalnum() and read not in (["["], ["]"])
        stroke = near or gap < symbol.width / 2
        beside = re.match(BESIDE.get(symbol.text, "(?!)"), char.text)
        if stroke or (beside and gap < SYMBOL_BESIDE * size):
            return chars
    return [*before, Char(symbol.text, symbol.x), *after]


def _symbols(ink: np.ndarray) -> list[Symbol]:
    import cv2
    import numpy as np

    # 흑백 두 색으로 스캔하면 변이 점점이 끊긴다. 이으면 옆 글자와 붙기도 하므로 둘 다 본다
    healed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return [symbol for drawn in (ink, healed) for symbol in _drawn(drawn)]


def _drawn(ink: np.ndarray) -> Iterator[Symbol]:
    """이어진 잉크 가운데 기호"""
    import cv2

    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    w, h = stats[:, 2], stats[:, 3]
    likely = (h >= SYMBOL_SMALL) & (w >= 0.25 * h) & (w <= 2.5 * h) & (h <= SYMBOL_LARGE)
    for n in likely.nonzero()[0]:
        x, y, w, h = stats[n, :4].tolist()
        shape = labels[y : y + h, x : x + w] == n
        inside = ink[y : y + h, x : x + w]
        text = _triangle(shape) or _ring(shape, inside) or _square(shape, inside)
        if text := text or _corner(shape) or _bracket(shape):
            yield Symbol(text, x + w / 2, y + h / 2, w, h)
        else:
            for left, top, w, h in _frames(shape):
                part = slice(top, top + h), slice(left, left + w)
                if (text := _square(shape[part], inside[part])) and text in "☑☒":
                    yield Symbol(text, x + left + w / 2, y + top + h / 2, w, h)


def _triangle(shape: np.ndarray) -> str | None:
    """위를 보는 삼각형"""
    import cv2
    import numpy as np

    h, w = shape.shape
    middle = shape[h // 3 : h * 2 // 3].any(0).nonzero()[0]
    if (
        not 0.8 * h <= w <= 1.5 * h
        or shape[-max(2, h // 6) :].any(0).mean() < TRIANGLE_BASE
        or np.ptp(middle) < TRIANGLE_SIDES * w
    ):
        return None
    # 흐린 스캔은 변이 끊기므로 바깥을 감싼 모양을 본다. 삼각형은 둘러싼 네모의 절반이다
    hull = cv2.convexHull(cv2.findNonZero(shape.astype("uint8")))
    top = shape[0].nonzero()[0].mean() / w
    if cv2.contourArea(hull) >= TRIANGLE_AREA * (w - 1) * (h - 1) or abs(top - 0.5) >= 0.1:
        return None
    return "▲" if shape[h * 2 // 3, w // 2] else "△"


def _ring(shape: np.ndarray, ink: np.ndarray) -> str | None:
    """속이 빈 동그라미. ink: 그 자리의 모든 잉크. ㉠처럼 가운데에 글자가 들었으면 아니다"""
    h, w = shape.shape
    if not 0.85 <= w / h <= 1.18:
        return None
    far, turns = _around_middle(h, w)
    around = len(set(turns[shape].tolist())) == TURNS  # "C"는 한쪽이 트여 있다
    # 네모는 모서리가 멀다
    if not around or far[shape].max() > 1.15 or ink[far < 0.5].any():
        return None
    inner = (ink > shape) & (far < 0.8)
    return "◎" if len(set(turns[inner].tolist())) == TURNS else "○"


@cache
def _around_middle(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """네모 안의 픽셀마다 가운데에서 떨어진 거리(변까지가 1)와 방향(TURNS 가운데 몇째)"""
    import numpy as np

    y, x = np.ogrid[1 / h - 1 : 1 : 2 / h, 1 / w - 1 : 1 : 2 / w]
    turns = (np.arctan2(y, x) / np.pi + 1) * TURNS / 2
    return np.hypot(x, y), turns.astype(int) % TURNS


def _corner(shape: np.ndarray) -> str | None:
    """「와, 반 바퀴 돌리면 같은 」"""
    h, w = shape.shape
    if w < 0.4 * h:
        return None
    bar = max(2, h // 6)
    for text, turned in (("「", shape), ("」", shape[::-1, ::-1])):
        across, down = turned[:bar].any(0), turned[:, : min(bar, max(2, w // 2))].any(1)
        inside = turned[h // 3 :, w // 2 + 1 :]
        stem, foot = turned[h // 2].sum(), turned[-bar:].any(0).sum()  # "["는 발이 나온다
        if (
            across.mean() >= CORNER_BAR
            and down.mean() >= CORNER_BAR
            and not inside.any()
            and foot <= stem + max(1, stem // 3)
        ):
            return text
    return None


def _frames(shape: np.ndarray) -> Iterator[tuple[int, int, int, int]]:
    """긴 가로획 둘과 세로획 둘이 두른 네모들 (왼쪽, 위, 폭, 높이). 손으로 한 표시는 칸 밖으로
    삐져나와 칸과 이어진다"""
    import cv2
    import numpy as np

    image, long = shape.astype(np.uint8), round(FRAME_SIDE * min(shape.shape))
    across = cv2.morphologyEx(image, cv2.MORPH_OPEN, np.ones((1, long), np.uint8))
    down = cv2.morphologyEx(image, cv2.MORPH_OPEN, np.ones((long, 1), np.uint8))
    rows, columns = _runs(across.any(1)), _runs(down.any(0))
    for (top, _), (_, bottom) in combinations(rows, 2):
        for (left, _), (_, right) in combinations(columns, 2):
            yield left, top, right - left, bottom - top


def _runs(line: np.ndarray) -> list[tuple[int, int]]:
    """참이 이어진 구간마다 (시작, 끝)"""
    import numpy as np

    edges = np.diff(np.concatenate([[False], line, [False]]).astype(int)).nonzero()[0]
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _square(shape: np.ndarray, ink: np.ndarray) -> str | None:
    """네 변이 이어진 네모. ink: 그 자리의 모든 잉크"""
    h, w = shape.shape
    side = max(2, h // 8)
    sides = (
        shape[:side].any(0),
        shape[-side:].any(0),
        shape[:, :side].any(1),
        shape[:, -side:].any(1),
    )
    if not 0.8 <= w / h <= 1.25 or min(edge.mean() for edge in sides) < 0.9:
        return None
    if shape.mean() > 0.9:
        return "■"
    if not ink[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4].any():
        return "□"
    return _tick(ink[h // 6 : h - h // 6, w // 6 : w - w // 6])


def _tick(ink: np.ndarray) -> str | None:
    """칸 안의 표시. ☒는 "아님"일 수 있으므로 ☑와 가른다. Ⅲ 같은 글자나 범례의 무늬는 아니다"""
    import cv2

    x, y, w, h = cv2.boundingRect(ink)
    drawn = ink[y : y + h, x : x + w]
    if not 0.6 <= w / h <= 1.7:
        return None
    if drawn.mean() > 0.7:
        return "▣"
    top, middle, bottom = (_runs(drawn[int(h * at)]) for at in (0.15, 0.5, 0.85))

    def gathered(runs: list[tuple[int, int]]) -> bool:
        return len(runs) == 1 and runs[0][1] - runs[0][0] < 0.8 * w

    if len(top) == len(bottom) == 2 and gathered(middle):
        return "☒"
    if not gathered(bottom):
        return None
    # "V"와 "✓"는 아래에서 한 획으로 모이고, 위에서 갈라지거나 오른쪽으로 뻗는다
    forked = sum(len(_runs(row)) == 2 for row in drawn[: h // 2]) >= h / 4
    return "☑" if forked or (top and sum(top[-1]) - sum(bottom[0]) > 0.4 * w) else None


def _bracket(shape: np.ndarray) -> str | None:
    """바깥쪽이 곧고 안쪽이 둥글게 파인 【와, 뒤집으면 같은 】"""
    h, w = shape.shape
    for text, turned in (("【", shape), ("】", shape[:, ::-1])):
        widths = turned.sum(1)
        ends = w - turned[:, ::-1].argmax(1)
        solid = (ends - widths <= max(1, w // 8)).all()  # 바깥쪽은 한두 픽셀 번진다
        upper, middle, lower = widths[[h // 6, h // 2, -1 - h // 6]] / w
        # "["는 획이 꺾이자마자 가늘어지고, "D"는 가운데가 넓다
        if solid and middle < min(upper, lower) and upper + lower >= 1.25:
            return text
    return None


def _decode(steps: np.ndarray, chars: Sequence[str]) -> list[tuple[str, float, float]]:
    """칸마다의 글자 확률에서 (글자, 가운데 칸, 확률)들. 이어진 칸의 같은 글자는 하나다 (CTC)"""
    best = steps.argmax(1)
    runs: list[tuple[int, int, int]] = []  # 글자 번호, 처음 칸, 끝 칸(뺌)
    start = 0
    for end in range(1, len(best) + 1):
        if end == len(best) or best[end] != best[start]:
            if best[start]:
                runs.append((int(best[start]), start, end))
            start = end
    found = [
        (chars[char], (start + end) / 2, float(steps[start, char])) for char, start, end in runs
    ]
    if not found or fmean(sure for *_, sure in found) < REC_SCORE:
        return []
    # 띄어쓰기는 그림에서 재므로 모델이 낸 공백은 쓰지 않는다
    return [char for char in found if char[0].strip()]


@dataclass(frozen=True)
class Text:
    """한 자리에서 읽은 글자들"""

    box: Box
    chars: list[Char]
    size: float  # 글자 크기
    gaps: list[tuple[float, float]]  # 이웃한 글자 사이마다 빈 곳의 (가운데, 폭). 폭은 크기의 배수


def measure(image: np.ndarray, box: Box, chars: list[Char], size: float) -> Text:
    cut, left = _cut(image, box)
    blank = _blank_columns(cut)
    gaps = []
    for before, after in pairwise(chars):
        start, end = _widest(blank, round(before.x - left), round(after.x - left))
        middle = left + (start + end) / 2 if end else (before.x + after.x) / 2
        gaps.append((middle, (end - start) / size))
    return Text(box, chars, size, gaps)


def tightness(texts: Sequence[Text]) -> float:
    """쪽의 기본 간격: 이웃한 한글 사이의 빈 폭 (셋 중 둘은 붙어 있어 중앙값은 붙은 곳의 것이다)"""
    widths = [
        width
        for text in texts
        for (before, after), (_, width) in zip(pairwise(text.chars), text.gaps, strict=True)
        if _hangul(before.text) and _hangul(after.text)
    ]
    return median(widths) if len(widths) >= 20 else TIGHT


def spaced(text: Text, tight: float = TIGHT) -> list[Glyph]:
    """글자마다 자리를 정하고, 빈 폭이 넓은 곳에 공백 글자를 넣는다. 붙은 글자끼리는 빈틈없이 두어
    to_lines가 다시 띄우지 않게 한다. 기준선은 부르는 쪽이 줄마다 정한다"""
    chars, size = text.chars, text.size
    edges = [chars[0].x - size / 2, *(middle for middle, _ in text.gaps), chars[-1].x + size / 2]
    least = SPACE_GAP + TIGHT_SHARE * tight
    spaces = [
        width > least + _extra(before.text, after.text)
        for (before, after), (_, width) in zip(pairwise(chars), text.gaps, strict=True)
    ]
    glyphs = []
    for char, (start, end), space in zip(chars, pairwise(edges), [*spaces, False], strict=True):
        glyphs.append(Glyph(char.text, start, end, 0.0, size))
        if space:
            glyphs.append(Glyph(" ", end, end, 0.0, size))
    return glyphs


def _extra(before: str, after: str) -> float:
    """두 글자 사이에서 더 비어 있어야 하는 폭"""
    if before in "「【" or after in "」】":  # 글자만큼 넓게 그리는 글꼴은 안쪽이 비어 있다
        return math.inf
    ones = ONE_GAP * (before + after).count("1")
    if not before.isdigit():
        return ones
    # 숫자 뒤는 띄어 쓰는 일이 드물어 더 조심한다: "11월", "1년"
    return 2 * ones + UNIT_GAP * _hangul(after)


def _blank_columns(cut: np.ndarray) -> list[bool]:
    """세로줄마다 글자가 지나가지 않는지"""
    import cv2

    smooth = cv2.GaussianBlur(cut, (3, 3), 0)  # 점 같은 잡음
    _, ink = cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ink.mean() > 0.5:
        ink = 1 - ink  # 어두운 바탕에 밝은 글자
    ink = ink[ink.mean(1) < 0.7]  # 밑줄이나 표의 가로선이 지나는 줄은 빼고 본다
    return (ink.sum(0) <= max(1, 0.03 * cut.shape[0])).tolist()


def _widest(blank: Sequence[bool], start: int, end: int) -> tuple[int, int]:
    """start와 end 사이에서 가장 넓은 빈 곳의 (처음, 끝). 없으면 (0, 0)"""
    widest, opened = (0, 0), None
    for x in range(max(start, 0), min(end + 1, len(blank))):
        if not blank[x]:
            opened = None
            continue
        opened = x if opened is None else opened
        if x + 1 - opened > widest[1] - widest[0]:
            widest = (opened, x + 1)
    return widest


def _hangul(char: str) -> bool:
    return "가" <= char <= "힣"


def font_sizes(lines: Sequence[tuple[Box, list[Char]]]) -> list[float]:
    """줄마다 글자 크기. 제목은 본문보다 큰 글자로 찾으므로, 조금씩 다르게 잰 크기는 같은 값으로
    묶는다. 한글이 모자란 줄은 자리의 높이로 어림해 그 쪽에서 잰 크기 중 가까운 것을 쓴다"""
    pitches = [_pitch(chars) for _, chars in lines]
    measured = [(pitch, box) for pitch, (box, _) in zip(pitches, lines, strict=True) if pitch]
    share = median(pitch / box.height for pitch, box in measured) if measured else SIZE_SHARE
    # 글자 수만큼 세어, 묶은 값이 긴 줄의 크기에 가깝게 한다
    weighted = [(pitch, chars) for pitch, (_, chars) in zip(pitches, lines, strict=True) if pitch]
    groups: list[list[float]] = []
    for size in sorted(pitch for pitch, chars in weighted for _ in chars):
        if groups and size <= median(groups[-1]) * SAME_SIZE:
            groups[-1].append(size)
        else:
            groups.append([size])
    named = {size: median(group) for group in groups for size in group}

    def guess(height: float) -> float:
        size = height * share
        near = min(named.values(), key=lambda known: abs(known - size), default=size)
        return near if max(near, size) <= SHORT_SIZE * min(near, size) else size

    return [
        named[pitch] if pitch else guess(box.height)
        for pitch, (box, _) in zip(pitches, lines, strict=True)
    ]


def _pitch(chars: list[Char]) -> float | None:
    """한글은 폭이 모두 같으므로 이웃한 한글의 간격이 글자 크기다. 모델이 자리를 띄엄띄엄 알려 주어
    간격 하나하나는 흔들리므로, 띄어쓰기가 낀 것만 빼고 평균한다. 한글이 모자라면 None"""
    gaps = [b.x - a.x for a, b in pairwise(chars) if _hangul(a.text) and _hangul(b.text)]
    if len(gaps) < 5:
        return None
    size = sorted(gaps)[len(gaps) // 4]  # 한 글자 낱말이 많은 줄은 절반 넘게 띄어쓰기가 낀다
    for _ in range(3):
        size = fmean(gap for gap in gaps if gap <= size * 1.25)
    return size


def find_grid(image: np.ndarray) -> Grid:
    """그림에 그어진 표의 선 (픽셀, 높이는 위에서 아래로)"""
    ink = _ink(image)
    height, width = image.shape
    grid = Grid(height * width)
    solid = [_long(ink, across) for across in (True, False)]
    dotted = _dotted(ink, solid)
    for across, lines, dots in zip((True, False), solid, dotted, strict=True):
        found = [(at, (start, end)) for at, start, end in [*lines, *dots]]
        for at, (start, end) in _snapped(found, RULE_SNAP):
            grid.add(*((start, at, end, at) if across else (at, start, at, end)))
    grid.close_sides(TABLE_SNAP)
    return grid


def _ink(image: np.ndarray) -> np.ndarray:
    """잉크가 묻은 곳은 1. 쪽마다 밝기가 고르지 않으므로 둘레보다 어두운 곳을 잉크로 본다"""
    import cv2

    return cv2.adaptiveThreshold(
        image, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, INK_AROUND, INK_DARK
    )


def _long(ink: np.ndarray, across: bool) -> list[tuple[float, int, int]]:
    """긴 선들: 놓인 자리, 처음, 끝"""
    import cv2
    import numpy as np

    kernel = np.ones((1, RULE_LENGTH) if across else (RULE_LENGTH, 1), np.uint8)
    # 조금 기울어 계단처럼 끊긴 선을 잇고, 긴 것만 남긴다
    joined = cv2.dilate(ink, np.ones((3, 1) if across else (1, 3), np.uint8))
    lines = cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(lines)
    boxes = [tuple(map(int, stat[:4])) for stat in stats[1:]]  # 0번은 바탕
    return [(y + h / 2, x, x + w) if across else (x + w / 2, y, y + h) for x, y, w, h in boxes]


def _dotted(
    ink: np.ndarray, solid: Sequence[list[tuple[float, int, int]]]
) -> list[list[tuple[float, int, int]]]:
    """점선으로 그은 표의 선들 (가로, 세로). 한글로 만든 표는 행 사이를 점선으로 긋곤 한다.
    solid: 이어진 선들 (가로, 세로)"""
    import cv2
    import numpy as np

    def joins(line: tuple[float, int, int], crossing: list[tuple[float, int, int]]) -> bool:
        """직각으로 만나는 두 선 사이를 잇는지. 목차의 점선이나 글자의 획은 떠 있다"""
        at, start, end = line
        met = [
            x
            for x, low, high in crossing
            if start - DOT_GAP <= x <= end + DOT_GAP and low - RULE_SNAP <= at <= high + RULE_SNAP
        ]
        return bool(met) and max(met) - min(met) >= RULE_LENGTH

    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    found = []
    for across, crossing in ((True, solid[1]), (False, solid[0])):
        long, thin = (stats[:, 2], stats[:, 3]) if across else (stats[:, 3], stats[:, 2])
        dots = (long <= DOT_LONG) & (thin <= DOT_THIN)
        gap = np.ones((1, DOT_GAP) if across else (DOT_GAP, 1), np.uint8)
        joined = cv2.morphologyEx(dots[labels].astype(np.uint8), cv2.MORPH_CLOSE, gap)
        found.append([line for line in _long(joined, across) if joins(line, crossing)])
    return found


def _snapped[T](lines: list[tuple[float, T]], slack: float) -> list[tuple[float, T]]:
    """slack 안쪽으로 어긋난 자리를 같게. 끊겨서 따로 찾은 한 선이 같은 자리에 놓여야 같은 칸의
    글이 같은 칸으로 묶인다"""
    snapped: list[tuple[float, T]] = []
    for at, line in sorted(lines, key=lambda item: item[0]):
        near = snapped and at - snapped[-1][0] <= slack
        snapped.append((snapped[-1][0] if near else at, line))
    return snapped


def reading_order(boxes: list[Box], grid: Grid, amounts: Collection[int] = ()) -> list[list[int]]:
    """자리의 번호를 줄마다 모아 읽는 차례로. 단으로 나뉜 쪽은 단마다, 표는 칸마다 모아 읽는다.
    amounts: 금액이 적힌 자리"""
    cells: dict[Cell | None, list[int]] = {}
    for i, box in enumerate(boxes):
        cells.setdefault(grid.cell(grid.row(box.y), box.x, box.y), []).append(i)
    free = cells.pop(None, [])
    # 표는 통째로 한 자리로 놓고 차례를 정한 다음 칸의 줄들로 바꾼다
    tables = _tables([cell for cell in cells if cell], grid)
    areas = [*boxes, *(_around(table) for table in tables)]
    inside = {
        len(boxes) + n: [
            row
            for group in _level_cells(boxes, table, cells, amounts)
            for row in _rows(boxes, [i for cell in group for i in cells[cell]])
        ]
        for n, table in enumerate(tables)
    }
    ruled = _ruled_gutter(grid)
    # 줄 친 노트의 첫 줄은 머리글이 아니라 단의 첫 줄이다
    head, body, foot = _margins(areas, free, list(inside)) if ruled is None else ([], free, [])
    # 쪽을 가로지르는 선은 걸친 줄처럼 쪽을 위아래로 나눈다
    span = max(map(_right, areas), default=0) - min(map(_left, areas), default=0)
    for y, left, right in grid.rules(RULE_ACROSS * span):
        inside[len(areas)] = []
        areas.append(Box((left + right) / 2, y, right - left, 0))
    ordered = [*head, *_by_column(areas, body, list(inside), ruled), *foot]
    return [row for line in ordered for row in inside.get(line[0], [line])]


def _ruled_gutter(grid: Grid) -> float | None:
    """줄 친 노트를 두 단으로 나눈 자리. 노트에는 짧은 항목을 적어 글만으로는 표와 가릴 수 없지만,
    줄은 같은 간격으로 그어져 있고 단마다 같은 자리에서 끝난다. 왼쪽 끝은 글에 가려 들쭉날쭉하다"""
    ends = _snapped([(right, (y, left)) for y, left, right in grid.rules(0)], RULE_SNAP)
    columns = [
        (end, [line for _, line in lines]) for end, lines in groupby(ends, lambda item: item[0])
    ]
    columns = [(end, lines) for end, lines in columns if _evenly_ruled({y for y, _ in lines})]
    if len(columns) != 2:
        return None
    (end, _), (_, right) = columns
    start = min(left for _, left in right)
    # 표의 가로선은 오른쪽 끝까지 이어진다. 노트에 붙인 그림의 선은 단 사이를 넘기도 한다
    return (end + start) / 2 if start > end else None


def _evenly_ruled(heights: set[float]) -> bool:
    if len(heights) < RULED_LINES:
        return False
    gaps = [below - above for above, below in pairwise(sorted(heights))]
    usual = median(gaps)
    return sum(abs(gap - usual) <= RULE_SNAP for gap in gaps) >= RULED_EVEN * len(gaps)


def _margins(
    boxes: list[Box], free: list[int], tables: list[int]
) -> tuple[list[list[int]], list[int], list[list[int]]]:
    """(맨 윗줄, 가운데 자리들, 맨 아랫줄). 양쪽 끝에 찍힌 머리글·바닥글이 단의 글로 읽히지 않게,
    본문에서 떨어진 한 줄을 떼어 둔다"""
    head: list[list[int]] = []
    foot: list[list[int]] = []
    for line, below in ((head, 1), (foot, -1)):
        ordered = _rows(boxes, free)[::below]
        if len(ordered) < 3:
            break
        edge, rest = ordered[0], [boxes[i] for i in [*free, *tables] if i not in ordered[0]]
        height = median(boxes[i].height for i in edge)
        gap = min(
            below * (b.y - boxes[i].y) - (b.height + boxes[i].height) / 2
            for i in edge
            for b in rest
        )
        if gap > MARGIN_GAP * height:
            line.append(edge)
            free = [i for i in free if i not in edge]
    return head, free, foot


def _tables(cells: list[Cell], grid: Grid) -> list[list[Cell]]:
    """맞닿은 칸끼리 표로. cells에는 글이 있는 칸만 있으므로, 빈 칸을 사이에 둔 칸은 이어진 선으로
    묶는다. 칸은 행의 왼쪽부터. Grid는 높이를 아래에서 재므로 bottom이 그림에서는 위쪽이다"""
    frames = grid.frames(RULE_SNAP)
    drawn = {
        cell: {
            n
            for n, frame in enumerate(frames)
            for x, low, high in frame
            if x == cell.left and low <= cell.top and high >= cell.bottom
        }
        for cell in cells
    }

    def touch(a: Cell, b: Cell) -> bool:
        return bool(drawn[a] & drawn[b]) or (
            max(a.left, b.left) - min(a.right, b.right) <= RULE_SNAP
            and max(a.bottom, b.bottom) - min(a.top, b.top) <= RULE_SNAP
        )

    tables: list[list[Cell]] = []
    for cell in cells:
        near = [table for table in tables if any(touch(cell, other) for other in table)]
        tables = [table for table in tables if table not in near]
        tables.append([cell, *(other for table in near for other in table)])
    return [sorted(table, key=lambda cell: (cell.bottom, cell.left)) for table in tables]


def _level_cells(
    boxes: list[Box],
    table: list[Cell],
    cells: dict[Cell | None, list[int]],
    amounts: Collection[int],
) -> list[list[Cell]]:
    """함께 줄마다 읽을 칸끼리. 예산서는 한 칸에 금액을 여러 줄 적고 옆 칸의 같은 높이에 견줄 금액을
    적으므로, 칸마다 읽으면 어느 줄의 금액인지 알 수 없다. 나머지 칸은 하나씩 읽는다"""
    rows = {cell: _rows(boxes, cells[cell]) for cell in table}
    figures = dict.fromkeys(  # 차례를 지키는 집합
        cell for cell in table if all(any(i in amounts for i in r) for r in rows[cell])
    )
    names = [cell for cell in table if cell not in figures]

    def overlap(a: Cell, b: Cell) -> bool:
        """높이가 겹치는지"""
        return max(a.bottom, b.bottom) < min(a.top, b.top)

    def level(a: int, b: int) -> bool:
        return abs(boxes[a].y - boxes[b].y) < SAME_ROW * min(boxes[a].height, boxes[b].height)

    def named(cell: Cell, group: list[Cell]) -> bool:
        """금액의 이름인지. 다음 줄로 넘어간 글과 세로로 쓴 낱말은 줄마다 떼지 않는다"""
        lines = [row[0] for other in group if other in figures for row in rows[other]]
        lines = [line for line in lines if cell.bottom < boxes[line].y < cell.top]
        if not lines:
            return False
        first = min(lines, key=lambda line: boxes[line].y)
        matched = [row for row in rows[cell] if any(level(row[0], line) for line in lines)]
        if not level(rows[cell][0][0], first) and len(matched) < 2:
            return False
        if len(rows[cell]) == 1:
            return True
        widths = [sum(boxes[i].width for i in row) for row in rows[cell]]
        upright = all(
            width < ONE_CHAR * boxes[row[0]].height
            for width, row in zip(widths, rows[cell], strict=True)
        )
        return not upright and max(widths[:-1]) < CELL_FULL * (cell.right - cell.left)

    def between(a: Cell, b: Cell) -> list[Cell]:
        """사이의 같은 높이에 있는 이름들"""
        left, right = sorted((a, b), key=lambda cell: cell.left)
        return [
            cell
            for cell in names
            if left.right <= cell.left
            and cell.right <= right.left
            and overlap(cell, a)
            and overlap(cell, b)
        ]

    def apart(a: Cell, b: Cell) -> bool:
        """사이에 따로 읽을 이름이 있는지. 그 너머의 금액은 다른 이름의 것이다"""
        return any(not named(cell, [a, b]) for cell in between(a, b))

    alone = [cell for cell in names if not named(cell, [c for c in figures if overlap(cell, c)])]

    def severed(a: Cell, b: Cell) -> bool:
        """묶으면 따로 읽을 이름이 놓인 행의 경계를 넘는지. 넘으면 금액이 제 이름보다 먼저 나온다"""
        bottom, top = min(a.bottom, b.bottom), max(a.top, b.top)
        if (a.bottom, a.top) == (b.bottom, b.top) and not between(a, b):
            return False  # 같은 행의 옆 칸
        return any(
            cell.bottom < top
            and bottom < cell.top
            and not (cell.bottom <= bottom and top <= cell.top)
            for cell in alone
        )

    def linked(a: Cell, b: Cell) -> bool:
        return overlap(a, b) and not apart(a, b) and not severed(a, b)

    def paired(a: Cell, b: Cell) -> bool:
        """높이가 겹치는 곳의 줄이 모두 나란한지"""
        low, high = max(a.bottom, b.bottom), min(a.top, b.top)
        few, many = sorted(
            ([row[0] for row in rows[c] if low < boxes[row[0]].y < high] for c in (a, b)), key=len
        )
        return bool(few) and all(any(level(i, j) for j in many) for i in few) and linked(a, b)

    def joined(groups: list[list[Cell]], cell: Cell, near: list[list[Cell]]) -> list[list[Cell]]:
        """칸이 걸친 묶음들을 하나로"""
        rest = [group for group in groups if group not in near]
        return [*rest, [*(other for group in near for other in group), cell]]

    # 여러 행을 합쳤거나 스캔에서 행 사이의 선이 사라진 칸은 옆 칸들과 높이가 다르다
    groups: list[list[Cell]] = []
    for cell in figures:
        near = [group for group in groups if any(paired(cell, other) for other in group)]
        groups = joined(groups, cell, near)
    groups = [group for group in groups if sum(len(rows[cell]) > 1 for cell in group) > 1]

    for cell in names:
        near = [group for group in groups if named(cell, [c for c in group if linked(cell, c)])]
        groups = joined(groups, cell, near) if near else groups
    together = {cell: sorted(group, key=table.index) for group in groups for cell in group}
    return [
        together.get(cell, [cell])
        for cell in table
        if cell not in together or cell == together[cell][0]
    ]


def _is_amount(chars: Sequence[Char]) -> bool:
    text = "".join(char.text for char in chars)
    figures = sum(char.isdigit() or char in ",." for char in text)
    return any(map(str.isdigit, text)) and figures > len(text) / 2


def _around(cells: list[Cell]) -> Box:
    left, right = min(cell.left for cell in cells), max(cell.right for cell in cells)
    top, bottom = min(cell.bottom for cell in cells), max(cell.top for cell in cells)
    return Box((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)


def _by_column(
    boxes: list[Box], free: list[int], tables: list[int], ruled: float | None = None
) -> list[list[int]]:
    """줄들을 읽는 차례로. 두 단에 걸친 제목·문단·표는 쪽을 위아래로 나누고, 그 사이마다 왼쪽 단을
    다 읽고 오른쪽 단을 읽는다. 세 단은 나눈 쪽을 다시 나눈다.
    ruled: 이미 아는 단 사이"""
    placed = [(min(_top(boxes[i]) for i in row), 0.0, row) for row in _rows(boxes, free)]
    # 나란한 표는 왼쪽부터
    for top, table in _snapped([(_top(boxes[i]), i) for i in tables], TABLE_SNAP):
        placed.append((top, _left(boxes[table]), [table]))
    lines = [line for _, _, line in sorted(placed, key=lambda item: item[:2])]
    gutter = _gutter(boxes, free, tables) if ruled is None else ruled
    if gutter is None:
        return lines
    found: list[list[int]] = []
    for sides in _bands(boxes, [*free, *tables], gutter):
        for side in sides:
            kept = set(side)
            found += _by_column(
                boxes, [i for i in free if i in kept], [i for i in tables if i in kept]
            )
    return found


def _bands(boxes: list[Box], inside: list[int], x: float) -> list[tuple[list[int], ...]]:
    """x에 걸친 자리들로 쪽을 위아래로 나눈다. 걸친 것은 (자리들,), 그 사이는 (왼쪽, 오른쪽).
    걸치지 않아도 나란하지 않으면 (자리들,)"""
    crossing = [boxes[i] for i in inside if _crosses(boxes[i], x)]

    def across(box: Box) -> bool:  # 걸친 줄에서 떨어져 나온 자리도 그 줄과 함께 둔다
        return box in crossing or any(
            abs(box.y - c.y) < SAME_ROW * min(box.height, c.height) for c in crossing
        )

    bands: list[tuple[list[int], ...]] = []
    for whole, group in groupby(
        sorted(inside, key=lambda i: boxes[i].y), lambda i: across(boxes[i])
    ):
        band = list(group)
        left = [i for i in band if boxes[i].x < x]
        right = [i for i in band if boxes[i].x >= x]
        split = not whole and _beside([boxes[i] for i in left], [boxes[i] for i in right])
        bands.append((left, right) if split else (band,))
    return bands


def _beside(left: list[Box], right: list[Box]) -> bool:
    """좌우로 나란한지. 오른쪽 위와 왼쪽 아래에 엇갈려 놓인 글은 위에서 아래로 읽는다"""
    if not left or not right:
        return True  # 한쪽 단만 있다
    (top, bottom), (other_top, other_bottom) = (
        (min(map(_top, side)), max(box.y + box.height / 2 for box in side))
        for side in (left, right)
    )
    both = min(bottom, other_bottom) - max(top, other_top)
    return both > COLUMN_BOTH * min(bottom - top, other_bottom - other_top)


def _gutter(
    boxes: list[Box], free: list[int], tables: list[int], nested: bool = False
) -> float | None:
    """단 사이의 가로 자리. 단이 나뉘지 않았으면 None. 선 없는 표나 목차도 가운데가 비어 있으므로
    양쪽이 모두 줄글일 때만 단으로 본다.
    nested: 나눈 한쪽이 다시 나뉘는지 볼 때. 더 깊이는 보지 않는다 (네 단까지)"""
    if not 2 * COLUMN_LINES <= len(free) <= COLUMN_MAX_LINES:
        return None
    inside, lines = [*free, *tables], set(free)
    step = median(boxes[i].height for i in free) / 4
    left, right = min(_left(boxes[i]) for i in free), max(_right(boxes[i]) for i in free)
    candidates: dict[tuple[int, ...], float] = {}  # 자리들을 똑같이 나누면 같은 곳이다
    for n in range(1, int((right - left) / step)):
        x = left + n * step
        before = sum(boxes[i].x < x for i in inside)
        candidates.setdefault((before, *(i for i in inside if _crosses(boxes[i], x))), x)
    beside = []
    for x in candidates.values():
        pairs = [band for band in _bands(boxes, inside, x) if len(band) == 2 and all(band)]
        # 흩어진 몇 줄보다 길게 이어진 곳을 고르게 제곱한다
        beside.append((sum(sum(map(len, pair)) ** 2 for pair in pairs), x, pairs))
    # 나란한 자리가 많은 곳부터. 그곳이 표면 조금 비낀 다른 곳도 표의 일부다
    most = max((count for count, *_ in beside), default=0)
    for count, x, pairs in sorted(beside, key=lambda item: -item[0]):
        if count < COLUMN_BESIDE * most:
            break  # 긴 항목을 걸친 줄로 치고 짧은 항목만 남긴 자리다
        sides = [[i for pair in pairs for i in pair[at] if i in lines] for at in (0, 1)]
        if all(_is_column(boxes, side, nested) for side in sides):
            return None if _is_table(boxes, pairs) else x
    return None


def _is_table(boxes: list[Box], pairs: list[tuple[list[int], ...]]) -> bool:
    """선 없는 표인지. 표는 왼쪽 칸이 시작하는 높이에서 오른쪽 칸도 시작한다. 단이면 두 단의 문단이
    우연히만 나란히 시작한다"""
    together = total = 0
    for left, right in pairs:
        starts, others = _starts(boxes, left), _starts(boxes, right)
        total += len(starts)
        together += sum(
            any(abs(y - other) < TABLE_LEVEL * boxes[left[0]].height for other in others)
            for y in starts
        )
    return total >= TABLE_ROWS and together >= TABLE_SHARE * total


def _starts(boxes: list[Box], side: list[int]) -> list[float]:
    """문단이 시작하는 높이: 줄 사이가 보통보다 벌어진 곳의 아래 줄"""
    heights = [fmean(boxes[i].y for i in row) for row in _rows(boxes, side)]
    gaps = [below - above for above, below in pairwise(heights)]
    if not gaps:
        return []
    usual = sorted(gaps)[len(gaps) // 4]
    return [y for y, gap in zip(heights[1:], gaps, strict=True) if gap > PARAGRAPH_GAP * usual]


def _is_column(boxes: list[Box], side: list[int], nested: bool) -> bool:
    """줄글이면 단의 너비를 다 채운 줄이 많다. 표의 항목은 저마다 다른 곳에서 끝난다"""
    lines = [boxes[i] for i in side]
    if len(lines) < COLUMN_LINES:
        return False
    height = median(line.height for line in lines)
    end = max(_right(line) for line in lines)
    if end - min(_left(line) for line in lines) < COLUMN_WIDTH * height:
        return False
    full = sum(_right(line) > end - COLUMN_END * height for line in lines)
    if full >= COLUMN_FULL * len(lines):
        return True
    return not nested and _gutter(boxes, side, [], nested=True) is not None


def _rows(boxes: list[Box], inside: list[int]) -> list[list[int]]:
    """높이가 같은 자리끼리 줄로. 가로로 겹치면 높이가 비슷해도 다른 줄이다: 옆 칸의 글이 두 줄의
    가운데 높이에 있을 때 두 줄을 한 줄로 묶지 않는다"""
    found: list[list[int]] = []
    for i in sorted(inside, key=lambda i: boxes[i].y):
        row = found[-1] if found else []
        near = row and boxes[i].y - fmean(boxes[j].y for j in row) < SAME_ROW * min(
            boxes[j].height for j in [i, *row]
        )
        if near and not any(_overlap(boxes[i], boxes[j]) for j in row):
            row.append(i)
        else:
            found.append([i])
    return found


def _top(box: Box) -> float:
    return box.y - box.height / 2


def _left(box: Box) -> float:
    return box.x - box.width / 2


def _right(box: Box) -> float:
    return box.x + box.width / 2


def _crosses(box: Box, x: float) -> bool:
    slack = min(box.height, box.width) / 4  # 자리는 글보다 조금 넓다
    return _left(box) + slack < x < _right(box) - slack


def _overlap(a: Box, b: Box) -> bool:
    # 이웃한 자리는 넓힌 만큼(DET_GROW) 조금 겹칠 수 있다
    return (a.width + b.width) / 2 - abs(a.x - b.x) > min(a.height, b.height)
