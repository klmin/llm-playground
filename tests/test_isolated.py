"""다른 프로세스에서 읽기: 시간 상한, 죽은 파서, 답의 짝 (모델·네트워크 없음)."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest
from docx import Document

from playground.rag import isolated, readers
from playground.rag.isolated import read
from playground.rag.readers import Limits, Unreadable
from test_pdf import write_stream_pdf

FIXTURES = Path(__file__).parent / "fixtures"
TRAVEL_PDF = FIXTURES / "travel.pdf"


@pytest.fixture
def slow_pdf(tmp_path) -> Path:
    """상한 안에서 몇 초 걸리는 PDF (글자 150만 개)"""
    content = b"BT /F1 10 Tf (" + b"a" * 1_500_000 + b") Tj ET"
    return write_stream_pdf(tmp_path / "slow.pdf", zlib.compress(content), "FlateDecode")


def pid() -> int:
    return isolated._parser._process.pid


def test_같은_프로세스에서_읽은_것과_같고_자식은_다시_쓴다(tmp_path):
    paths = [TRAVEL_PDF, FIXTURES / "handbook.pdf"]
    assert [read(p) for p in paths[:1]] == [readers.read(p) for p in paths[:1]]
    first = pid()
    assert [read(p) for p in paths] == [readers.read(p) for p in paths]
    doc = Document()
    doc.add_paragraph("줄바꿈과 따옴표 \"'\\ 이모지 🙂")
    doc.save(tmp_path / "가.docx")
    assert read(tmp_path / "가.docx") == readers.read(tmp_path / "가.docx")
    assert pid() == first != os.getpid()


def test_상대_경로는_지금_폴더에서_찾는다(tmp_path, monkeypatch):
    read(TRAVEL_PDF)  # 자식은 이미 다른 폴더에서 떠 있다
    (tmp_path / "a.pdf").write_bytes(TRAVEL_PDF.read_bytes())
    monkeypatch.chdir(tmp_path)
    assert len(read(Path("a.pdf"))) == 2


def test_시간이_넘으면_자식을_끝내고_다음_파일은_새_자식이_읽는다(slow_pdf):
    read(TRAVEL_PDF)
    before = pid()
    start = time.monotonic()
    with pytest.raises(Unreadable, match="너무 오래 걸립니다 \\(상한 0.3초\\)"):
        read(slow_pdf, Limits(max_seconds=0.3))
    assert time.monotonic() - start < 2
    with pytest.raises(ProcessLookupError):
        os.kill(before, 0)
    assert len(read(TRAVEL_PDF)) == 2
    assert pid() != before


def test_파서가_죽으면_그_파일만_읽지_못한다(slow_pdf):
    read(TRAVEL_PDF)
    threading.Timer(0.3, os.kill, (pid(), signal.SIGKILL)).start()
    with pytest.raises(Unreadable, match="비정상 종료했습니다 \\(종료 코드 -9\\)"):
        read(slow_pdf)
    assert len(read(TRAVEL_PDF)) == 2


def test_쉬는_동안_죽은_자식은_새로_띄운다():
    read(TRAVEL_PDF)
    os.kill(pid(), signal.SIGKILL)
    isolated._parser._process.wait()
    assert len(read(TRAVEL_PDF)) == 2


def test_답을_기다리다_멈추면_늦은_답을_다음_파일의_답으로_읽지_않는다(slow_pdf, monkeypatch):
    read(TRAVEL_PDF)
    process = isolated._parser._process

    class Interrupted:
        close = process.stdout.close

        def readline(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(process, "stdout", Interrupted())
    with pytest.raises(KeyboardInterrupt):
        read(slow_pdf)
    assert process.poll() is not None
    assert read(TRAVEL_PDF) == readers.read(TRAVEL_PDF)


def test_여러_스레드가_불러도_자기_파일의_답을_받는다(monkeypatch):
    paths = [TRAVEL_PDF, FIXTURES / "handbook.pdf"] * 4
    real, busy = isolated._Parser._exchange, threading.Lock()

    def alone(*args):
        assert busy.acquire(blocking=False), "답을 받기 전에 다른 요청을 보냈다"
        try:
            return real(*args)
        finally:
            busy.release()

    monkeypatch.setattr(isolated._Parser, "_exchange", alone)
    with ThreadPoolExecutor(8) as pool:
        assert [len(pages) for pages in pool.map(read, paths)] == [2, 3] * 4


def test_자식의_예외를_같은_예외로_낸다(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 garbage")
    (tmp_path / "dir.pdf").mkdir()
    with pytest.raises(Unreadable, match="PDF"):
        read(tmp_path / "broken.pdf")
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "gone.pdf")
    with pytest.raises(IsADirectoryError):
        read(tmp_path / "dir.pdf")
    with pytest.raises(Unreadable, match="쪽이 너무 많습니다"):  # 상한도 넘긴다
        read(TRAVEL_PDF, Limits(max_pages=1))


def test_파서가_없는_형식은_자식_없이_읽는다(tmp_path):
    isolated._parser.close()
    (tmp_path / "a.md").write_text("가나다", encoding="utf-8")
    assert read(tmp_path / "a.md", Limits(max_seconds=0)) == readers.read(tmp_path / "a.md")
    with pytest.raises(ValueError):
        read(tmp_path / "a.png")
    assert isolated._parser._process is None


SERVE = "from playground.rag import isolated, readers\n"


def serve(setup: str, path: Path, limits: Limits) -> subprocess.CompletedProcess[str]:
    """setup을 실행한 자식에게 요청 하나를 보내고 끝날 때까지 기다린다"""
    request = json.dumps({"path": str(path), "limits": asdict(limits)}) + "\n"
    return subprocess.run(
        [sys.executable, "-c", f"{SERVE}{setup}\nisolated._serve()"],
        input=request, capture_output=True, text=True, timeout=30,
    )


ORPHAN = "isolated.ORPHAN_SECONDS = 0"
# Windows에는 OS 타이머도 SIGALRM도 없다
NO_TIMER = f"{ORPHAN}; import signal; del signal.setitimer, signal.SIGALRM"


@pytest.mark.parametrize("setup", [ORPHAN, NO_TIMER])
def test_부모가_끝내지_못해도_자식은_상한_뒤에_스스로_끝난다(slow_pdf, setup):
    done = serve(setup, slow_pdf, Limits(max_seconds=0.3))
    # 타이머가 없으면 1이거나, 파이썬 3.12에서는 segfault이기도 하다
    assert done.returncode == -signal.SIGALRM if setup == ORPHAN else done.returncode != 0
    assert done.stdout.splitlines() == ['{"ready": true}']


@pytest.mark.parametrize("setup", [ORPHAN, NO_TIMER])
def test_다_읽고_쉬는_자식은_상한이_지나도_끝나지_않는다(setup):
    child = subprocess.Popen(
        [sys.executable, "-c", f"{SERVE}{setup}\nisolated._serve()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    with child:
        request = {"path": str(TRAVEL_PDF), "limits": asdict(Limits(max_seconds=1))}
        child.stdin.write(json.dumps(request) + "\n")
        child.stdin.flush()
        assert "ready" in child.stdout.readline() and "pages" in child.stdout.readline()
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=1.3)
        child.stdin.close()
        assert child.wait(timeout=10) == 0  # 부모가 입력을 닫으면 끝난다


def test_읽는_동안_출력한_글은_답에_섞이지_않는다():
    noisy = "real = readers.read\nreaders.read = lambda *a: print('잡음', flush=True) or real(*a)"
    done = serve(noisy, TRAVEL_PDF, Limits())
    assert done.returncode == 0 and "잡음" in done.stderr
    ready, answer = map(json.loads, done.stdout.splitlines())
    assert [number for _, number in answer["pages"]] == [1, 2]


# 쪽마다 0.4초 걸리는 OCR을 흉내 낸다. 자식이 스스로 끝나는 시간도 다시 재는지 보려고 줄인다
STEPS = """
import time
isolated.ORPHAN_SECONDS = 0.3
def slow(path, limits):
    for _ in range({steps}):
        readers.progress()
        time.sleep(0.4)
    return [readers.Page("끝")]
readers.read = slow
"""


@pytest.fixture
def stepping(monkeypatch):
    """느리지만 나아가는 자식을 쓰는 읽기 함수를 만든다"""
    parser = isolated._Parser()
    real = subprocess.Popen

    def make(steps: int):
        code = f"{SERVE}{STEPS.format(steps=steps)}\nisolated._serve()"
        monkeypatch.setattr(
            isolated.subprocess,
            "Popen",
            lambda args, **options: real([sys.executable, "-c", code], **options),
        )
        return parser.read

    yield make
    parser.close()


def test_나아가는_동안에는_시간을_다시_잰다(stepping):
    # 모두 1.6초로 상한보다 길지만 한 단계는 상한 안쪽이다
    assert stepping(4)(TRAVEL_PDF, Limits(max_seconds=1))[0].text == "끝"


def test_나아가다_멈추면_상한에_끝낸다(stepping):
    with pytest.raises(Unreadable, match="너무 오래"):
        stepping(4)(TRAVEL_PDF, Limits(max_seconds=0.2))


def test_OCR을_쓸_수_없는_것은_파일_탓이_아니다():
    broken = "def fail(*a): raise readers.OcrUnavailable('모델 없음')\nreaders.read = fail"
    _, answer = map(json.loads, serve(broken, TRAVEL_PDF, Limits()).stdout.splitlines())
    assert isolated.ERRORS[answer["error"]] is readers.OcrUnavailable
    assert not issubclass(readers.OcrUnavailable, Unreadable)
