"""파일을 다른 프로세스에서 읽는다. 오래 걸리면 그 프로세스를 끝내고 그 파일만 건너뛴다.

파서는 순수 파이썬과 C 확장(lxml, zlib)이 섞여 있어, 같은 프로세스에서는 멈춘 파싱을 밖에서 끊을
방법이 없다. 스레드는 죽일 수 없고, 시그널은 C 코드 안에서 늦게 닿는다. 그래서 파싱 전용 자식
프로세스를 두고 상한(Limits.max_seconds)을 넘으면 죽인다. 파서가 죽거나(segfault) 메모리가 모자라
커널이 죽여도 그 파일만 Unreadable이 되고 색인은 이어진다.

- 자식은 하나를 띄워 두고 파일마다 다시 쓴다 (파일마다 띄우면 파서를 매번 불러온다). 죽었으면 다음
  파일에서 새로 띄운다
- 주고받는 것은 한 줄에 JSON 하나다. 자식은 남이 올린 파일을 다루므로, 받는 쪽에서 코드를 실행할 수
  있는 pickle(multiprocessing)을 쓰지 않는다. multiprocessing은 자식에서 __main__도 다시 불러온다
- OCR은 쪽마다 1초쯤 걸려 파일 하나의 상한으로 잴 수 없다. 자식이 쪽마다 나아갔다고 알리면
  (readers.progress) 시간을 처음부터 다시 잰다
- 자식을 띄우지 못한 것은 파일 탓이 아니므로 Unreadable이 아니라 RuntimeError다. Unreadable이면
  파일마다 색인에서 지워 색인이 통째로 빈다
- 파서가 없는 .md·.txt는 이 프로세스에서 바로 읽는다
"""

from __future__ import annotations

import atexit
import faulthandler
import json
import os
import signal
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from playground.rag import readers
from playground.rag.chunking import Page
from playground.rag.readers import Limits, OcrUnavailable, Unreadable

START_FAILED = "파일을 읽는 프로세스를 띄우지 못했습니다"
START_SECONDS = 30  # 자식이 파이썬을 띄우고 준비를 알릴 때까지
ORPHAN_SECONDS = 5  # 부모가 먼저 죽어 끝낼 사람이 없으면 상한보다 이만큼 뒤에 스스로 끝난다

# 자식이 이름으로 알리고 부모가 같은 예외로 다시 낸다
ERRORS: dict[str, type[Exception]] = {
    e.__name__: e for e in (Unreadable, OcrUnavailable, FileNotFoundError, IsADirectoryError)
}


def read(path: Path, limits: Limits | None = None) -> list[Page]:
    """readers.read와 같되 max_seconds를 넘으면 Unreadable"""
    limits = limits or Limits.from_env()
    if not readers.needs_parser(path):
        return readers.read(path, limits)
    return _parser.read(path, limits)


class _Parser:
    """파싱 전용 자식 프로세스. 여러 스레드가 부르면 차례로 읽는다"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None

    def read(self, path: Path, limits: Limits) -> list[Page]:
        request = {"path": str(path.absolute()), "limits": asdict(limits)}
        with self._lock:
            process = self._running()
            answer, timed_out = self._exchange(process, request, limits.max_seconds)
            if timed_out:
                raise Unreadable(f"읽는 데 너무 오래 걸립니다 (상한 {limits.max_seconds:g}초)")
            if answer is None:
                raise Unreadable(f"파서가 비정상 종료했습니다 (종료 코드 {process.returncode})")
        if error := answer.get("error"):
            raise ERRORS[error](answer["message"])
        return [Page(text, number) for text, number in answer["pages"]]

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _running(self) -> subprocess.Popen[str]:
        if self._process is None or self._process.poll() is not None:
            self._stop()
            try:
                self._process = subprocess.Popen(
                    [sys.executable, "-m", __name__],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    encoding="ascii",
                )
            except OSError as e:
                # 그대로 두면 파이썬이 없다는 FileNotFoundError를 문서가 지워졌다는 뜻으로 읽는다
                raise RuntimeError(f"{START_FAILED} ({e})") from e
            ready, _ = self._exchange(self._process, None, START_SECONDS)
            if ready is None:
                raise RuntimeError(START_FAILED)
        return self._process

    def _exchange(
        self, process: subprocess.Popen[str], request: dict[str, Any] | None, seconds: float
    ) -> tuple[dict[str, Any] | None, bool]:
        """request를 보내고 (답, 시간이 넘었는지). 시간이 넘거나 자식이 죽으면 답이 None이다.
        나아갔다는 알림을 받을 때마다 시간을 다시 잰다"""
        while True:
            answer, timed_out = self._send_and_wait(process, request, seconds)
            if answer is None or "progress" not in answer:
                return answer, timed_out
            request = None

    def _send_and_wait(
        self, process: subprocess.Popen[str], request: dict[str, Any] | None, seconds: float
    ) -> tuple[dict[str, Any] | None, bool]:
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            process.kill()  # 답을 기다리던 readline이 파일 끝을 만나 깨어난다

        timer = threading.Timer(seconds, expire)
        timer.start()
        line = ""
        try:
            if request is not None:
                process.stdin.write(json.dumps(request) + "\n")
                process.stdin.flush()
            line = process.stdout.readline()
        except BrokenPipeError:
            pass  # 자식이 이미 죽었다
        finally:
            timer.cancel()
            timer.join()
            # 답을 다 받지 못했으면(Ctrl+C 포함) 늦게 온 답을 다음 파일의 답으로 읽지 않게 버린다
            if expired.is_set() or not line.endswith("\n"):
                self._stop()
        if expired.is_set() or not line.endswith("\n"):
            return None, expired.is_set()
        return json.loads(line), False

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        process.kill()
        process.wait()
        process.stdout.close()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass  # 보내지 못하고 남은 요청


_parser = _Parser()
atexit.register(_parser.close)


def _serve() -> None:
    """자식: 요청을 한 줄씩 받아 읽는다. 부모가 끝나면 입력이 닫혀 끝난다"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C는 부모가 받아 정리한다
    # 파서나 라이브러리가 print한 글이 답에 섞이지 않게, 답을 쓸 곳을 따로 두고 stdout은 stderr로
    answers = os.fdopen(os.dup(1), "w", encoding="ascii")
    os.dup2(2, 1)

    def send(answer: dict[str, Any]) -> None:
        answers.write(json.dumps(answer) + "\n")
        answers.flush()

    send({"ready": True})
    for line in sys.stdin:
        request = json.loads(line)
        limits = Limits(**request["limits"])
        seconds = limits.max_seconds + ORPHAN_SECONDS

        def progress(seconds: float = seconds) -> None:
            _die_after(seconds)
            send({"progress": True})

        readers.progress = progress
        _die_after(seconds)
        try:
            send(_answer(Path(request["path"]), limits))
        finally:
            _die_after(None)


def _die_after(seconds: float | None) -> None:
    """seconds 뒤에 이 프로세스를 끝낸다. C 코드 안에서 멈춰 있어도 끝난다. None이면 취소"""
    if hasattr(signal, "setitimer"):
        signal.signal(signal.SIGALRM, signal.SIG_DFL)  # 알람이 오면 OS가 끝낸다
        signal.setitimer(signal.ITIMER_REAL, seconds or 0)
    elif seconds is None:
        faulthandler.cancel_dump_traceback_later()
    else:  # Windows. 트레이스백을 만들다 죽기도 하지만 끝나는 것은 같다. 표준 오류로 나간다
        faulthandler.dump_traceback_later(seconds, exit=True)


def _answer(path: Path, limits: Limits) -> dict[str, Any]:
    try:
        return {"pages": [(page.text, page.number) for page in readers.read(path, limits)]}
    except tuple(ERRORS.values()) as e:
        return {"error": type(e).__name__, "message": str(e)}


if __name__ == "__main__":
    _serve()
