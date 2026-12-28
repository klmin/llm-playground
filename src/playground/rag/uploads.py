"""사용자가 올린 파일: 저장하고 바로 색인한다 (화면은 workflows/uploads.html).

- 읽을 수 있는 파일만 받는다. 읽지 못하거나 색인하다 실패하면 올리기 전으로 되돌린다
- 사용자마다 폴더가 따로다(rag/homes.py). 권한(ACL)을 쓰면 올린 사람만 찾는다
- 색인은 증분 색인(index_events)과 같은 코드로 한다. 색인을 새로 만들었으면
  uv run rag-ingest uploads 로 다시 넣는다
"""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from playground.rag import index_events, store
from playground.rag.homes import home, root
from playground.rag.index_events import FileEvent
from playground.rag.readers import READERS, Unreadable, supported

log = logging.getLogger(__name__)

# 윈도우에서 파일 이름으로 쓸 수 없거나 다른 뜻인 것 (a.md:b는 숨은 스트림, CON은 장치)
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]|^\.|[. ]$')
_DEVICE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.IGNORECASE)
_MAX_NAME = 200  # UTF-8 바이트. 파일 시스템의 상한은 대개 255

# 파일을 바꾸고 색인하는 동안 같은 파일을 또 바꾸지 못하게 한다. 임베딩도 어차피 하나씩 돈다
_lock = threading.Lock()


class InvalidName(ValueError):
    """받을 수 없는 이름이나 형식. 메시지는 사람이 읽을 이유"""


class AlreadyExists(Exception):
    """같은 이름의 파일이 이미 있다"""


def check_name(name: str) -> str:
    """저장할 이름. 폴더를 벗어나거나 색인하지 않는 형식이면 InvalidName"""
    name = unicodedata.normalize("NFC", name)  # 맥은 한글을 자모로 풀어 보낸다
    if not name or _FORBIDDEN.search(name) or _DEVICE.match(name):
        raise InvalidName("쓸 수 없는 파일 이름입니다")
    if len(name.encode()) > _MAX_NAME:
        raise InvalidName("파일 이름이 너무 깁니다")
    if not supported(name):
        raise InvalidName(f"받지 않는 형식입니다. 되는 형식: {' '.join(sorted(READERS))}")
    return name


@contextmanager
def incoming() -> Iterator[Path]:
    """받는 동안 쓸 임시 파일. 확장자가 없어 색인되지 않고, 끝나면 지운다"""
    root().mkdir(parents=True, exist_ok=True)
    path = root() / f".{uuid.uuid4().hex}"
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def put(user: str | None, name: str, received: Path, replace: bool = False) -> int:
    """받은 파일을 저장하고 색인한다. 돌려주는 값은 청크 수(0이면 글이 없는 파일).

    읽을 수 없으면 Unreadable, replace 없이 같은 이름이 있으면 AlreadyExists.
    """
    name = check_name(name)
    folder = root() / home(user)
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        name = _same_name(folder, name) or name
        path = folder / name
        if path.exists() and not replace:
            raise AlreadyExists(name)
        _change(path, received)
        return store.chunk_count(_source(path), root().as_posix())


def remove(user: str | None, name: str) -> bool:
    """user가 올린 파일을 색인과 폴더에서 지운다. 없으면 False"""
    folder = root() / home(user)
    name = check_name(name)
    with _lock:
        same = _same_name(folder, name) if folder.is_dir() else None
        if same:
            _change(folder / same, None)
        return same is not None


def _change(path: Path, new: Path | None) -> None:
    """path를 new로 바꾸고(None이면 지우고) 색인한다. 실패하면 둘 다 되돌린다"""
    with incoming() as backup:
        if path.exists():
            os.replace(path, backup)
        try:
            if new:
                os.replace(new, path)
            if _index(path) == "unreadable":
                raise Unreadable("읽을 수 없는 파일입니다 (깨졌거나, 암호가 있거나, 너무 큼)")
        except BaseException:
            if backup.exists():
                os.replace(backup, path)
            else:
                path.unlink(missing_ok=True)
            try:
                _index(path, force=True)
            except Exception as e:  # 검색 서버가 꺼졌으면 되돌리는 것도 실패한다
                log.error("색인을 되돌리지 못했습니다: %s", type(e).__name__)
            raise


def files(user: str | None) -> list[dict]:
    """user가 올린 파일. 최근에 올린 것부터"""
    folder = root() / home(user)
    found = [(p, p.stat()) for p in folder.glob("*") if p.is_file()] if folder.is_dir() else []
    return [
        {
            "name": p.name,
            "size": stat.st_size,
            "uploaded_at": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        }
        for p, stat in sorted(found, key=lambda f: (-f[1].st_mtime, f[0].name))
    ]


def _same_name(folder: Path, name: str) -> str | None:
    """대소문자만 다른 이름은 같은 파일로 본다 (윈도우·맥의 파일 시스템처럼)"""
    return next((p.name for p in folder.iterdir() if p.name.casefold() == name.casefold()), None)


def _source(path: Path) -> str:
    return path.relative_to(root()).as_posix()


def _index(path: Path, force: bool = False) -> index_events.Outcome:
    # sync: 지금 폴더에 있는 대로 맞춘다. 파일이 없으면 색인에서 뺀다
    with closing(index_events.connect(index_events.index_db())) as conn:
        return index_events.apply(FileEvent("sync", _source(path), 0), root(), conn, force=force)
