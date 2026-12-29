"""사용자가 올린 파일: 저장하고 바로 색인한다 (화면은 workflows/uploads.html).

- 기본은 파일만 저장하고 색인은 작업자가 뒤에서 한다(rag/upload_worker.py, 상태는 upload_state.py).
  깨진 파일은 색인할 때 알게 되므로 받은 뒤 failed로 남는다
- UPLOAD_INDEXING=direct나 Chroma면 요청 안에서 색인한다. 읽지 못하거나 실패하면 올리기 전으로
  되돌린다. Chroma는 한 폴더를 두 프로세스가 함께 쓸 수 없어 작업자를 따로 두지 못한다
- 사용자마다 폴더가 따로다(rag/homes.py). 권한(ACL)을 쓰면 올린 사람만 찾는다
- 색인은 증분 색인(index_events)과 같은 코드로 한다. 색인을 새로 만들었으면
  uv run rag-ingest uploads 로 다시 넣는다
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from playground.rag import index_events, opensearch, store, upload_state
from playground.rag.homes import home, root
from playground.rag.index_events import FileEvent
from playground.rag.readers import READERS, Unreadable, supported

log = logging.getLogger(__name__)

# 윈도우에서 파일 이름으로 쓸 수 없거나 다른 뜻인 것 (a.md:b는 숨은 스트림, CON은 장치)
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]|^\.|[. ]$')
_DEVICE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.IGNORECASE)
UNREADABLE = "읽을 수 없는 파일입니다 (깨졌거나, 암호가 있거나, 너무 큼)"
# 이보다 오래 시작하지 않으면 작업자가 꺼졌을 수 있다고 알린다
SLOW_SECONDS = 20
_MAX_NAME = 200  # UTF-8 바이트. 파일 시스템의 상한은 대개 255

# 파일을 바꾸고 색인하는 동안 같은 파일을 또 바꾸지 못하게 한다. 임베딩도 어차피 하나씩 돈다
_lock = threading.Lock()


class InvalidName(ValueError):
    """받을 수 없는 이름이나 형식. 메시지는 사람이 읽을 이유"""


class AlreadyExists(Exception):
    """같은 이름의 파일이 이미 있다"""


def queued() -> bool:
    """큐로 색인하는지. 함께 쓸 수 없는 설정이면 ValueError"""
    default = "queue" if opensearch.url() else "direct"
    how = os.getenv("UPLOAD_INDEXING") or default
    if how not in ("queue", "direct"):
        raise ValueError(f"UPLOAD_INDEXING은 queue나 direct여야 합니다: {how}")
    if how == "queue" and not opensearch.url():
        raise ValueError("UPLOAD_INDEXING=queue는 OpenSearch에서만 됩니다 (SEARCH_DB=opensearch)")
    return how == "queue"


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


def put(user: str | None, name: str, received: Path, replace: bool = False) -> upload_state.State:
    """받은 파일을 저장하고 색인한다. 큐를 쓰면 색인을 맡기기만 하고 queued를 돌려준다.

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
        return _change(path, received)


def remove(user: str | None, name: str) -> bool:
    """user가 올린 파일을 색인과 폴더에서 지운다. 없으면 False"""
    folder = root() / home(user)
    name = check_name(name)
    with _lock:
        same = _same_name(folder, name) if folder.is_dir() else None
        if same:
            _change(folder / same, None)
        return same is not None


def retry(user: str | None, name: str) -> bool:
    """이미 올린 파일을 다시 색인한다. 없으면 False"""
    path = root() / home(user) / check_name(name)
    if not path.is_file():
        return False
    source = _source(path)
    version = upload_state.ready(source)
    if not queued():
        index(source, version)
    return True


def original(user: str | None, label: str) -> Path | None:
    """출처가 label인, user가 올린 파일. 아직 색인하지 않았거나 색인하지 못한 파일도 찾는다"""
    path = root() / home(user) / label.rpartition("/")[2]
    return path if _label(path) == label and path.is_file() else None


def _change(path: Path, new: Path | None) -> upload_state.State:
    """path를 new로 바꾸고(None이면 지우고) 색인하거나 색인을 맡긴다"""
    if not queued():
        _change_now(path, new)
        return "done"
    source = _source(path)
    upload_state.begin(source)
    if new:
        os.replace(new, path)
    else:
        path.unlink(missing_ok=True)
        # 밀려 있어도 지운 파일은 바로 검색에서 빠지게 한다. 작업자가 지금 그 파일을 색인하고 있으면
        # 도로 들어갈 수 있어, 맡긴 일이 한 번 더 지운다
        try:
            store.remove_source(source, root().as_posix())
        except Exception as e:
            log.warning("지운 파일을 색인에서 바로 빼지 못했습니다: %s", type(e).__name__)
    upload_state.ready(source)
    return "queued"


def index(source: str, version: int) -> index_events.Outcome:
    """올린 파일 하나를 지금 폴더에 있는 대로 색인하고 상태를 남긴다 (작업자가 부른다)"""
    # 예전에 쓰다 실패했으면 내용이 같아 보여도 구절이 다를 수 있어 늘 다시 색인한다. 끝난 일을
    # 또 하는 것은 claim이 막는다
    outcome = _index(root() / source, force=True)
    if outcome == "deleted":
        upload_state.forget(source, version)
    elif outcome == "unreadable":
        upload_state.finish(source, version, "failed", UNREADABLE)
    else:
        chunks = store.chunk_count(source, root().as_posix())
        upload_state.finish(source, version, "done", chunks=chunks)
    return outcome


def _change_now(path: Path, new: Path | None) -> None:
    """path를 바꾸고 색인한다. 실패하면 둘 다 되돌린다"""
    with incoming() as backup:
        if path.exists():
            os.replace(path, backup)
        try:
            if new:
                os.replace(new, path)
            if _index(path) == "unreadable":
                raise Unreadable(UNREADABLE)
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
    source = _source(path)
    version = upload_state.begin(source)
    if new:
        chunks = store.chunk_count(source, root().as_posix())
        upload_state.finish(source, version, "done", chunks=chunks)
    else:
        upload_state.forget(source, version)


def files(user: str | None) -> list[dict]:
    """user가 올린 파일. 최근에 올린 것부터"""
    folder = root() / home(user)
    found = [(p, p.stat()) for p in folder.glob("*") if p.is_file()] if folder.is_dir() else []
    states = upload_state.of(folder.name)
    return [
        {
            "name": p.name,
            "path": _label(p),
            "size": stat.st_size,
            "uploaded_at": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
            **_progress(states.get(p.name)),
        }
        for p, stat in sorted(found, key=lambda f: (-f[1].st_mtime, f[0].name))
    ]


def _progress(row: dict | None) -> dict:
    if row is None:  # 상태를 남기기 전에 올린 파일
        return {"state": "done", "reason": None, "chunks": None, "slow": False}
    slow = row["state"] == "queued" and time.time() - row["updated_at"] > SLOW_SECONDS
    return {"state": row["state"], "reason": row["reason"], "chunks": row["chunks"], "slow": slow}


def _same_name(folder: Path, name: str) -> str | None:
    """대소문자만 다른 이름은 같은 파일로 본다 (윈도우·맥의 파일 시스템처럼)"""
    return next((p.name for p in folder.iterdir() if p.name.casefold() == name.casefold()), None)


def _source(path: Path) -> str:
    return path.relative_to(root()).as_posix()


def _label(path: Path) -> str:
    return store.label(root().as_posix(), _source(path))


def _index(path: Path, force: bool = False) -> index_events.Outcome:
    # sync: 지금 폴더에 있는 대로 맞춘다. 파일이 없으면 색인에서 뺀다
    with closing(index_events.connect(index_events.index_db())) as conn:
        return index_events.apply(FileEvent("sync", _source(path), 0), root(), conn, force=force)
