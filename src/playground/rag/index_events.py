"""파일 변경 이벤트 하나를 색인에 반영한다. Kafka와 상관없는 부분 (작업자는 rag/index_worker.py).

이벤트 (JSON, Kafka key = source)
    {"type": "upsert", "source": "policies/leave.md", "version": 7}   # 올림·고침
    {"type": "delete", "source": "policies/leave.md", "version": 8}   # 지움
    {"type": "sync",   "source": "policies/leave.md", "version": 0}   # 맞춰 보기 (version 무시)
    이동은 옛 경로 delete + 새 경로 upsert 두 이벤트다. key가 달라 둘의 순서는 정해지지 않는다

- 이벤트는 "이 파일을 다시 보라"는 신호다. 내용은 이벤트가 아니라 지금 폴더에서 읽는다.
  upsert인데 파일이 없으면 그사이 지워진 것이니 delete처럼 색인에서 뺀다
- version은 파일마다 커지는 번호(드라이브의 리비전, 여기서는 보낸 시각 ns)다. 파일마다
  마지막으로 반영한 version을 장부(SQLite)에 남기고, 그보다 크지 않은 이벤트는 건너뛴다.
  같은 이벤트가 두 번 와도(최소 한 번 전달) 결과가 같고, 늦게 온 옛 이벤트가 새 상태를 덮지
  않는다. 지운 파일도 장부에 남겨(fingerprint = NULL) 늦게 온 옛 upsert가 되살리지 못하게 한다
- 내용과 청크 설정이 그대로면 다시 임베딩하지 않는다. 비교는 장부가 아니라 청크에 함께 저장한
  fingerprint로 한다. 장부는 색인보다 늦게 쓰므로 그사이 실패하면 장부가 옛 내용을 가리킬 수 있다
- 색인을 바꾼 뒤에 장부를 쓴다. 그사이 죽으면 같은 이벤트가 다시 와 한 번 더 반영할 뿐이다

맞춰 보기 (drift, rag-index-reconcile)
- 이벤트를 잃으면(파일 서비스가 못 보냄, 메시지가 DLQ로 감) 색인은 폴더와 계속 어긋난다.
  폴더와 색인(장부가 아니라 검색이 실제로 보는 것)을 비교해 어긋난 파일을 찾는다
- 고칠 때도 같은 토픽에 sync 이벤트를 넣는다. key가 source라 그 파일의 다른 이벤트와 순서가
  지켜진다(작업자와 동시에 같은 파일을 고치지 않는다). sync는 version을 보지 않고 지금 폴더
  상태를 반영하며 장부의 version은 그대로 둔다. 파일 서비스의 다음 이벤트가 stale로 걸리지 않게
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from playground.rag import store
from playground.rag.chunking import Page, chunk_pages
from playground.rag.isolated import read
from playground.rag.readers import Unreadable, supported

Kind = Literal["upsert", "delete", "sync"]
KINDS: tuple[Kind, ...] = ("upsert", "delete", "sync")
# indexed: 새로 임베딩함, unchanged: 내용이 같아 건너뜀, deleted: 색인에서 뺌,
# stale: 이미 같거나 새 version을 반영함, ignored: 색인하지 않는 파일 종류,
# unreadable: 깨짐·암호·상한 초과·폴더 밖 링크로 읽지 못함 (옛 내용으로 답하지 않게 색인에서 뺀다)
Outcome = Literal["indexed", "unchanged", "deleted", "stale", "ignored", "unreadable"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS indexed (
    folder TEXT NOT NULL,
    source TEXT NOT NULL,
    version INTEGER NOT NULL,   -- 마지막으로 반영한 이벤트의 version
    fingerprint TEXT,           -- 내용 + 청크 설정의 해시 (기록용). NULL이면 지운 파일
    updated_at TEXT NOT NULL,
    PRIMARY KEY (folder, source)
);
"""


@dataclass(frozen=True)
class FileEvent:
    type: Kind
    source: str  # 색인 폴더 기준 상대 경로 (posix)
    version: int

    @classmethod
    def parse(cls, message: Any) -> FileEvent:
        """메시지를 검사해 이벤트로 바꾼다. 잘못된 메시지는 ValueError (작업자는 DLQ로 옮긴다)"""
        if not isinstance(message, dict):
            raise ValueError("이벤트는 JSON 객체여야 합니다")
        kind, source, version = (message.get(k) for k in ("type", "source", "version"))
        if kind not in KINDS:
            raise ValueError(f"모르는 이벤트 종류: {kind!r}")
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise ValueError(f"version은 0 이상의 정수여야 합니다: {version!r}")
        return cls(kind, _relative(source), version)

    def to_message(self) -> dict[str, Any]:
        return {"type": self.type, "source": self.source, "version": self.version}


def _relative(source: Any) -> str:
    """폴더 밖을 가리킬 수 없는 상대 경로만 받는다 (../, 절대 경로, 역슬래시 금지)"""
    path = PurePosixPath(source) if isinstance(source, str) and source else None
    if path is None or "\\" in source or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"source는 폴더 안의 상대 경로여야 합니다: {source!r}")
    return path.as_posix()


def index_db() -> str:
    return os.getenv("INDEX_DB", ".index.db")


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def apply(
    event: FileEvent,
    folder: Path,
    conn: sqlite3.Connection,
    size: int = 400,
    overlap: int = 80,
    force: bool = False,
) -> Outcome:
    """이벤트 하나를 색인과 장부에 반영하고, 무엇을 했는지 돌려준다.

    force: 내용이 같아도 다시 색인한다 (색인하다 실패해 구절만 바뀌었을 수 있을 때)
    """
    root = folder.resolve()
    key = root.as_posix()
    if not supported(event.source):
        return "ignored"
    last = conn.execute(
        "SELECT version, fingerprint FROM indexed WHERE folder = ? AND source = ?",
        (key, event.source),
    ).fetchone()
    if event.type != "sync" and last and last["version"] >= event.version:
        return "stale"
    # sync는 장부의 version을 바꾸지 않는다. 처음 보는 파일이면 -1(어떤 이벤트보다 옛것)
    version = event.version if event.type != "sync" else (last["version"] if last else -1)

    outcome: Outcome = "deleted"
    try:
        pages = _read(root, event.source) if event.type != "delete" else None
    except Unreadable:
        pages, outcome = None, "unreadable"
    if pages is None:
        # 장부에는 지운 파일처럼 남는다. 고친 파일은 더 큰 version으로 다시 온다
        store.remove_source(event.source, key)
        _record(conn, key, event.source, version, None)
        return outcome

    fp = fingerprint(pages, size, overlap)
    if not force and store.source_fingerprint(event.source, key) == fp:
        _record(conn, key, event.source, version, fp)
        return "unchanged"
    chunks = chunk_pages(pages, event.source, size, overlap)
    extra = {"size": size, "overlap": overlap, "fingerprint": fp}
    store.replace_source(event.source, chunks, folder=key, extra=extra)
    _record(conn, key, event.source, version, fp)
    return "indexed"


def _read(root: Path, source: str) -> list[Page] | None:
    """폴더 안의 파일 내용. 없으면 None. 읽을 수 없거나 링크로 폴더 밖을 가리키면 Unreadable.
    폴더 밖 링크도 깨진 파일처럼 다뤄야 그 경로의 옛 청크가 빠진다(밖의 파일은 읽지 않는다)"""
    path = (root / source).resolve()
    if not path.is_relative_to(root):
        raise Unreadable("폴더 밖을 가리키는 링크입니다")
    try:
        return read(root / source)  # 형식은 링크가 가리킨 이름이 아니라 이벤트의 이름으로 정한다
    except (FileNotFoundError, IsADirectoryError):
        return None


def fingerprint(pages: list[Page], size: int, overlap: int) -> str:
    # 청크 설정이 바뀌면 내용이 같아도 다시 쪼개야 하므로 함께 넣는다.
    # 색인하는 방식이 바뀌었을 때도 다시 한다
    text = "\f".join(p.text if p.number is None else f"{p.number}\n{p.text}" for p in pages)
    paged = any(p.number is not None for p in pages)
    method = f":{PAGED_CHUNKING}" if paged else ""
    return hashlib.sha256(f"{size}:{overlap}:v{INDEXING}{method}\n{text}".encode()).hexdigest()


# 모든 문서의 색인 방식이 바뀌면 올린다. 2: 구절도 임베딩하기
INDEXING = 2

# 쪽 있는 문서(PDF)를 쪼개는 방식이 바뀌면 올린다. fingerprint가 바뀌어 증분 색인과 맞춰 보기가
# 내용이 같은 PDF도 다시 쪼갠다. 2: 쪽을 이어 쪼개기 (청크가 쪽을 넘는다)
PAGED_CHUNKING = 2


def _record(
    conn: sqlite3.Connection, folder: str, source: str, version: int, fp: str | None
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO indexed (folder, source, version, fingerprint, updated_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (folder, source) DO UPDATE SET"
            " version = excluded.version, fingerprint = excluded.fingerprint,"
            " updated_at = excluded.updated_at",
            (folder, source, version, fp, datetime.now(UTC).isoformat()),
        )


# 맞춰 보기 (drift)

Reason = Literal["missing", "changed", "gone", "unreadable"]
REASONS: dict[Reason, str] = {
    "missing": "폴더에 있는데 색인에 없음",
    "changed": "색인과 내용·청크 설정이 다름",
    "gone": "폴더에 없는데 색인에 남음",
    "unreadable": "읽을 수 없는데 색인에 남음",
}


@dataclass(frozen=True)
class Drift:
    source: str
    reason: Reason

    def __str__(self) -> str:
        return f"{self.source}: {REASONS[self.reason]}"


def drift(folder: Path, size: int = 400, overlap: int = 80) -> list[Drift]:
    """폴더와 색인이 어긋난 파일들 (source 순). 색인과 장부는 바꾸지 않는다.

    size·overlap은 작업자와 같아야 한다. 다르면 모든 파일이 changed로 나온다.
    파일을 읽어 fingerprint를 계산한다(파싱은 하지만 임베딩은 하지 않는다).
    """
    root = folder.resolve()
    indexed = store.fingerprints(root.as_posix())
    files = {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and supported(p)
    }
    found: list[Drift] = []
    # 색인한 경로는 순회에 없어도 직접 읽어 본다 (rglob은 디렉터리 링크 아래로 내려가지 않는다)
    for source in sorted(files | indexed.keys()):
        try:
            pages = _read(root, source)
        except Unreadable:  # 깨짐·암호·상한 초과·폴더 밖 링크. 색인에 없으면 그대로가 맞다
            if source in indexed:
                found.append(Drift(source, "unreadable"))
            continue
        if pages is None or not any(p.text.strip() for p in pages):
            # 없거나 빈 파일은 청크가 없는 것이 맞다
            if source in indexed:
                found.append(Drift(source, "gone"))
        elif source not in indexed:
            found.append(Drift(source, "missing"))
        elif indexed[source] != fingerprint(pages, size, overlap):
            found.append(Drift(source, "changed"))
    return found
