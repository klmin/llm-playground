"""올린 파일을 두는 곳과 그 주인 (rag/uploads.py가 쓰고, 색인과 권한이 주인을 알아본다).

uploads/                       # UPLOAD_DIR. 샘플 문서(data/docs)와 섞지 않는다
  kim-2f0a1b…/출장비.pdf         # 사용자마다 폴더가 따로라 이름이 같아도 덮어쓰지 않는다
  shared/메모.md                # 인증을 껐을 때. 주인이 없다
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

SHARED = "shared"


def root() -> Path:
    return Path(os.getenv("UPLOAD_DIR") or "uploads").resolve()


def home(user: str | None) -> str:
    """user의 폴더 이름. 읽을 수 있는 부분만으로는 다른 사용자와 겹칠 수 있어 해시를 붙인다"""
    if user is None:
        return SHARED
    readable = re.sub(r"[^\w-]+", "_", user)[:30]
    return f"{readable}-{hashlib.sha256(user.encode()).hexdigest()[:12]}"


def owner_of(folder: str, source: str) -> str | None:
    """folder에서 색인한 source의 주인(폴더 이름). 누가 올린 파일이 아니면 None.

    경로로 정하므로 올릴 때든 나중에 rag-ingest로 다시 색인할 때든 같다
    """
    path = Path(folder, source)
    if not path.is_relative_to(root()):
        return None
    owner = path.relative_to(root()).parts[0]
    return None if owner == SHARED else owner
