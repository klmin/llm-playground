"""문서 권한(ACL): 사용자가 볼 수 있는 문서만 검색되게 한다.

드라이브처럼 권한의 원본은 색인 밖(여기서는 JSON 파일)에 두고, 검색할 때마다 사용자의 권한으로
범위(Scope)를 만들어 Chroma 조회에 거는 방식이다. 청크 메타데이터에 권한을 복사해 두지 않으므로
공유를 바꾸거나 그룹 구성원이 바뀌어도 다시 색인할 필요 없이 다음 검색부터 바로 반영된다.

    {
      "default": ["*"],                          # docs에 없는 문서를 볼 수 있는 대상
      "groups": {"hr": ["kim"], "dev": ["park"]},
      "docs": {"promotion-sample.md": ["group:hr", "lee"]}   # 색인 폴더 기준 상대 경로
    }

대상: "*"(누구나, 로그인하지 않은 사용자 포함), 사용자 이름, "group:<이름>".
ACL_PATH가 없으면 권한 검사를 하지 않는다(지금까지처럼 모든 문서). 있으면 사용자를 모를 때
(None) "*"에 열린 문서만 본다. 권한을 몰라서 다 보여 주는 쪽으로 열리지 않게 한다.
화면에서 올린 파일(rag/uploads.py)은 여기 적지 않아도 올린 사람만 본다.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playground.rag.homes import home

EVERYONE = "*"
GROUP = "group:"

# 지금 요청한 사용자. CLI는 --user로, 에이전트 도구(search_docs)는 이 값으로 검색 범위를 정한다.
# 도구 인자로 받지 않는 이유: 모델이 사용자를 바꿔 부를 수 있게 되면 권한이 무의미해진다
_current_user: ContextVar[str | None] = ContextVar("acl_user", default=None)
# 사용자가 이번 질문에 고른 파일들(출처 이름). None이면 고르지 않아 볼 수 있는 문서 전체에서 찾는다.
# 이것도 모델이 넓힐 수 없게 도구 인자로 받지 않는다
_chosen_files: ContextVar[Sequence[str] | None] = ContextVar("chosen_files", default=None)


@dataclass(frozen=True)
class Scope:
    """검색 범위. mode="in"이면 sources만, "nin"이면 sources를 뺀 나머지를 볼 수 있다.

    올린 파일(주인이 있는 문서)은 sources와 상관없이 주인(owner)만 본다.
    """

    mode: str
    sources: frozenset[str]
    owner: str | None = None

    @property
    def empty(self) -> bool:
        """볼 수 있는 문서가 하나도 없다 (Chroma에 빈 $in을 보내지 않고 바로 0건)."""
        return self.mode == "in" and not self.sources and self.owner is None

    def where(self) -> dict[str, Any]:
        """Chroma where 조건.

        올린 파일은 막을 목록을 만들지 않고 청크에 남긴 표시(store.replace_source)로 거른다.
        목록은 만든 뒤에 올라온 파일을 놓쳐 남에게 보일 수 있다.
        """
        mine = {"owner": self.owner or ""}  # 주인 이름은 비어 있지 않아 ""는 아무것도 맞지 않는다
        if self.mode == "in" and not self.sources:
            return mine
        public: dict[str, Any] = {"private": {"$ne": True}}  # 표시가 없는 청크도 맞는다
        if self.sources:
            public = {"$and": [public, {"source": {f"${self.mode}": sorted(self.sources)}}]}
        return public if self.owner is None else {"$or": [public, mine]}

    def allows(self, source: str, owner: str | None = None) -> bool:
        if owner is not None:
            return owner == self.owner
        return (source in self.sources) == (self.mode == "in")


@dataclass(frozen=True)
class Acl:
    default: frozenset[str]
    groups: Mapping[str, frozenset[str]]
    docs: Mapping[str, frozenset[str]]

    def principals(self, user: str | None) -> set[str]:
        """user가 해당하는 대상들: 누구나, 본인, 속한 그룹."""
        if user is None:
            return {EVERYONE}
        mine = {GROUP + g for g, members in self.groups.items() if user in members}
        return {EVERYONE, user, *mine}

    def scope(self, user: str | None) -> Scope:
        """user가 볼 수 있는 문서 범위.

        docs에 없는 문서는 default를 따른다. 색인된 문서 목록 없이 범위를 정하려고, 사용자가
        default에 해당하면 "막힌 문서를 뺀 나머지", 아니면 "허락된 문서만"으로 나타낸다.
        """
        owner = None if user is None else home(user)
        mine = self.principals(user)
        allowed = {source for source, who in self.docs.items() if who & mine}
        if self.default & mine:
            return Scope("nin", frozenset(set(self.docs) - allowed), owner)
        return Scope("in", frozenset(allowed), owner)


def parse(data: Any) -> Acl:
    """JSON 값을 Acl로. 모양이 틀리거나 없는 그룹을 가리키면 ValueError (조용히 열리지 않게)."""
    if not isinstance(data, dict):
        raise ValueError("ACL은 JSON 객체여야 합니다")
    unknown = set(data) - {"default", "groups", "docs"}
    if unknown:
        raise ValueError(f"ACL에 모르는 키가 있습니다: {sorted(unknown)}")
    groups = {name: _names(members, f"groups.{name}") for name, members in _object(data, "groups")}

    def targets(value: Any, where: str) -> frozenset[str]:
        names = _names(value, where)
        for name in names:
            if name.startswith(GROUP) and name.removeprefix(GROUP) not in groups:
                raise ValueError(f"{where}: 없는 그룹입니다: {name}")
        return names

    docs = {source: targets(who, f"docs.{source}") for source, who in _object(data, "docs")}
    return Acl(targets(data.get("default", []), "default"), groups, docs)


def _object(data: dict, key: str) -> list[tuple[str, Any]]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key}는 객체여야 합니다")
    return list(value.items())


def _names(value: Any, where: str) -> frozenset[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{where}는 이름(문자열) 목록이어야 합니다")
    return frozenset(value)


def load(path: str | Path | None = None) -> Acl | None:
    """ACL 파일(기본 ACL_PATH)을 읽는다. 경로가 없으면 None(권한 검사 안 함).

    권한이 바로 반영되게 검색할 때마다 읽는다. 연습용 파일 크기에서는 충분히 빠르다.
    경로를 줬는데 파일이 없으면 FileNotFoundError: 모든 문서가 열리는 쪽으로 넘어가지 않는다.
    """
    path = path or os.getenv("ACL_PATH")
    if not path:
        return None
    return parse(json.loads(Path(path).read_text(encoding="utf-8")))


def scope_for(user: str | None) -> Scope | None:
    """user의 검색 범위. ACL을 쓰지 않으면 None(제한 없음)."""
    acl = load()
    return acl.scope(user) if acl else None


def current_user() -> str | None:
    return _current_user.get()


@contextmanager
def acting_as(user: str | None) -> Iterator[None]:
    """이 안에서 하는 검색(에이전트 도구 포함)은 user의 권한으로 한다."""
    token = _current_user.set(user)
    try:
        yield
    finally:
        _current_user.reset(token)


def chosen_files() -> Sequence[str] | None:
    return _chosen_files.get()


@contextmanager
def choosing(files: Sequence[str] | None) -> Iterator[None]:
    """이 안에서 하는 에이전트의 검색은 files에서만 찾는다.

    None이면 바깥에서 고른 것을 그대로 둔다. 담당 에이전트(multi_agent)는 고른 파일을 모르고
    도는데, 그때 전체로 넓어지면 안 된다
    """
    token = _chosen_files.set(chosen_files() if files is None else files)
    try:
        yield
    finally:
        _chosen_files.reset(token)
