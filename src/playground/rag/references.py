"""참조 따라가기: 검색된 청크가 "○○ 문서를 따른다"처럼 다른 문서를 가리키면 그 문서도 찾는다.

문서들이 서로를 가리키면(예: 장비 안내 「분실」 → "신고 기한은 정보보안 규정 문서를 따른다")
검색은 주제가 맞는 참조 청크를 1위로 가져오지만, 실제 규정은 가리킨 문서에 있다.
가리킨 문서 안에서 질문과 가장 가까운 청크를 찾아 참조 청크 바로 뒤에 넣는다.

문서 이름은 색인된 문서의 제목(첫 줄 "# 제목")에서 얻고, 본문에 "제목 문서"가 나오면
참조로 본다. 띄어쓰기는 보지 않는다: PDF에서 뽑은 글은 낱말 사이 공백이 빠지기도 해서
("출장규정문서") 제목과 참조가 서로 다르게 띄어 쓰여 있어도 같은 것으로 본다.
문서 내용이 가리키는 것은 색인 안의 다른 문서뿐이라 검색 범위는 넓어지지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playground.rag.store import Hit

# 제목 끝의 괄호 설명. "# 정보보안 규정 (연습용 예시 문서)" → "정보보안 규정"
_TRAILING_NOTE = re.compile(r"\s*\([^()]*\)\s*$")

# 참조 청크와 그 청크가 가리킨 제목 → 가리킨 문서의 출처 (정할 수 없으면 None)
Locator = Callable[["Hit", str], "str | None"]
# 출처 → 그 문서 안에서 질문과 가장 가까운 청크 (없으면 None)
Finder = Callable[[str], "Hit | None"]


def doc_title(text: str) -> str:
    """문서(의 첫 청크) 첫 줄이 "# 제목"이면 괄호 설명을 뺀 제목, 아니면 빈 문자열."""
    first = text.lstrip().split("\n", 1)[0].strip()
    if not first.startswith("# "):
        return ""
    return _TRAILING_NOTE.sub("", first[2:]).strip()


def title_key(title: str) -> str:
    """제목을 비교할 때 쓰는 꼴. 띄어쓰기를 뺀다 ("출장 규정" = "출장규정")"""
    return "".join(title.split())


def referenced_titles(text: str, titles: Sequence[str]) -> list[str]:
    """text가 "제목 문서"로 가리키는 제목들. 본문에 나온 순서대로, 중복 없이.
    띄어쓰기는 보지 않는다.

    짧은 제목이 긴 제목의 끝부분이면(예: "근무 규정"과 "사내 근무 규정") 긴 쪽만 센다.
    """
    flat = title_key(text)
    found: dict[int, str] = {}
    keys = {title_key(t): t for t in titles if title_key(t)}
    for key in sorted(keys, key=len, reverse=True):
        t = keys[key]
        for m in re.finditer(re.escape(f"{key}문서"), flat):
            start = m.start()
            # 이미 더 긴 제목으로 잡힌 자리 안이면 건너뛴다
            if any(s <= start < s + len(title_key(found[s])) for s in found):
                continue
            found[start] = t
    out: list[str] = []
    for _, t in sorted(found.items()):
        if t not in out:
            out.append(t)
    return out


def pick_target(candidates: Sequence[tuple[str, str]], folder: str) -> str | None:
    """같은 제목인 문서들 (폴더, 출처) 중 folder의 청크가 가리키는 하나.

    폴더가 다르면 같은 제목의 문서가 여럿일 수 있다. 같은 폴더의 문서를 먼저 보고,
    그래도 하나로 정해지지 않으면 엉뚱한 문서를 근거로 넣지 않도록 None을 돌려준다.
    """
    same = [source for f, source in candidates if f == folder]
    pool = same or [source for _, source in candidates]
    return pool[0] if len(pool) == 1 else None


def follow(
    hits: Sequence[Hit], k: int, titles: Sequence[str], locate: Locator, find: Finder
) -> list[Hit]:
    """hits에서 다른 문서를 가리키는 청크 바로 뒤에 가리킨 문서의 청크를 넣고 앞의 k개를 돌려준다.

    titles: 색인된 문서 제목들.
    locate: 참조 청크와 제목으로 가리킨 문서의 출처(Hit.source)를 정한다.
    자기 문서나 이미 결과에 있는 문서는 다시 넣지 않는다.
    find: 출처를 받아 그 문서에서 질문과 가장 가까운 청크를 찾는다.
    """
    if k <= 0:
        return []
    present = {h.source for h in hits}
    ids = {h.id for h in hits}
    out: list[Hit] = []
    for h in hits:
        out.append(h)
        if len(out) >= k:
            break
        for t in referenced_titles(h.text, titles):
            target = locate(h, t)
            if target is None or target in present:
                continue
            present.add(target)
            found = find(target)
            if found is not None and found.id not in ids:
                ids.add(found.id)
                out.append(found)
                if len(out) >= k:  # 채워졌으면 남은 참조는 찾지 않는다 (찾을 때마다 검색 한 번)
                    return out
    return out
