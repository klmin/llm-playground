"""가드레일: 에이전트가 다루는 텍스트에 거는 간단한 검사.

- find_secret: API 키·토큰처럼 보이는 문자열. 티켓 같은 외부 시스템에 비밀값을 적지 않게 막는다
- redact: 비밀값을 가린 사본. 예외 내용을 로그에 남기기 전에 쓴다
- clip: 도구 결과 길이 제한. 큰 결과가 대화 기록에 쌓여 매 턴 다시 보내지는 비용을 막는다
- fence: 도구 결과를 매번 다른 id의 태그로 감싼다. 모델이 자료와 지시를 구분하게 (인젝션 방어)
- unfence, Unfencer: 모델이 답에 옮겨 적은 그 태그를 지운다

정규식이라 완벽하지 않다. 흔한 형식을 잡아 실수를 줄이는 정도다.
"""

from __future__ import annotations

import re
import secrets

_SECRET_PATTERNS = {
    "Anthropic API 키": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "OpenAI 형식 API 키": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}",
    "Google API 키": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "GitHub 토큰": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "AWS 액세스 키": r"\bAKIA[0-9A-Z]{16}\b",
    "Langfuse 비밀 키": r"\bsk-lf-[A-Za-z0-9-]{20,}",
    "개인 키": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Bearer 토큰": r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}",
}
# 가릴 때만 쓰는 형식. 티켓 글에 "Authorization 헤더 확인" 같은 말은 있을 수 있어 막지는 않는다
_REDACT_ONLY = {
    # "Authorization: Basic <값>"처럼 방식 이름 뒤의 값까지 가린다. 앞에서 이미 가린 곳은 건너뛴다
    "인증 헤더 값": (
        r"(?i)\b(?:authorization|x-api-key|x-goog-api-key)[\"']?\s*[:=]\s*[\"']?(?!\[가림)"
        r"(?:(?:basic|bearer|token)\s+)?[^\s\"',}]+"
    ),
}


def find_secret(text: str) -> str | None:
    """비밀값처럼 보이는 것이 있으면 그 종류, 없으면 None. 값 자체는 돌려주지 않는다."""
    for kind, pattern in _SECRET_PATTERNS.items():
        if re.search(pattern, text):
            return kind
    return None


def redact(text: str) -> str:
    """비밀값처럼 보이는 부분을 [가림: 종류]로 바꾼다."""
    for kind, pattern in (_SECRET_PATTERNS | _REDACT_ONLY).items():
        text = re.sub(pattern, f"[가림: {kind}]", text)
    return text


def clip(text: str, limit: int) -> str:
    """limit자보다 길면 자르고 잘랐다고 적는다."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n…(결과가 길어 {len(text) - limit}자를 잘랐습니다)"


def fence(text: str, source: str) -> str:
    """바깥에서 들어온 글을 <자료> 태그로 감싼다.

    id를 매번 새로 만들어, 글 안에서 닫는 태그(</자료>, </document>)를 흉내 내도 자료 밖으로
    나온 것처럼 보이게 할 수 없다. 시스템 프롬프트가 "같은 id의 닫는 태그까지가 자료"라고 알린다.
    """
    tag = secrets.token_hex(4)
    return f'<자료 id="{tag}" 도구="{source}">\n{text}\n</자료 id="{tag}">'


_TAG = re.compile(r"</?자료(?:\s[^<>]*)?>")
# 다음 조각까지 보아야 태그인지 아는 끝
_TAG_START = re.compile(r"<(?:/?(?:자(?:료(?:\s[^<>]{0,100})?)?)?)?\Z")


def unfence(text: str) -> str:
    """모델이 답에 옮겨 적은 자료 태그를 지운다. 태그 사이의 글은 둔다."""
    return _TAG.sub("", text)


class Unfencer:
    """스트리밍 조각에서 자료 태그를 지운다. 태그가 조각 사이에서 나뉘면 끝까지 받고 나서 정한다."""

    def __init__(self) -> None:
        self._held = ""

    def feed(self, text: str) -> str:
        """지금 내보낼 수 있는 글"""
        text = unfence(self._held + text)
        start = _TAG_START.search(text)
        end = start.start() if start else len(text)
        self._held = text[end:]
        return text[:end]

    def close(self) -> str:
        """태그가 되지 못하고 남은 글"""
        held, self._held = self._held, ""
        return held
